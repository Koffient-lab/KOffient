"""Rebuild the selected Granite payload using the published, fixed calibration artifact.

No GPU is used. Fetch and conversion run again in a new directory. The importance
matrix is a hash-pinned input, originally computed on 2026-11-18; this script does
not pretend to reproduce its CUDA floating-point accumulation on a CPU.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess

from koffient_tooling import builds
from koffient_tooling.model import sha256_file

REVISION = "6a7381ba1f54d684ff508d991aeb7dc580157103"
BACKEND = "372dc5ca157276beb6c67b2e92477e8d662e964a"
BF16 = "b00e568e076ca68c055c051990c9338c3ddf025145595513fe0b0cfee6a8be64"
Q4 = "0e0bedea8378b70def3922970ff02dda68ae91ee2bd4154a31235963ed94768c"
IMATRIX = "d77c112eab261cb098456f3ba8ba7ff42143bcd182c1501d0ba1d6984efaf33d"
QUANTIZER = "d44e610080c6b5b5d53023530bafd179d5c2e97825f0d6cd754dd8c63a46c70e"
CONVERTER = "7b68c87527fa2b4eece92f0dde629ce46f2ad2631cfb6508dcaf74b59a8f4138"
PACKAGES = {
    "torch": "2.11.0+cpu", "transformers": "4.57.6", "numpy": "2.2.6",
    "sentencepiece": "0.2.3", "safetensors": "0.8.0", "tokenizers": "0.22.2",
}


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", type=Path, required=True, help="New directory; must not exist")
    parser.add_argument("--historical-results", type=Path, required=True)
    parser.add_argument("--imatrix", type=Path, required=True)
    parser.add_argument("--converter-python", type=Path, required=True)
    parser.add_argument("--llama-cpp", type=Path, required=True)
    parser.add_argument("--cpu-engine-dir", type=Path, required=True)
    args = parser.parse_args()
    require(not args.work_dir.exists(), "Use a new work directory; existing results are never overwritten")
    commit = subprocess.check_output(
        ["git", "-C", str(args.llama_cpp), "rev-parse", "HEAD"], text=True,
    ).strip()
    require(commit == BACKEND, "Unexpected backend commit")
    require(sha256_file(args.llama_cpp / builds.CONVERTER) == CONVERTER, "Converter hash mismatch")
    require(sha256_file(args.cpu_engine_dir / builds.QUANTIZER) == QUANTIZER, "CPU quantizer hash mismatch")
    require(sha256_file(args.imatrix) == IMATRIX, "Calibration artifact hash mismatch")
    tool = builds._converter_tool(args.converter_python, args.llama_cpp)
    require(tool["packages"] == PACKAGES, f"Converter package versions differ: {tool['packages']}")
    historical = builds.load(args.historical_results)
    matrix = builds.find_by_sha(historical, IMATRIX)
    require(matrix is not None and matrix["kind"] == "imatrix", "Missing original calibration provenance")
    require(matrix["input"]["sha256"] == BF16, "Calibration was made for a different source")
    old_convert = builds.find_by_sha(historical, BF16)
    require(old_convert is not None and old_convert["kind"] == "convert", "Missing source provenance")

    args.work_dir.mkdir(parents=True, exist_ok=False)
    results = args.work_dir / "results"
    report = {"status": "running", "gpu_used": False, "calibration_recomputed": False,
              "calibration_sha256": IMATRIX, "backend_commit": BACKEND, "converter_packages": PACKAGES}
    report_path = args.work_dir / "reproduction.json"
    try:
        print("Fetching pinned source into the new work directory", flush=True)
        fetched = builds.fetch("ibm-granite/granite-4.0-1b", REVISION, args.work_dir, results)
        require(fetched["status"] == "ok", str(fetched.get("error")))
        for name, expected in old_convert["input"]["files"].items():
            actual = fetched["output"]["files"].get(name)
            require(actual == expected, f"Fetched source differs: {name}")
        report["source_files_verified"] = len(old_convert["input"]["files"])
        print("Converting source to BF16 on CPU", flush=True)
        converted = builds.convert(Path(fetched["output"]["dir"]), "granite-4.0-1b", "bf16",
                                   args.work_dir, results, python=args.converter_python, llama_cpp=args.llama_cpp)
        require(converted["status"] == "ok", str(converted.get("error")))
        report["bf16_sha256"] = converted["output"]["sha256"]
        require(report["bf16_sha256"] == BF16, "Rebuilt BF16 differs from the accepted baseline")
        # Preserve its original timestamp/build ID: this is reused provenance, not a new calibration run.
        builds.append(matrix, results)
        print("Quantizing with the fixed importance matrix on CPU", flush=True)
        quantized = builds.quantize(Path(converted["output"]["file"]), "q4_0", results,
                                    engine_dir=args.cpu_engine_dir, embedding_type="q4_0",
                                    imatrix_path=args.imatrix, tensor_types=["ffn_down=q4_0"], threads=16)
        require(quantized["status"] == "ok", str(quantized.get("error")))
        report["q4_sha256"] = quantized["output"]["sha256"]
        report["q4_file"] = quantized["output"]["file"]
        require(report["q4_sha256"] == Q4, "Rebuilt Q4 differs from the accepted payload")
        report["status"] = "pass"
        print(json.dumps(report, indent=2), flush=True)
    except Exception as exc:
        report.update(status="failed", error=str(exc))
        raise
    finally:
        report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
