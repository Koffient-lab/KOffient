#!/usr/bin/env python3
"""CLI round trip with a real supplied GGUF; only temporary output files are changed."""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import struct
import subprocess
import tempfile


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(64 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--koff-bin", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    args = parser.parse_args()
    cli, model = args.koff_bin.resolve(strict=True), args.model.resolve(strict=True)

    def run(*values: object, ok: bool = True) -> str:
        result = subprocess.run([str(cli), *(str(value) for value in values)], text=True, capture_output=True)
        if (result.returncode == 0) != ok:
            raise AssertionError(f"unexpected status {result.returncode}: {result.stdout}\n{result.stderr}")
        return result.stdout + result.stderr

    before = sha256(model)
    with tempfile.TemporaryDirectory(prefix="koffient-gguf-cli-") as temporary:
        root = Path(temporary)
        package, restored = root / "model.koff", root / "restored.gguf"
        print(run("pack-gguf", model, package, "real-gguf-smoke").strip())
        inspection = run("inspect", package)
        assert "KOFF 0.3" in inspection and "format=Gguf" in inspection and "backend=LlamaCpp" in inspection
        print(inspection.strip())
        run("validate", package)
        run("extract", package, restored)
        assert sha256(restored) == before
        print(f"PASS: extracted SHA256={before}; overhead={package.stat().st_size - model.stat().st_size} bytes")

        package_hash = sha256(package)
        run("pack-gguf", model, package, ok=False)
        assert sha256(package) == package_hash
        run("pack-gguf", model, model, ok=False)
        invalid = root / "invalid.gguf"
        invalid.write_bytes(b"not a GGUF model" * 5)
        failed = root / "invalid.koff"
        run("pack-gguf", invalid, failed, ok=False)
        assert not failed.exists()

        with package.open("r+b") as handle:
            handle.seek(64 + 48 + 8)  # second directory entry: payload offset
            offset = struct.unpack("<Q", handle.read(8))[0]
            handle.seek(-1, 2)
            last = handle.read(1)
            handle.seek(-1, 2)
            handle.write(bytes([last[0] ^ 1]))
            assert offset >= 32
        assert "checksum" in run("validate", package, ok=False)
        print("PASS: overwrite refusal, invalid format cleanup, payload corruption rejection")
    assert sha256(model) == before


if __name__ == "__main__":
    main()
