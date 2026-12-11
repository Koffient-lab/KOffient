"""Export only the 900 fixed acceptance answers and their evidence into a portable bundle.

No inference, no weights copying, no historical quality runs, no user chats.
The quality directory is published without overwriting an existing export.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile

from koffient_tooling.quality import tasks

LABELS = {
    "acceptance-20261211-bf16": "bf16",
    "acceptance-20261211-q4-kq8": "q4-kq8",
    "acceptance-20261211-instructions-bf16": "bf16",
    "acceptance-20261211-instructions-q4-kq8": "q4-kq8",
}
PARENT = "0e0bedea8378b70def3922970ff02dda68ae91ee2bd4154a31235963ed94768c"
BASE = "b00e568e076ca68c055c051990c9338c3ddf025145595513fe0b0cfee6a8be64"
FINAL = "7060e2b383afb10a4d3d99879799b078d3d6f15df6a5a5073f4aa315187a1d56"
CONTAINER = "b2039015f31073eb7681aa1c0f94d3a509fc887a88f3fcc98c28305708be97cc"


def sha(path):
    value = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(64 * 1024):
            value.update(chunk)
    return value.hexdigest()


def read_rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")


VERIFY = '''"""Verify portable quality evidence hashes and exactly 900 original model answers."""
import hashlib
import json
from pathlib import Path

root = Path(__file__).resolve().parent
manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
total = 0
for entry in manifest["files"]:
    path = (root / entry["path"]).resolve(strict=True)
    assert path.is_relative_to(root)
    assert path.stat().st_size == entry["bytes"]
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(65536):
            digest.update(block)
    assert digest.hexdigest() == entry["sha256"], entry["path"]
    if entry["role"] == "original-model-answers":
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        assert len(rows) == entry["answer_count"]
        assert len({row["id"] for row in rows}) == len(rows)
        total += len(rows)
assert total == manifest["original_answer_count"] == 900
assert len(manifest["inference_runs"]) == 12
for ref in manifest["bundle_references"]:
    path = (root.parent.parent / ref["path"]).resolve(strict=True)
    assert path.is_relative_to(root.parent.parent)
    assert hashlib.sha256(path.read_bytes()).hexdigest() == ref["sha256"], ref["path"]
print("PASS: all quality evidence hashes, 12 runs and exactly 900 original model answers; linked provenance verified")
'''


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", required=True, type=Path)
    parser.add_argument("--bundle", required=True, type=Path)
    args = parser.parse_args()
    work, bundle = args.work_dir.resolve(strict=True), args.bundle.resolve(strict=True)
    results = work / "results"
    acceptance = results / "app-acceptance-2026-12-11"
    evidence = bundle / "evidence"
    evidence.mkdir(exist_ok=True)
    target = evidence / "quality"
    if target.exists():
        raise FileExistsError("quality export exists; refusing overwrite")
    lines = (results / "quality.jsonl").read_text(encoding="utf-8").splitlines()
    selected_lines = [line for line in lines if line.strip() and json.loads(line).get("label") in LABELS]
    selected = [json.loads(line) for line in selected_lines]
    assert len(selected) == 10
    assert {r["model"]["sha256"] for r in selected} == {BASE, PARENT}
    invalid = [r for r in read_rows(results / "invalid.jsonl") if r.get("eval_id") in {s["eval_id"] for s in selected}]
    assert len(invalid) == 2 and all("IFEval morphology" in r["reason"] for r in invalid)
    invalid_ids = {r["eval_id"] for r in invalid}
    dirs = tasks.Dirs(work / "datasets", work / "third_party")
    with tempfile.TemporaryDirectory(prefix=".quality-export-", dir=evidence) as temporary:
        stage = Path(temporary).resolve(strict=True)
        assert stage.parent == evidence.resolve(strict=True)
        files, runs, inputs = [], [], {}

        def add_bytes(data, relative, role, **extra):
            path = stage / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("xb") as handle:
                handle.write(data)
            files.append({"path": relative, "bytes": len(data), "sha256": sha(path), "role": role, **extra})

        def copy(source, relative, role, **extra):
            add_bytes(source.read_bytes(), relative, role, **extra)

        for record in selected:
            name, variant = record["task"]["name"], LABELS[record["label"]]
            source = results / record["raw_dir"] / "answers.jsonl"
            rows = read_rows(source)
            count = 50 if name.startswith("ifeval") else 100
            assert len(rows) == record["task"]["n"] == count
            assert record["engine"]["backend"] == "cpu" and record["params"]["gpu_layers"] == "0"
            relative = f"raw/{name}/{variant}.jsonl"
            copy(source, relative, "original-model-answers", answer_count=count)
            if name not in inputs:
                examples = tasks.TASKS[name].load(dirs)[:count]
                assert tasks.subset_sha256(examples) == record["task"]["subset_sha256"]
                assert [e.id for e in examples] == [r["id"] for r in rows]
                input_rows = [{"id": e.id, "pair_key": e.pair_key, "stratum": e.stratum,
                               "messages": e.messages, "tools": e.tools, "reference": e.reference} for e in examples]
                input_path = f"inputs/{name}.jsonl"
                add_bytes(b"".join(canonical(r)+b"\n" for r in input_rows), input_path, "fixed-benchmark-inputs")
                inputs[name] = input_path
            runs.append({"eval_id": record["eval_id"], "label": record["label"], "task": name,
                         "model_sha256": record["model"]["sha256"], "n": count,
                         "answers": relative, "inputs": inputs[name],
                         "original_record_sha256": hashlib.sha256(canonical(record)).hexdigest(),
                         "original_metric_valid": record["eval_id"] not in invalid_ids,
                         "accepted_metric_source": "derived/ifeval-rescored-morph3-seed0/report.json"
                           if name.startswith("ifeval") else "audits/quality-independent-audit.json"})
        add_bytes(("\n".join(selected_lines)+"\n").encode("utf-8"), "records-original.jsonl", "original-inference-records")
        add_bytes(b"".join(canonical(r)+b"\n" for r in invalid), "INVALID-original-ru-metrics.jsonl", "metric-invalidation-journal")
        for name in ("quality-independent-audit.json", "quality-paired-differences.jsonl"):
            copy(acceptance/name, "audits/"+name, "accepted-bfcl-json-audit")
        for name in ("quality-instructions-independent-audit.json", "quality-instructions-paired-differences.jsonl"):
            copy(acceptance/name, "historical-invalid/"+name, "invalid-ru-checker-metric-audit")
        corrected = acceptance / "ifeval-rescored-morph3-seed0"
        for path in sorted(corrected.rglob("*")):
            if path.is_file():
                assert path.resolve().is_relative_to(corrected.resolve())
                copy(path, "derived/ifeval-rescored-morph3-seed0/"+path.relative_to(corrected).as_posix(),
                     "derived-same-output-rescore-not-new-inference")
        context = acceptance / "context-v1"
        for name in ("inputs.json", "run-provenance.json", "verified-inputs-bf16.json", "verified-inputs-q4-kq8.json",
                     "summary.json", "independent-audit.json", "paired-failures.json"):
            copy(context/name, "context-v1/"+name, "fixed-context-evidence")
        for variant, model in (("bf16",BASE),("q4-kq8",PARENT)):
            source = context / f"answers-{variant}.jsonl"
            assert len(read_rows(source)) == 50
            relative = f"context-v1/answers-{variant}.jsonl"
            copy(source, relative, "original-model-answers", answer_count=50)
            runs.append({"eval_id": f"synthetic-context-v1-{variant}", "record_kind": "index-of-existing-synthetic-run",
                         "task": "synthetic-context-v1", "model_sha256": model, "n": 50, "answers": relative,
                         "inputs": "context-v1/inputs.json", "provenance": "context-v1/run-provenance.json",
                         "original_metric_valid": True, "accepted_metric_source": "context-v1/summary.json"})
        builds = {b["build_id"]: b for b in read_rows(results / "builds.jsonl")}
        provenance = json.loads((bundle / "granite-4.0-1b-topology-v1-release.koff.provenance.json").read_text(encoding="utf-8"))
        final_build = provenance["embedded_metadata"]["runtime"]["measurement_provenance"]["parent_evidence"]["transform_build_id"]
        chain = {}
        pending = [r["model"]["build"]["build_id"] for r in selected] + [final_build]
        while pending:
            build_id = pending.pop()
            if build_id in chain:
                continue
            build = builds[build_id]
            chain[build_id] = build
            input_ = build.get("input") or {}
            parent_id = input_.get("build_id") or input_.get("fetch_build_id")
            if parent_id:
                pending.append(parent_id)
        add_bytes(b"".join(canonical(b)+b"\n" for b in chain.values()), "model-build-chain.jsonl", "selected-source-build-chain")
        parity_path = Path(builds[final_build]["parity"]["report"])
        if str(parity_path).startswith("\\mnt\\c\\"):
            parity_path = Path("C:/"+str(parity_path)[7:].replace("\\","/"))
        elif str(parity_path).startswith("/mnt/c/"):
            parity_path = Path("C:/"+str(parity_path)[7:])
        assert sha(parity_path) == builds[final_build]["parity"]["sha256"]
        copy(parity_path, "topology-bound-parity.json", "parent-to-final-parity-proof")
        copy(Path(__file__), "scripts/"+Path(__file__).name, "exporter-source")
        for name in ("audit_acceptance_20261211.py", "context_acceptance_20261211.py",
                     "rescore_ifeval_20261211.py", "audit_context_outputs_20261211.py"):
            copy(Path(__file__).with_name(name), "scripts/"+name, "acceptance-script-source")
        add_bytes(VERIFY.encode("utf-8"), "verify.py", "portable-stdlib-verifier")
        readme = ("# Quality evidence\n\nExactly 900 original model answers from 12 runs: BFCL/JSON 600, "
                  "IFEval 200, synthetic context 100. No historical 943 runs or user chats are included.\n\n"
                  "Original records and answers are byte-preserved. The two RU IFEval metrics in "
                  "INVALID-original-ru-metrics.jsonl are invalid because morphology was unavailable; "
                  "use derived/ifeval-rescored-morph3-seed0/report.json for corrected scoring of the SAME answers. "
                  "Derived comparisons contain repeated answer text but are not new model generations.\n\n"
                  "All quality inference used BF16 b00e... and parent Q4 0e0b..., NOT final reordered GGUF 7060.... "
                  "The final KOFF b203... is linked by full tensor/metadata identity and the SHA-bound 96-step parity proof. "
                  "This is CPU host model quality, not Android latency measurement. The package flags own measurements "
                  "absent at packing time; no parent metrics were relabelled as final-file runs.\n\n"
                  "Paths in manifest.json are relative to this directory; bundle_references are relative to bundle root. "
                  "Preserved original records may contain historical machine paths; use inference_runs.answers/inputs "
                  "and these portable references to locate evidence after moving the bundle. Run `python verify.py` "
                  "with Python >=3.9 (standard library only). It checks all included evidence and small linked provenance "
                  "files; model binary hashes are listed for the bundle's full artifact verifier.\n")
        add_bytes(readme.encode("utf-8"), "README.md", "reader-guide")
        refs = []
        for name in ("reproduction/verified-reproduction.json", "granite-4.0-1b-topology-v1-release.koff.provenance.json",
                     "granite-4.0-1b-topology-v1-release.koff.layout.json", "granite-4.0-1b-topology-v1-release.koff.LICENSE"):
            refs.append({"path": name, "sha256": sha(bundle/name), "bytes": (bundle/name).stat().st_size})
        manifest = {"schema_version": 1, "path_base": "this-directory", "original_answer_count": 900,
                    "scope": "CPU host model quality; not phone benchmark; derived rescoring is not new inference",
                    "source": "hf:ibm-granite/granite-4.0-1b@6a7381ba1f54d684ff508d991aeb7dc580157103",
                    "baseline_payload_sha256": BASE, "quality_parent_payload_sha256": PARENT,
                    "final_payload_sha256": FINAL, "final_container_sha256": CONTAINER,
                    "final_model_bundle_path": "granite-4.0-1b-topology-v1-release.koff",
                    "all_six_fixed_budgets_pass": True, "preset_max_drop": .05,
                    "inference_runs": runs, "bundle_references": refs, "files": files}
        assert sum(f.get("answer_count",0) for f in files) == sum(r["n"] for r in runs) == 900
        assert len(runs) == 12
        (stage/"manifest.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
        os.rename(stage, target)
    print(json.dumps({"directory":str(target),"manifest_sha256":sha(target/"manifest.json"),
                      "files":len(files),"original_answers":900,"runs":12},ensure_ascii=False))


if __name__ == "__main__":
    main()
