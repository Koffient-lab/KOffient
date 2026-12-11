"""Repair the RU IFEval checker and rescore saved acceptance answers, never inference.

Original records/answers remain unchanged. Two invalid RU metric IDs are appended
to the existing invalidation journal only after corrected evidence is complete.
Corrected records live separately with method=saved-output-rescore.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import math
from pathlib import Path
import sys

import numpy as np

from audit_acceptance_20261211 import canonical, rows, sha256_file
from koffient_tooling.quality import record, run, scorers, tasks

LABELS = ("acceptance-20261211-instructions-bf16", "acceptance-20261211-instructions-q4-kq8")
NAMES = ("ifeval-en", "ifeval-ru")


def write_json(path, value):
    with path.open("x", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    work, results = args.work_dir, args.work_dir / "results"
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    prior_path = results / "app-acceptance-2026-12-11" / "quality-instructions-independent-audit.json"
    prior = json.loads(prior_path.read_text(encoding="utf-8"))
    selected = [r for r in rows(results / "quality.jsonl") if r.get("label") in LABELS]
    assert len(selected) == 4 and hashlib.sha256(canonical(selected)).hexdigest() == prior["input_records_sha256"]
    by_key = {(r["label"], r["task"]["name"]): r for r in selected}
    assert len(by_key) == 4
    builds = {b["build_id"]: b for b in rows(results / "builds.jsonl")}
    for label, model in prior["model_checks"].items():
        assert sha256_file(Path(builds[model["build_id"]]["output"]["file"])) == model["sha256"]
    server = work / "host" / prior["engine"]["build_id"] / "llama-server.exe"
    assert sha256_file(server) == prior["engine"]["binaries_sha256"][server.name]
    packages = {name: importlib.metadata.version(name) for name in (
        "ifeval", "pymorphy3", "pymorphy3-dicts-ru", "dawg2-python", "nltk", "numpy", "langdetect")}
    assert packages["pymorphy3"] == "2.0.6" and packages["pymorphy3-dicts-ru"] == "2.4.417150.4580142"
    dictionary = importlib.metadata.distribution("pymorphy3-dicts-ru")
    dictionary_hashes = {str(f): sha256_file(Path(dictionary.locate_file(f))) for f in dictionary.files
                         if "__pycache__" not in str(f) and Path(dictionary.locate_file(f)).is_file()}
    repo = Path(__file__).resolve().parents[3]
    source_files = [Path(__file__), Path(scorers.__file__), Path(run.__file__), Path(record.__file__),
                    Path(scorers.__file__).with_name("cli.py")]
    snapshots = out / "checker-source"
    snapshots.mkdir()
    source_hashes = {}
    for index, path in enumerate(source_files):
        data = path.read_bytes()
        (snapshots / f"{index}-{path.name}").write_bytes(data)
        source_hashes[str(path.relative_to(repo))] = hashlib.sha256(data).hexdigest()
    dirs = tasks.Dirs(work / "datasets", work / "third_party")
    rng = np.random.default_rng(20261211)
    summaries, corrected_records, differences, invalid = [], [], [], []
    for name in NAMES:
        task, old_task = tasks.TASKS[name], next(t for t in prior["tasks"] if t["task"] == name)
        examples = task.load(dirs)[:50]
        scorer = scorers.make_scorer(task, dirs, work / "nltk_data")
        assert tasks.subset_sha256(examples) == old_task["subset_sha256"]
        variants, corrected_answers = {}, []
        for label, key in zip(LABELS, ("baseline", "optimized")):
            source = by_key[(label, name)]
            raw_path = results / source["raw_dir"] / "answers.jsonl"
            assert sha256_file(raw_path) == old_task[key]["answers_sha256"]
            original = rows(raw_path)
            assert [(a["id"], a["pair_key"]) for a in original] == [(e.id, e.pair_key) for e in examples]
            corrected = []
            for example, answer in zip(examples, original):
                assert answer["error"] is None and not answer.get("unparsed")
                scored = scorer(example, answer)
                assert not str(scored["detail"].get("error", "")).startswith("checker_crash:"), (name, example.id, scored)
                corrected.append({**answer, **scored, "original_score": answer["score"],
                                  "original_detail": answer["detail"]})
            target = out / f"{name}-{key}"
            target.mkdir()
            raw_new = target / "answers.jsonl"
            raw_new.write_text("".join(json.dumps(a, ensure_ascii=False) + "\n" for a in corrected), encoding="utf-8")
            metrics = run.summarize(task, corrected, source["metrics"]["wall_s"])
            metrics["n_server_restarts"] = source["metrics"].get("n_server_restarts", 0)
            assert metrics["n_checker_errors"] == 0
            old_errors = sum(str(a["detail"].get("error", "")).startswith("checker_crash:") for a in original)
            if old_errors:
                invalid.append({"eval_id": source["eval_id"],
                                "reason": "IFEval morphology unavailable: checker exceptions counted as model errors; "
                                          f"{old_errors}/50 affected; corrected same-output evidence in {out.name}"})
            corrected_record = {**source, "eval_id": source["eval_id"] + "-rescore-morph3",
                                "label": label + "-rescore-morph3", "raw_dir": str(target.relative_to(results.resolve())),
                                "status": "ok", "error": None, "metrics": metrics,
                                "evaluation_method": "saved-output-rescore-no-inference", "rescore_of": source["eval_id"],
                                "rescored_at": datetime.now(timezone.utc).isoformat(), "source_answers_sha256": sha256_file(raw_path)}
            record.validate(corrected_record)
            corrected_records.append(corrected_record)
            variants[key] = {"original_passed": int(sum(a["score"] for a in original)),
                             "original_checker_errors": old_errors, "original_metric_valid": old_errors == 0,
                             "passed": int(sum(a["score"] for a in corrected)), **metrics,
                             "changed_score_ids": [a["id"] for a in corrected if a["score"] != a["original_score"]],
                             "source_answers_sha256": sha256_file(raw_path), "rescored_answers_sha256": sha256_file(raw_new)}
            corrected_answers.append(corrected)
        base, selected_answers = corrected_answers
        assert [a["prompt_tokens"] for a in base] == [a["prompt_tokens"] for a in selected_answers]
        pairs = Counter((int(a["score"]), int(b["score"])) for a, b in zip(base, selected_answers))
        lost, gained = pairs[(1, 0)], pairs[(0, 1)]
        discordant = lost + gained
        samples = rng.multinomial(50, [lost/50, gained/50, 1-discordant/50], size=200000)
        summary = {"task": name, "n": 50, "subset_sha256": old_task["subset_sha256"],
                   "reconstructed_inputs_sha256": old_task["reconstructed_inputs_sha256"], **variants,
                   "lost": lost, "gained": gained, "delta": (gained-lost)/50,
                   "paired_bootstrap_ci95": np.quantile((samples[:,1]-samples[:,0])/50, [.025,.975]).tolist(),
                   "mcnemar_exact_two_sided_p": min(1.,2*sum(math.comb(discordant,i) for i in range(min(lost,gained)+1))/2**discordant),
                   "preset_budget_pass": (gained-lost)/50 >= -.05}
        summaries.append(summary)
        differences.extend({"task": name, "id": a["id"], "baseline": a, "optimized": b}
                           for a,b in zip(base,selected_answers) if a["score"] != b["score"] or not a["score"])
    report = {"scope": "CPU host IFEval quality; corrected scoring of the same saved answers, no new inference",
              "python": sys.version, "packages": packages, "language_detector_seed": 0,
              "dictionary_files_sha256": dictionary_hashes,
              "checker_source_sha256": source_hashes, "prior_audit_sha256": sha256_file(prior_path),
              "original_runs_sha256": hashlib.sha256(canonical(selected)).hexdigest(),
              "original_metric_invalidations": invalid, "preset_max_drop": .05,
              "paired_bootstrap": {"seed": 20261211, "replicates": 200000}, "tasks": summaries,
              "overall_preset_pass": all(t["preset_budget_pass"] for t in summaries),
              "corrected_records_published_to_quality_jsonl": False}
    write_json(out / "report.json", report)
    write_json(out / "paired-failures.json", differences)
    (out / "corrected-task-records.jsonl").write_text("".join(json.dumps(r,ensure_ascii=False)+"\n" for r in corrected_records),encoding="utf-8")
    already = record.invalid_ids(results)
    with (results / "invalid.jsonl").open("a", encoding="utf-8", newline="\n") as handle:
        for entry in invalid:
            if entry["eval_id"] not in already:
                handle.write(json.dumps(entry, ensure_ascii=False) + "\n")
    print(json.dumps({"overall_preset_pass": report["overall_preset_pass"], "tasks": summaries},ensure_ascii=False,indent=2))


if __name__ == "__main__":
    main()
