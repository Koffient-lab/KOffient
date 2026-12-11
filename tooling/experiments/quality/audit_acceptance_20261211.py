"""Read-only audit of the fixed 2026-12-11 CPU acceptance runs; never runs inference.

Run with the project's quality environment and --work-dir C:/koffient-work.
Writes derived JSON evidence beside the phone/host acceptance logs.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import sys

import gguf
import numpy as np

from koffient_tooling.quality import record, scorers, tasks

LABELS = ("acceptance-20261211-bf16", "acceptance-20261211-q4-kq8")
TASKS = ("bfcl-en", "bfcl-ru", "jsonschema")


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(64 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")


def wilson(passed, n):
    z = 1.96
    proportion = passed / n
    denominator = 1 + z * z / n
    center = (proportion + z * z / (2 * n)) / denominator
    margin = z * math.sqrt(proportion * (1 - proportion) / n + z * z / (4 * n * n)) / denominator
    return [round(center - margin, 4), round(center + margin, 4)]


def tokenizer_hashes(path):
    reader = gguf.GGUFReader(str(path))
    result = {}
    for name, field in reader.fields.items():
        if name.startswith("tokenizer."):
            digest = hashlib.sha256()
            for part in field.parts:
                digest.update(part.tobytes())
            result[name] = digest.hexdigest()
    del reader
    return result


def normalized_command(command):
    result = list(command)
    for flag in ("-m", "-ctk"):
        result[result.index(flag) + 1] = "<declared-variant>"
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", required=True, type=Path)
    parser.add_argument("--suite", choices=("bfcl-json", "instructions"), default="bfcl-json")
    args = parser.parse_args()
    labels = LABELS if args.suite == "bfcl-json" else (
        "acceptance-20261211-instructions-bf16", "acceptance-20261211-instructions-q4-kq8")
    task_names = TASKS if args.suite == "bfcl-json" else ("ifeval-en", "ifeval-ru")
    n = 100 if args.suite == "bfcl-json" else 50
    output_prefix = "quality" if args.suite == "bfcl-json" else "quality-instructions"
    work = args.work_dir.resolve(strict=True)
    results = work / "results"
    all_records = rows(results / "quality.jsonl")
    selected = [r for r in all_records if r.get("label") in labels]
    assert len(selected) == 2 * len(task_names), "expected exactly one run per label/task, no cherry-picking"
    invalid = record.invalid_ids(results)
    for run in selected:
        record.validate(run)
        assert run["eval_id"] not in invalid and run["status"] == "ok"
        assert run["engine"]["backend"] == "cpu" and run["params"]["gpu_layers"] == "0"
    by_key = {(r["label"], r["task"]["name"]): r for r in selected}
    assert len(by_key) == 2 * len(task_names)
    sources = {r["model"]["source"] for r in selected}
    assert len(sources) == 1
    assert len({canonical(r["engine"]) for r in selected}) == 1
    server = work / "host" / selected[0]["engine"]["build_id"] / "llama-server.exe"
    assert sha256_file(server) == selected[0]["engine"]["binaries_sha256"][server.name]
    build_records = {r["build_id"]: r for r in rows(results / "builds.jsonl")}
    model_checks = {}
    for label in labels:
        model = by_key[(label, task_names[0])]["model"]
        assert all(by_key[(label, name)]["model"]["sha256"] == model["sha256"] for name in task_names)
        build = build_records[model["build"]["build_id"]]
        path = Path(build["output"]["file"]).resolve(strict=True)
        assert path.is_relative_to(work)
        assert build["source"] == model["source"]
        assert sha256_file(path) == model["sha256"] == build["output"]["sha256"]
        model_checks[label] = {"sha256": model["sha256"], "bytes": path.stat().st_size,
                               "build_id": build["build_id"], "tokenizer_fields": tokenizer_hashes(path)}
    assert model_checks[labels[0]]["tokenizer_fields"] == model_checks[labels[1]]["tokenizer_fields"]
    optimized_build = build_records[model_checks[labels[1]]["build_id"]]
    assert optimized_build["input"]["sha256"] == model_checks[labels[0]]["sha256"]
    dirs = tasks.Dirs(work / "datasets", work / "third_party")
    summary, differences = [], []
    rng = np.random.default_rng(20261211)
    for name in task_names:
        base_run, other_run = (by_key[(label, name)] for label in labels)
        assert base_run["task"] == other_run["task"]
        params0, params1 = base_run["params"], other_run["params"]
        assert {k: v for k, v in params0.items() if k not in ("kv_cache_type", "server_command")} == {
            k: v for k, v in params1.items() if k not in ("kv_cache_type", "server_command")}
        assert params0["kv_cache_type"] == "f16" and params1["kv_cache_type"] == "q8_0"
        assert normalized_command(params0["server_command"]) == normalized_command(params1["server_command"])
        task = tasks.TASKS[name]
        examples = task.load(dirs)[:n]
        scorer = scorers.make_scorer(task, dirs, work / "nltk_data")
        assert tasks.subset_sha256(examples) == base_run["task"]["subset_sha256"]
        answers, run_checks = [], []
        for run in (base_run, other_run):
            path = results / run["raw_dir"] / "answers.jsonl"
            answer_rows = rows(path)
            assert len(answer_rows) == n
            assert len({r["id"] for r in answer_rows}) == len({r["pair_key"] for r in answer_rows}) == n
            assert [(r["id"], r["pair_key"], r["stratum"]) for r in answer_rows] == [
                (e.id, e.pair_key, e.stratum) for e in examples]
            for example, answer in zip(examples, answer_rows):
                rescored = 0 if answer["error"] or answer.get("unparsed") else scorer(example, answer)["score"]
                assert rescored == answer["score"], (name, answer["id"], "rescoring mismatch")
                assert answer["score"] in (0.0, 1.0)
            passed = int(sum(r["score"] for r in answer_rows))
            counts = {"n_request_errors": sum(bool(r["error"]) for r in answer_rows),
                      "n_unparsed": sum(bool(r.get("unparsed")) for r in answer_rows),
                      "n_truncated": sum(r["finish_reason"] == "length" for r in answer_rows)}
            assert passed / n == run["metrics"]["value"]
            assert wilson(passed, n) == run["metrics"]["ci95"]
            assert all(run["metrics"][k] == v for k, v in counts.items())
            strict_json = None
            if name == "jsonschema":
                strict_json = 0
                for answer in answer_rows:
                    try:
                        json.loads(answer["content"])
                        strict_json += 1
                    except (ValueError, TypeError):
                        pass
            run_checks.append({"eval_id": run["eval_id"], "answers_sha256": sha256_file(path),
                               "passed": passed, "ci95": wilson(passed, n), **counts,
                               "strict_complete_json_bodies": strict_json,
                               "truncated_ids": [r["id"] for r in answer_rows if r["finish_reason"] == "length"],
                               "score_error_types": dict(Counter(r["detail"].get("error", "none")
                                                                 for r in answer_rows if r["score"] == 0))})
            answers.append(answer_rows)
        base, other = answers
        assert [r["prompt_tokens"] for r in base] == [r["prompt_tokens"] for r in other]
        paired = Counter((int(a["score"]), int(b["score"])) for a, b in zip(base, other))
        lost, gained = paired[(1, 0)], paired[(0, 1)]
        discordant = lost + gained
        p_exact = min(1.0, 2 * sum(math.comb(discordant, i) for i in range(min(lost, gained) + 1)) / 2**discordant)
        bootstrap = rng.multinomial(n, [lost / n, gained / n, 1 - discordant / n], size=200_000)
        delta_ci = np.quantile((bootstrap[:, 1] - bootstrap[:, 0]) / n, [0.025, 0.975]).tolist()
        group_counts = {}
        for group in sorted({e.stratum for e in examples}):
            pairs = [(a, b) for a, b in zip(base, other) if a["stratum"] == group]
            group_counts[group] = {"n": len(pairs), "baseline_passed": int(sum(a["score"] for a, _ in pairs)),
                                   "optimized_passed": int(sum(b["score"] for _, b in pairs))}
        output_changes = 0
        for a, b in zip(base, other):
            left = {k: a.get(k) for k in ("content", "tool_calls")}
            right = {k: b.get(k) for k in ("content", "tool_calls")}
            changed = canonical(left) != canonical(right)
            output_changes += changed
            if changed or a["score"] != b["score"]:
                differences.append({"task": name, "id": a["id"], "pair_key": a["pair_key"],
                                    "stratum": a["stratum"], "baseline": a, "optimized": b})
        summary.append({"task": name, "n": n, "subset_sha256": base_run["task"]["subset_sha256"],
                        "reconstructed_inputs_sha256": hashlib.sha256(canonical([
                            {"id": e.id, "messages": e.messages, "tools": e.tools, "reference": e.reference}
                            for e in examples])).hexdigest(),
                        "baseline": run_checks[0], "optimized": run_checks[1], "lost": lost, "gained": gained,
                        "both_correct": paired[(1, 1)], "both_wrong": paired[(0, 0)],
                        "output_changes": output_changes, "delta": (gained - lost) / n,
                        "paired_bootstrap_ci95": delta_ci, "mcnemar_exact_two_sided_p": p_exact,
                        "preset_budget_pass": (gained - lost) / n >= -0.05, "groups": group_counts})
    out = results / "app-acceptance-2026-12-11"
    report = {"scope": "CPU host model-quality; no inference performed by this audit",
              "python": sys.version, "numpy": np.__version__, "labels": labels,
              "source": next(iter(sources)), "model_checks": model_checks,
              "engine": selected[0]["engine"], "paired_bootstrap": {"seed": 20261211, "replicates": 200_000},
              "input_records_sha256": hashlib.sha256(canonical(selected)).hexdigest(),
              "audit_script_sha256": sha256_file(Path(__file__)), "tasks": summary,
              "overall_preset_pass": all(t["preset_budget_pass"] for t in summary)}
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{output_prefix}-independent-audit.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (out / f"{output_prefix}-paired-differences.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in differences), encoding="utf-8")
    print(json.dumps({"overall_preset_pass": report["overall_preset_pass"], "tasks": summary}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
