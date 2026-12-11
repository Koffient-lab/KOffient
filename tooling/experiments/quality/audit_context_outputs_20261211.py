"""Independent, standard-library-only verification of the fixed saved context answers."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    directory = parser.parse_args().directory
    inputs = json.loads((directory / "inputs.json").read_text(encoding="utf-8"))
    provenance = json.loads((directory / "run-provenance.json").read_text(encoding="utf-8"))
    summary = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
    examples = inputs["examples"]
    assert len(examples) == len({e["id"] for e in examples}) == 50
    assert Counter(e["target_tokens"] for e in examples) == {128:10,512:10,1024:10,2048:10,3072:10}
    assert Counter(e["language"] for e in examples) == {"en":25,"ru":25}
    assert inputs["examples_sha256"] == hashlib.sha256(canonical(examples)).hexdigest()
    assert sha(directory / "inputs.json") == provenance["input_file_sha256"] == summary["input_file_sha256"]
    assert provenance["gpu_layers"] == 0 and provenance["engine"]["backend"] == "cpu"
    assert provenance["ctx"] == 4096 and provenance["max_new_tokens"] == 64
    assert provenance["sampling"]["temperature"] == 0 and provenance["sampling"]["seed"] == 1
    variants = {}
    for name in ("bf16", "q4-kq8"):
        path = directory / f"answers-{name}.jsonl"
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        by_id = {row["id"]: row for row in rows}
        assert len(rows) == len(by_id) == 50 and set(by_id) == {e["id"] for e in examples}
        verified = json.loads((directory / f"verified-inputs-{name}.json").read_text(encoding="utf-8"))
        assert verified["input_file_sha256"] == provenance["input_file_sha256"]
        assert verified["verified_ids"] == [e["id"] for e in examples]
        passed = 0
        for example in examples:
            row = by_id[example["id"]]
            assert row["messages_sha256"] == hashlib.sha256(canonical(example["messages"])).hexdigest()
            assert row["token_ids_sha256"] == hashlib.sha256(canonical(example["token_ids"])).hexdigest()
            assert row["prompt_tokens"] == len(example["token_ids"]) == example["target_tokens"]
            assert row["error"] is None and row["finish_reason"] != "length" and not row["tool_calls"]
            score = int(row["content"].strip() == example["expected"])
            assert score == row["score"]
            passed += score
        assert passed == summary["variants"][name]["passed"]
        variants[name] = {"passed": passed, "answers_sha256": sha(path)}
    result = {"scope": "read-only independent verification; no inference", "n": 50,
              "input_sha256": provenance["input_file_sha256"], "variants": variants,
              "both_all_correct": all(v["passed"] == 50 for v in variants.values()),
              "audit_script_sha256": sha(Path(__file__))}
    with (directory / "independent-audit.json").open("x", encoding="utf-8") as handle:
        json.dump(result, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
