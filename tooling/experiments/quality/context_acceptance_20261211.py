"""Fixed synthetic needle retrieval acceptance, CPU only; not a standard benchmark.

Prepare the complete input artifact before inference with --prepare-url URL.
Then --run starts the pinned CPU engine, baseline then selected, <=16 CPU threads.
Output files are exclusive: a retry must use a new --output directory and preserve
the previous result. No model files or historical quality records are changed.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import requests

from koffient_tooling.quality.run import confidence_interval
from koffient_tooling.quality.server import (
    CHAT_TEMPLATE_KWARGS, SAMPLING, ServerPool, describe_host_engine,
)

LENGTHS = (128, 512, 1024, 2048, 3072)
MODELS = (
    ("bf16", "granite-4.0-1b-bf16.gguf", "f16",
     "b00e568e076ca68c055c051990c9338c3ddf025145595513fe0b0cfee6a8be64"),
    ("q4-kq8", "granite-4.0-1b-q4_0-emb-q4_0-imat-ffn_down-q4_0.gguf", "q8_0",
     "0e0bedea8378b70def3922970ff02dda68ae91ee2bd4154a31235963ed94768c"),
)
SERVER_SHA = "26f942409862276c2a19e784af4892ce0c9cdfec68d740ad2d9f9b2b753b903c"


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")


def digest(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def file_hash(path):
    result = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(64 * 1024):
            result.update(chunk)
    return result.hexdigest()


def write_new(path, value):
    with path.open("x", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def post(url, endpoint, payload):
    response = requests.post(url + endpoint, json=payload, timeout=60)
    response.raise_for_status()
    return response.json()


def render(url, messages):
    prompt = post(url, "/apply-template", {
        "messages": messages, "chat_template_kwargs": CHAT_TEMPLATE_KWARGS,
    })["prompt"]
    tokens = post(url, "/tokenize", {
        "content": prompt, "add_special": True, "parse_special": True,
    })["tokens"]
    return prompt, tokens


def make_messages(lang, code, count, position, unit):
    # Explicitly repetitive neutral filler: a controlled retrieval probe, not prose QA.
    before = {"start": 0, "mid": count // 2, "end": count}[position]
    after = count - before
    body = unit * before + "\nACCESS_CODE=" + code + "\n" + unit * after
    if lang == "en":
        text = ("Read the records below. Find ACCESS_CODE. Reply with its value only, "
                "without punctuation or explanation.\n<records>\n" + body +
                "\n</records>\nWhat is ACCESS_CODE?")
    else:
        text = ("Прочитай записи ниже. Найди ACCESS_CODE. Ответь только его значением, "
                "без знаков препинания и объяснений.\n<records>\n" + body +
                "\n</records>\nЧему равен ACCESS_CODE?")
    return [{"role": "user", "content": text}]


def prepare(url, output):
    if (output / "inputs.json").exists():
        raise FileExistsError("inputs already fixed; refusing replacement")
    examples = []
    for target in LENGTHS:
        for index in range(10):
            lang = "en" if index < 5 else "ru"
            position = ("start", "mid", "end")[(target + index) % 3]
            case_id = f"context-v1-{target}-{lang}-{index % 5}"
            code = "K" + hashlib.sha256(case_id.encode()).hexdigest()[:10].upper()
            found = None
            for unit in (" data", " word", " x", " a"):
                count, visited = 0, set()
                # The repeated fillers normally cost one token each. A measured
                # adjustment, never truncation, finds an exact full-prompt length.
                for _ in range(12):
                    if count in visited or count < 0:
                        break
                    visited.add(count)
                    messages = make_messages(lang, code, count, position, unit)
                    prompt, tokens = render(url, messages)
                    if len(tokens) == target:
                        found = (messages, prompt, tokens, unit, count)
                        break
                    count += target - len(tokens)
                if found:
                    break
            if found is None:
                raise ValueError(f"cannot make exact {target}-token input: {case_id}")
            messages, prompt, tokens, unit, count = found
            assert messages[0]["content"].count(code) == 1
            examples.append({
                "id": case_id, "language": lang, "target_tokens": target,
                "needle_position": position, "expected": code,
                "filler_unit": unit, "filler_repetitions": count,
                "messages": messages, "messages_sha256": digest(messages),
                "rendered_prompt": prompt, "rendered_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
                "token_ids": tokens, "token_ids_sha256": digest(tokens),
            })
    assert len(examples) == len({row["id"] for row in examples}) == 50
    assert len({row["expected"] for row in examples}) == 50
    artifact = {"schema": "koffient-synthetic-context-v1", "created_utc": datetime.now(timezone.utc).isoformat(),
                "scope": "synthetic repetitive-filler retrieval; not a standard benchmark",
                "preset_max_drop": 0.05, "max_new_tokens": 64, "ctx": 4096,
                "examples_sha256": digest(examples), "examples": examples}
    write_new(output / "inputs.json", artifact)
    print(json.dumps({"prepared": len(examples), "sha256": file_hash(output / "inputs.json")}), flush=True)


def run(work, output):
    artifact = json.loads((output / "inputs.json").read_text(encoding="utf-8"))
    examples = artifact["examples"]
    assert len(examples) == 50 and digest(examples) == artifact["examples_sha256"]
    if any((output / f"answers-{name}.jsonl").exists() for name, *_ in MODELS):
        raise FileExistsError("existing answers must be preserved; use a new output directory")
    engine_dir = work / "host" / "llama-b12199-cpu-x64"
    engine = describe_host_engine(engine_dir)
    assert engine["backend"] == "cpu" and engine["tag"] == "b12199"
    assert engine["binaries_sha256"]["llama-server.exe"] == SERVER_SHA
    paths = [work / "models" / "granite-4.0-1b" / "6a7381b" / model[1] for model in MODELS]
    for path, model in zip(paths, MODELS):
        assert file_hash(path) == model[3], f"model SHA mismatch: {path}"
    provenance = {"started_utc": datetime.now(timezone.utc).isoformat(), "python": sys.version,
                  "source": "hf:ibm-granite/granite-4.0-1b@6a7381ba1f54d684ff508d991aeb7dc580157103",
                  "engine": engine, "model_specs": MODELS, "input_file_sha256": file_hash(output / "inputs.json"),
                  "script_sha256": file_hash(Path(__file__)), "sampling": SAMPLING,
                  "chat_template_kwargs": CHAT_TEMPLATE_KWARGS, "threads_max": 16,
                  "gpu_layers": 0, "ctx": 4096, "max_new_tokens": 64, "preset_max_drop": 0.05}
    write_new(output / "run-provenance.json", provenance)
    results, server_restarts = {}, {}
    for (name, _, k_type, _), path in zip(MODELS, paths):
        with ServerPool(engine_dir, path, output / f"server-{name}", servers=2, threads=8,
                        ctx=4096, gpu_layers="0", kv_type=k_type, kv_type_v="f16", flash_attn="off") as pool:
            # Validate the complete rendered inputs for this variant before any answers.
            for example in examples:
                prompt, tokens = render(pool._servers[0].url, example["messages"])
                assert prompt == example["rendered_prompt"] and tokens == example["token_ids"]
                assert len(tokens) == example["target_tokens"]
            write_new(output / f"verified-inputs-{name}.json", {
                "input_file_sha256": provenance["input_file_sha256"],
                "verified_before_answers_utc": datetime.now(timezone.utc).isoformat(),
                "server_command": pool.command_line(), "verified_ids": [e["id"] for e in examples],
            })

            def ask(example):
                error = None
                try:
                    answer = pool.chat(example["messages"], max_tokens=64)
                except (requests.RequestException, OSError, ValueError, RuntimeError) as exc:
                    error = f"{type(exc).__name__}: {exc}"
                    answer = {"content": "", "tool_calls": [], "finish_reason": None,
                              "prompt_tokens": None, "completion_tokens": None}
                count_match = answer["prompt_tokens"] == example["target_tokens"]
                score = int(error is None and count_match and answer["finish_reason"] != "length"
                            and not answer["tool_calls"] and answer["content"].strip() == example["expected"])
                return {"id": example["id"], "language": example["language"],
                        "target_tokens": example["target_tokens"], "needle_position": example["needle_position"],
                        "expected": example["expected"], "messages_sha256": example["messages_sha256"],
                        "token_ids_sha256": example["token_ids_sha256"], **answer,
                        "prompt_count_matches": count_match, "error": error, "score": score}

            answers = []
            with (output / f"answers-{name}.jsonl").open("x", encoding="utf-8", newline="\n") as handle:
                with ThreadPoolExecutor(max_workers=2) as executor:
                    for future in as_completed([executor.submit(ask, e) for e in examples]):
                        answer = future.result()
                        answers.append(answer)
                        handle.write(json.dumps(answer, ensure_ascii=False) + "\n")
                        handle.flush()
                        print(f"{name} {len(answers)}/50 {answer['id']} score={answer['score']}", flush=True)
            results[name] = {row["id"]: row for row in answers}
            server_restarts[name] = pool.restarts
    paired = [(results["bf16"][e["id"]], results["q4-kq8"][e["id"]]) for e in examples]
    lost = sum(a["score"] == 1 and b["score"] == 0 for a, b in paired)
    gained = sum(a["score"] == 0 and b["score"] == 1 for a, b in paired)
    samples = np.random.default_rng(20261211).multinomial(50, [lost/50, gained/50, 1-(lost+gained)/50], size=200000)
    summary = {"scope": provenance["engine"]["backend"] + " host synthetic retrieval quality",
               "input_file_sha256": provenance["input_file_sha256"], "n": 50, "lost": lost, "gained": gained,
               "delta": (gained-lost)/50, "paired_bootstrap_ci95": np.quantile((samples[:,1]-samples[:,0])/50, [.025,.975]).tolist(),
               "preset_budget_pass": (gained-lost)/50 >= -.05, "variants": {}, "groups": {}}
    for name in results:
        values = list(results[name].values())
        scores = [row["score"] for row in values]
        summary["variants"][name] = {"passed": sum(scores), "ci95": confidence_interval(scores),
            "server_restarts": server_restarts[name],
            "errors": sum(row["error"] is not None for row in values),
            "truncated": sum(row["finish_reason"] == "length" for row in values),
            "prompt_count_mismatches": sum(not row["prompt_count_matches"] for row in values),
            "failed_ids": [row["id"] for row in values if not row["score"]]}
    for key in ("language", "target_tokens", "needle_position"):
        summary["groups"][key] = {str(value): {"n": sum(e[key] == value for e in examples),
            **{name: sum(r["score"] for r in results[name].values() if r[key] == value) for name in results}}
            for value in sorted({e[key] for e in examples})}
    summary["valid_paired_setup"] = all(v["prompt_count_mismatches"] == 0 and v["errors"] == 0
                                        for v in summary["variants"].values())
    summary["quality_acceptance_pass"] = summary["valid_paired_setup"] and summary["preset_budget_pass"]
    write_new(output / "summary.json", summary)
    write_new(output / "paired-failures.json", [{"baseline": a, "optimized": b} for a, b in paired
                                               if not a["score"] or not b["score"]])
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", type=Path, default=Path("C:/koffient-work"))
    parser.add_argument("--output", type=Path, required=True)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--prepare-url")
    action.add_argument("--run", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.prepare_url:
        prepare(args.prepare_url.rstrip("/"), args.output)
    else:
        run(args.work_dir, args.output)


if __name__ == "__main__":
    main()
