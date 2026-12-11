"""A release package of one model file for the SDK: the GGUF, the source licence and manifest.json.

Everything in the manifest comes from our own records (builds.jsonl, quality.jsonl, runs.jsonl), so a package can be
rebuilt and checked. The manifest layout is our proposal for the SDK side; the SDK's own model format may replace it.
"""

from __future__ import annotations

import json
import os
import shutil
from datetime import datetime, timezone
from importlib import resources
from pathlib import Path

from . import builds
from . import record as runs
from .model import sha256_file

MANIFEST_VERSION = 1

# Runtime settings every package carries: found by measurement on the emulator and on a OnePlus 9R
# (docs/models/METHODOLOGY.md).
COMMON_RUNTIME = {
    "engine": "llama.cpp",
    "engine_tag": "b12199",
    "load_mode": "none",  # LLAMA_LOAD_MODE_NONE: with mmap the repacked weights and the file pages are both resident
    "flash_attn": "off",  # on a phone CPU flash attention slows generation with a long context (see kv_cache_note)
    "n_ctx": 4096,
    "kv_cache_type_k": "q8_0",
    "kv_cache_type_v": "f16",  # a quantised V cache needs flash attention
    "kv_cache_note": "OnePlus 9R, 3 threads on cpu4-6, Granite Q4_0: with flash attention on and KV q8_0 (the previous "
                     "setup) generation runs at 18.5 tok/s on an empty context but 9.6 with the six-tool prompt in "
                     "the context (~1300 tokens) and 6.8 at 2400; with flash attention off and K q8_0 / V f16 it is "
                     "17.9 / 13.1 / 10.4, and reading a prompt is 16-36% faster. Quality (CPU: tool calls en/ru, "
                     "JSON) shows no significant difference from f16 with flash attention or from KV q8_0. The V "
                     "cache in f16 costs ~40 MB at n_ctx 2048 and ~80 MB at 4096 more than q8_0 (Granite). Qwen3: "
                     "generation 34.3 / 13.5 -> 31.9 / 21.1 tok/s (empty context / 1300 tokens), prompt +19% / +90%; "
                     "quality (CPU: tool calls en/ru, JSON) without significant change",
    "threads": "3, pinned to the big cores outside a single-core prime cluster (cpu4-6 on Snapdragon 870), in a "
               "persistent thread pool. The firmware isolates the prime core at times (core_ctl), and one thread per "
               "big core then puts two threads on one core: generation falls to ~0.1 tok/s. Three threads on cpu4-6 "
               "give 19.6 tok/s on an empty context; little cores slow generation down (8 threads: -39%)",
    "sampling": {"temperature": 0, "repeat_penalty": 1.0, "presence_penalty": 0.0, "frequency_penalty": 0.0,
                 "dry_multiplier": 0.0},
    "sampling_note": "set every sampling parameter explicitly: the GGUF carries the vendor's generation_config "
                     "defaults, and llama.cpp applies them when a request leaves a parameter unset",
    "arm_build": "GGML_CPU_ARM_ARCH=armv8.2-a+dotprod+fp16 (no i8mm: phones such as Snapdragon 870 have none)",
    "chat_template": "embedded in the GGUF (tokenizer.chat_template, Jinja)",
    "prompt_cache": "keep the model loaded and the KV state of the fixed prefix (system prompt, tool definitions); "
                    "save it to a file (llama_state_seq_save_file) and restore it after a restart "
                    "(llama_state_seq_load_file). On a OnePlus 9R, Granite Q4_0 with KV q8_0: the six-tool request "
                    "takes 40 s to compute once (26 s with f16 KV), then each new question ~0.8 s to the first token; "
                    "saving the state takes ~0.06 s, restoring ~0.03 s",
}


def _fetch_record(records: list[dict], build: dict) -> dict | None:
    """Walk input links from a build back to the fetch of its source."""
    current = build
    for _ in range(10):
        if current["kind"] == "fetch":
            return current
        parent_id = (current.get("input") or {}).get("build_id") or (current.get("input") or {}).get("fetch_build_id")
        current = next((r for r in records if r["build_id"] == parent_id), None)
        if current is None:
            return None
    return None


def _quality(results: Path, sha: str, label: str) -> dict:
    """Quality of one file under one label only: a label is a setup (engine, KV cache type...), and mixing them would
    give a manifest whose numbers come from different setups without saying so."""
    from .quality import record as quality
    from .quality.run import load_answers, score_block, split_answers
    from .quality.tasks import TASKS

    key = f"{sha}|{label}"
    out: dict = {"label": label, "tasks": {}, "closeness": {}}
    for (variant, name), r in sorted(quality.latest_ok(quality.load(results), "task").items()):
        if variant != key or name not in TASKS:
            continue
        headline, _ = split_answers(TASKS[name], load_answers(results / r["raw_dir"]))
        block = score_block(list(headline.values()))
        out["tasks"][name] = {"value": block["value"], "ci95": block["ci95"], "n": block["n"],
                              "engine": r["engine"].get("backend"), "eval_id": r["eval_id"]}
    for (variant, lang), r in quality.latest_ok(quality.load(results), "closeness").items():
        if variant == key and "kld_mean" in r["metrics"]:
            out["closeness"][lang] = {"kld_mean": r["metrics"]["kld_mean"],
                                      "same_top_pct": r["metrics"]["same_top_pct"], "base": r["base"]["file"],
                                      "eval_id": r["eval_id"]}
    engines = {t["engine"] for t in out["tasks"].values()}
    if len(engines) > 1:
        raise builds.BuildError(f"quality records under label '{label}' come from several engines: {sorted(engines)}")
    return out


def _invalid_runs(results: Path) -> set[str]:
    """run_ids marked invalid in invalid.jsonl (the same file marks bad quality records by eval_id)."""
    path = results / "invalid.jsonl"
    if not path.is_file():
        return set()
    with open(path, encoding="utf-8") as handle:
        return {entry["run_id"] for entry in map(json.loads, filter(str.strip, handle)) if "run_id" in entry}


def _speed(results: Path, sha: str) -> list[dict]:
    out = []
    invalid = _invalid_runs(results)
    for r in runs.load(results):
        if r["status"] != "ok" or r["model"].get("sha256") != sha or r["run_id"] in invalid:
            continue
        m = r["metrics"]
        out.append({
            "run_id": r["run_id"], "label": r.get("label"), "device": r["device"].get("kind"),
            "speed_is_phone_grade": r["device"].get("speed_is_phone_grade"), "build": r["engine"]["build_id"],
            "load_mode": r["params"].get("load_mode"), "n_ctx": r["params"].get("n_ctx"),
            "kv_type": r["params"].get("kv_type") or "f16",
            "kv_type_v": r["params"].get("kv_type_v") or r["params"].get("kv_type") or "f16",
            "ubatch": r["params"].get("ubatch"), "threads": r["params"].get("threads"),
            "cpu_mask": r["params"].get("cpu_mask"),
            "flash_attn": r["params"].get("flash_attn"),
            "prefill_tps": {str(p["n_prompt"]): p["tps"]["median"] for p in m.get("prefill") or []},
            "decode_tps": (m.get("decode") or [{}])[0].get("tps", {}).get("median"),
            "ttft_ms_warm": (m.get("ttft_ms") or {}).get("warm", {}).get("median"),
            "peak_rss_mb": m.get("peak_rss_mb"),
        })
    return out


def _memory(speed: list[dict]) -> dict:
    """Peak memory of the shipped setup: runs without mmap at the runtime's n_ctx, KV types and flash attention (it
    changes the compute buffers). Peaks of other setups would not describe what the SDK will see."""
    rt = COMMON_RUNTIME
    setup = f"n_ctx {rt['n_ctx']}, K {rt['kv_cache_type_k']} / V {rt['kv_cache_type_v']}, flash attention "             f"{rt['flash_attn']}, no mmap"
    shipped = [s for s in speed if s["load_mode"] == "none" and s["peak_rss_mb"] and s["n_ctx"] == rt["n_ctx"]
               and s["kv_type"] == rt["kv_cache_type_k"] and s["kv_type_v"] == rt["kv_cache_type_v"]
               and s["flash_attn"] == rt["flash_attn"]]
    if not shipped:
        return {"min_ram_mb_measured": None, "min_ram_note": f"no run in the shipped setup ({setup})"}
    top = max(shipped, key=lambda s: s["peak_rss_mb"])
    return {"min_ram_mb_measured": top["peak_rss_mb"], "min_ram_mb_measured_setup": setup,
            "min_ram_mb_measured_run": top["run_id"]}


def _measurement_provenance(build: dict, sha: str, quality: dict, speed: list[dict], memory: dict,
                            results: Path) -> dict:
    """Keep exact-file measurements separate from references to a transformed file's parent."""
    own = {"quality": bool(quality["tasks"] or quality["closeness"]), "speed": bool(speed),
           "memory": memory.get("min_ram_mb_measured") is not None}
    provenance = {"subject_payload_sha256": sha, "matching": "exact-payload-sha256",
                  "own_measurements": own, "own_measurements_absent": not any(own.values()),
                  "quality_label": quality["label"],
                  "runtime_notes_scope": "inherited runtime recommendations; explanatory notes are not new payload measurements"}
    layout = build.get("layout")
    if layout is not None:
        parent = layout.get("source_sha256")
        if not isinstance(parent, str) or len(parent) != 64 or parent != (build.get("input") or {}).get("sha256"):
            raise builds.BuildError("layout parent SHA must match the transform input SHA")
        provenance["parent_evidence"] = {
            "source_payload_sha256": parent, "source_build_id": (build.get("input") or {}).get("build_id"),
            "transform_build_id": build["build_id"],
            "layout_report": {"path": build.get("report"), "sha256": build.get("report_sha256")},
            "backend_parity": build.get("parity"),
            "build_evidence_directory": build.get("raw_dir"),
            "quality_records": {"path": str(results / "quality.jsonl"), "filter_payload_sha256": parent,
                                "filter_label": quality["label"]},
            "speed_records": {"path": str(results / "runs.jsonl"), "filter_payload_sha256": parent},
            "usage": "references only; parent quality, latency and RAM are not measurements of this payload",
        }
    return provenance


def package(model_path: Path, role: str, out_root: Path, results: Path, *, notes: list[str] | None = None,
            quality_label: str = "cuda") -> Path:
    records = builds.load(results)
    sha = sha256_file(model_path)
    build = builds.find_by_sha(records, sha)
    if build is None:
        raise builds.BuildError(f"{model_path} has no build record: package only our own builds")
    fetch = _fetch_record(records, build)
    passport = build["output"]["passport"]
    package_id = f"{runs.slug(passport['name'])}-{build['recipe']}"
    out = out_root / package_id
    out.mkdir(parents=True, exist_ok=True)
    target = out / model_path.name
    if not target.exists():
        try:
            os.link(model_path, target)  # same volume: no second copy on disk
        except OSError:
            shutil.copy2(model_path, target)
    licence_file = None
    licence = (fetch or {}).get("source_repo", {}).get("license")
    if fetch is not None:
        src = Path(fetch["output"]["dir"])
        for name in ("LICENSE", "LICENSE.txt", "LICENSE.md"):
            if (src / name).is_file():
                shutil.copy2(src / name, out / "LICENSE")
                licence_file = "LICENSE (from the source repository)"
                break
    if licence_file is None and licence == "apache-2.0":
        # The repository states the licence only in its model card: ship the standard text, as Apache-2.0 requires.
        with resources.as_file(resources.files("koffient_tooling") / "licenses" / "Apache-2.0.txt") as text:
            shutil.copy2(text, out / "LICENSE")
        licence_file = "LICENSE (standard Apache-2.0 text; the source repository states the licence in its card)"
    speed = _speed(results, sha)
    quality = _quality(results, sha, quality_label)
    memory = _memory(speed)
    manifest = {
        "manifest_version": MANIFEST_VERSION,
        "id": package_id,
        "role": role,
        "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "tooling_commit": runs.tooling_commit(),
        "model": {
            "name": passport["name"], "architecture": passport.get("architecture"), "params": passport.get("params"),
            "source": build["source"], "licence": licence, "licence_file": licence_file,
        },
        "file": {"name": model_path.name, "bytes": model_path.stat().st_size, "sha256": sha, "format": "gguf",
                 "recipe": build["recipe"], "bits_per_param": passport.get("bits_per_param"),
                 "build_id": build["build_id"]},
        "runtime": {**COMMON_RUNTIME, **memory},
        "measured": {"quality": quality, "speed": speed},
        "measurement_provenance": _measurement_provenance(build, sha, quality, speed, memory, results),
        "notes": notes or [],
    }
    if "layout" in build:
        manifest["file"]["layout"] = build["layout"]
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8",
                                       newline="\n")
    return out
