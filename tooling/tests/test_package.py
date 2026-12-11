import json

from koffient_tooling import builds, package


def test_package_preserves_registered_layout_evidence(tmp_path):
    from koffient_tooling.model import sha256_file

    source = tmp_path / "source"
    source.mkdir()
    (source / "LICENSE").write_text("Fixture licence", encoding="utf-8")
    model = tmp_path / "fixture.gguf"
    model.write_bytes(b"fixture model bytes")
    results = tmp_path / "results"
    evidence = {"policy": "granite-topological-first-use-v1", "trace_sha256": "a" * 64,
                "source_sha256": "b" * 64}
    builds.append(build("fetch", "fetch", output={"dir": str(source), "files": {}},
                        source_repo={"repo": "org/m", "license": "apache-2.0"}), results)
    builds.append(build("layout", "transform", input_={"build_id": "fetch", "sha256": "b" * 64},
                        recipe="q4-topology-v1", layout=evidence,
                        report="layout.json", report_sha256="c" * 64,
                        parity={"sha256": "d" * 64, "report": "parity.json"},
                        output={"file": str(model), "sha256": sha256_file(model),
                                "passport": {"name": "fixture", "architecture": "granite"}}), results)
    # A parent has a real benchmark record; it must never become this new SHA's measurement.
    parent_run = {"run_id": "parent-only", "status": "ok", "label": None,
                  "model": {"sha256": "b" * 64}, "device": {"kind": "phone"},
                  "engine": {"build_id": "arm64"}, "params": {"load_mode": "none", "n_ctx": 4096,
                  "kv_type": "q8_0", "kv_type_v": "f16", "flash_attn": "off"},
                  "metrics": {"peak_rss_mb": 1292.0}}
    (results / "runs.jsonl").write_text(json.dumps(parent_run) + "\n", encoding="utf-8")
    out = package.package(model, "primary", tmp_path / "release", results)
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["file"]["layout"] == evidence
    provenance = manifest["measurement_provenance"]
    assert provenance["subject_payload_sha256"] == sha256_file(model)
    assert provenance["own_measurements_absent"] is True
    assert provenance["own_measurements"] == {"quality": False, "speed": False, "memory": False}
    assert provenance["parent_evidence"]["source_payload_sha256"] == "b" * 64
    assert provenance["parent_evidence"]["layout_report"] == {"path": "layout.json", "sha256": "c" * 64}
    assert provenance["parent_evidence"]["backend_parity"] == {"sha256": "d" * 64, "report": "parity.json"}
    assert manifest["measured"]["quality"]["tasks"] == {} and manifest["measured"]["speed"] == []
    assert manifest["runtime"]["min_ram_mb_measured"] is None


def build(build_id, kind, input_=None, output=None, **extra):
    record = {"schema_version": builds.SCHEMA_VERSION, "build_id": build_id, "started_at": "2026-11-19T00:00:00Z",
              "kind": kind, "status": "ok", "error": None, "tooling_commit": "abc", "recipe": extra.pop("recipe", kind),
              "source": "hf:org/m@" + "1" * 40, "input": input_, "tool": {}, "args": [], "output": output or {},
              "raw_dir": "raw/builds/x"}
    record.update(extra)
    return record


def test_fetch_record_is_found_through_the_build_chain():
    fetch = build("f", "fetch", output={"dir": "d", "files": {}}, source_repo={"repo": "org/m", "license": "apache-2.0"})
    convert = build("c", "convert", input_={"fetch_build_id": "f"}, output={"file": "m-f16.gguf", "sha256": "a" * 64,
                                                                        "passport": {}})
    quant = build("q", "quantize", input_={"build_id": "c"}, output={"file": "m-q4.gguf", "sha256": "b" * 64,
                                                                     "passport": {}})
    assert package._fetch_record([fetch, convert, quant], quant)["build_id"] == "f"
    assert package._fetch_record([convert, quant], quant) is None


def test_measurement_provenance_rejects_mismatched_parent(tmp_path):
    import pytest

    with pytest.raises(builds.BuildError, match="parent SHA"):
        package._measurement_provenance(
            {"layout": {"source_sha256": "a" * 64}, "input": {"sha256": "b" * 64}}, "c" * 64,
            {"label": "cpu", "tasks": {}, "closeness": {}}, [], {"min_ram_mb_measured": None}, tmp_path)


def test_package_writes_manifest_and_licence(tmp_path):
    results, models, src = tmp_path / "results", tmp_path / "models", tmp_path / "src"
    for d in (results, models, src):
        d.mkdir()
    model_file = models / "m-q4_k_m.gguf"
    model_file.write_bytes(b"gguf bytes")
    from koffient_tooling.model import sha256_file

    sha = sha256_file(model_file)
    builds.append(build("f", "fetch", output={"dir": str(src), "files": {}},
                        source_repo={"repo": "org/m", "license": "apache-2.0"}), results)
    builds.append(build("q", "quantize", recipe="q4_k_m", input_={"build_id": "f"},
                        output={"file": str(model_file), "sha256": sha, "file_bytes": 10,
                                "passport": {"name": "M", "params": 1, "bits_per_param": 4.5}}), results)
    def run(run_id, n_ctx, kv, peak, kv_v="f16", fa="off"):
        return {"run_id": run_id, "status": "ok", "label": None, "model": {"sha256": sha},
                "device": {"kind": "emulator"}, "engine": {"build_id": "x86"},
                "params": {"load_mode": "none", "n_ctx": n_ctx, "kv_type": kv, "kv_type_v": kv_v, "flash_attn": fa},
                "metrics": {"peak_rss_mb": peak}}

    rows = [run("small-ctx", 2048, "q8_0", 1258.0),    # another context: not the shipped setup
            run("f16", 4096, None, 1593.0),            # f16 K: not the shipped setup
            run("old", 4096, "q8_0", 1250.0, kv_v=None, fa="on"),  # KV q8_0 with flash attention: the old setup
            run("shipped", 4096, "q8_0", 1292.0),
            run("bad", 4096, "q8_0", 9999.0)]          # marked invalid below
    (results / "runs.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    (results / "invalid.jsonl").write_text(json.dumps({"run_id": "bad", "reason": "overlapped"}) + "\n",
                                           encoding="utf-8")
    out = package.package(model_file, "primary", tmp_path / "release", results, notes=["note"])
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["file"]["sha256"] == sha and manifest["role"] == "primary" and manifest["notes"] == ["note"]
    assert manifest["runtime"]["min_ram_mb_measured"] == 1292.0
    assert manifest["runtime"]["min_ram_mb_measured_run"] == "shipped"
    assert "K q8_0 / V f16" in manifest["runtime"]["min_ram_mb_measured_setup"]
    assert {s["run_id"] for s in manifest["measured"]["speed"]} == {"small-ctx", "f16", "old", "shipped"}
    assert manifest["measured"]["quality"]["label"] == "cuda"
    assert manifest["measurement_provenance"]["own_measurements_absent"] is False
    assert manifest["measurement_provenance"]["own_measurements"]["memory"] is True
    assert "parent_evidence" not in manifest["measurement_provenance"]
    assert manifest["runtime"]["load_mode"] == "none" and manifest["runtime"]["sampling"]["repeat_penalty"] == 1.0
    assert (out / "LICENSE").read_text(encoding="utf-8").lstrip().startswith("Apache License")
    assert (out / model_file.name).read_bytes() == b"gguf bytes"


def test_quality_takes_one_label_only(monkeypatch, tmp_path):
    from koffient_tooling.quality import record as quality
    from koffient_tooling.quality import run as qrun

    def rec(label, value, backend="cuda"):
        return {"raw_dir": f"raw/{label or 'cpu'}", "engine": {"backend": backend}, "eval_id": f"e-{label}",
                "value": value}

    latest = {("s|cuda", "jsonschema"): rec("cuda", 0.9), ("s|cuda-kv-q8_0", "jsonschema"): rec("cuda-kv-q8_0", 0.1),
              ("other|cuda", "jsonschema"): rec("cuda", 0.5)}
    monkeypatch.setattr(quality, "load", lambda results: [])
    monkeypatch.setattr(quality, "latest_ok", lambda recs, kind: latest if kind == "task" else {})
    monkeypatch.setattr(qrun, "load_answers", lambda path: {"x": {"score": 1.0 if "kv" not in str(path) else 0.0}})
    out = package._quality(tmp_path, "s", "cuda")
    assert out["label"] == "cuda" and out["tasks"]["jsonschema"]["eval_id"] == "e-cuda"
    assert package._quality(tmp_path, "s", "cuda-kv-q8_0")["tasks"]["jsonschema"]["eval_id"] == "e-cuda-kv-q8_0"
    assert package._quality(tmp_path, "s", "")["tasks"] == {}
