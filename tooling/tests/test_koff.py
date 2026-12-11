"""Provenance rejection and end-to-end Rust packaging (set KOFF_BIN for integration)."""
import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess

import pytest

from koffient_tooling import koff


@pytest.fixture
def package(tmp_path):
    root = tmp_path / "prepared"
    root.mkdir()
    # A structural GGUF fixture, not an inference model. Real model smoke is documented separately.
    data = b"GGUF" + struct.pack("<IQQ", 3, 0, 0) + bytes(range(256)) * 1024
    (root / "fixture.gguf").write_bytes(data)
    (root / "LICENSE").write_text("Fixture licence text\n", encoding="utf-8")
    manifest = {
        "manifest_version": 1,
        "id": "fixture-q4",
        "model": {"name": "fixture", "source": "hf:org/fixture@" + "1" * 40,
                  "licence": "apache-2.0", "licence_file": "LICENSE"},
        "file": {"name": "fixture.gguf", "bytes": len(data), "format": "gguf", "recipe": "q4",
                 "sha256": hashlib.sha256(data).hexdigest()},
        "runtime": {"engine": "llama.cpp", "engine_tag": "b12199", "n_ctx": 4096},
    }
    (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return root


def change_manifest(package, section, field, value):
    path = package / "manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    manifest[section][field] = value
    path.write_text(json.dumps(manifest), encoding="utf-8")


@pytest.mark.parametrize("section,field,value,message", [
    ("model", "source", None, "unknown source"),
    ("model", "source", "unknown", "unknown source"),
    ("model", "source", "hf:org/model@main", "unknown source"),
    ("model", "source", "hf:org/model@1234", "unknown source"),
    ("model", "licence", "unknown", "unknown source licence"),
    ("file", "sha256", None, "unknown source payload"),
    ("file", "sha256", "0" * 64, "SHA-256 does not match"),
    ("file", "bytes", 24, "size does not match"),
    ("file", "format", "onnx", "explicitly declared GGUF"),
    ("file", "name", "../outside.gguf", "basename"),
    ("file", "name", "C:\\outside.gguf", "basename"),
])
def test_invalid_provenance_never_starts_packer(package, tmp_path, monkeypatch, section, field, value, message):
    change_manifest(package, section, field, value)
    monkeypatch.setattr(koff.subprocess, "run", lambda *a, **k: pytest.fail("must validate before packing"))
    with pytest.raises(koff.PreparationError, match=message):
        koff.prepare(package, tmp_path / "out.koff", tmp_path / "unused-koff")
    assert not list(tmp_path.glob("out.koff*"))


@pytest.mark.parametrize("expectation,message", [
    ({"expected_source": "hf:other/repo@" + "1" * 40}, "expect-source"),
    ({"expected_sha256": "0" * 64}, "expect-sha256"),
    ({"expected_sha256": "unknown"}, "expect-sha256"),
])
def test_independent_expectations_are_enforced(package, tmp_path, expectation, message):
    with pytest.raises(koff.PreparationError, match=message):
        koff.prepare(package, tmp_path / "out.koff", tmp_path / "unused-koff", **expectation)


def test_existing_sidecar_is_preserved(package, tmp_path):
    existing = tmp_path / "out.koff.provenance.json"
    existing.write_text("previous record", encoding="utf-8")
    with pytest.raises(FileExistsError):
        koff.prepare(package, tmp_path / "out.koff", tmp_path / "unused-koff")
    assert existing.read_text(encoding="utf-8") == "previous record"
    assert not (tmp_path / "out.koff").exists()


def test_source_changed_after_manifest_is_rejected(package, tmp_path):
    path = package / "fixture.gguf"
    with path.open("r+b") as stream:
        stream.seek(-1, 2)
        stream.write(b"X")
    with pytest.raises(koff.PreparationError, match="SHA-256 does not match"):
        koff.prepare(package, tmp_path / "out.koff", tmp_path / "unused-koff")


def layout_evidence():
    return {"policy": "granite-topological-first-use-v1", "backend_commit": "1" * 40,
            "alignment": 32, "changed_tensors": 1,
            **{name: "a" * 64 for name in ("source_sha256", "trace_sha256", "backend_sha256",
                                          "planner_sha256", "plan_sha256", "tensor_identity_sha256")}}


@pytest.mark.parametrize("field,value", [("policy", "unknown"), ("trace_sha256", "unknown"),
                                         ("backend_commit", "main"), ("alignment", 33)])
def test_unknown_layout_evidence_is_rejected(package, tmp_path, field, value):
    evidence = layout_evidence()
    evidence[field] = value
    change_manifest(package, "model", "architecture", "granite")
    change_manifest(package, "file", "layout", evidence)
    with pytest.raises(koff.PreparationError):
        koff.prepare(package, tmp_path / "out.koff", tmp_path / "unused-koff")


@pytest.fixture
def koff_bin():
    binary = os.environ.get("KOFF_BIN")
    if not binary:
        pytest.skip("set KOFF_BIN to the compiled Rust CLI to run real packing")
    return Path(binary).resolve(strict=True)


def test_rust_roundtrip_preserves_bytes_and_records_both_hashes(package, tmp_path, koff_bin):
    output = tmp_path / "model.koff"
    source_sha = koff.sha256_file(package / "fixture.gguf")
    record = koff.prepare(package, output, koff_bin, expected_sha256=source_sha)
    provenance = json.loads(record.read_text(encoding="utf-8"))
    assert provenance["container"]["sha256"] == koff.sha256_file(output)
    assert provenance["payload"]["sha256"] == source_sha
    assert provenance["payload"]["offset"] == 4096
    assert provenance["payload"]["layout"] == "original-gguf"
    assert provenance["payload"]["byte_identical_to_package"] is True
    assert provenance["preparation"]["wrapper_tensor_reordering"] is False
    assert provenance["embedded_metadata"]["payload"]["sha256"] == source_sha
    inspection = subprocess.run([str(koff_bin), "inspect", str(output)], check=True, capture_output=True, text=True)
    assert '"model_id":"fixture-q4"' in inspection.stdout
    assert source_sha in inspection.stdout
    assert (tmp_path / "model.koff.LICENSE").read_bytes() == (package / "LICENSE").read_bytes()
    restored = tmp_path / "restored.gguf"
    subprocess.run([str(koff_bin), "extract", str(output), str(restored)], check=True)
    assert koff.sha256_file(restored) == source_sha
    with pytest.raises(FileExistsError):
        koff.prepare(package, output, koff_bin)
    assert not list(tmp_path.glob(".koff-prepare-*"))


@pytest.mark.parametrize("alignment", [32, 8192])
def test_declared_layout_is_preserved_in_sidecar_and_embedded_metadata(package, tmp_path, koff_bin, alignment):
    evidence = layout_evidence()
    evidence["alignment"] = alignment
    change_manifest(package, "model", "architecture", "granite")
    change_manifest(package, "file", "layout", evidence)
    path = package / "manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    measurement = {"subject_payload_sha256": manifest["file"]["sha256"], "own_measurements_absent": True,
                   "parent_evidence": {"source_payload_sha256": evidence["source_sha256"]}}
    manifest["measurement_provenance"] = measurement
    path.write_text(json.dumps(manifest), encoding="utf-8")
    record = koff.prepare(package, tmp_path / "layout.koff", koff_bin)
    result = json.loads(record.read_text(encoding="utf-8"))
    assert result["payload"]["layout"] == evidence["policy"]
    assert result["payload"]["layout_evidence"] == evidence
    assert result["embedded_metadata"]["runtime"]["layout_evidence"] == evidence
    assert result["embedded_metadata"]["runtime"]["measurement_provenance"] == measurement
    assert result["preparation"]["wrapper_tensor_reordering"] is False
    assert "tensor_reordering" not in result["preparation"]
    assert result["preparation"]["alignment"] == max(4096, alignment)
    assert result["payload"]["offset"] % alignment == 0


@pytest.mark.parametrize("bad_field", ["subject", "parent"])
def test_measurement_provenance_wrong_payload_is_rejected(package, tmp_path, monkeypatch, bad_field):
    evidence = layout_evidence()
    path = package / "manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    manifest["model"]["architecture"] = "granite"
    manifest["file"]["layout"] = evidence
    manifest["measurement_provenance"] = {
        "subject_payload_sha256": "0" * 64 if bad_field == "subject" else manifest["file"]["sha256"],
        "parent_evidence": {"source_payload_sha256": "0" * 64 if bad_field == "parent" else evidence["source_sha256"]},
    }
    path.write_text(json.dumps(manifest), encoding="utf-8")
    binary = tmp_path / "unused-koff"
    binary.write_bytes(b"not executed")
    monkeypatch.setattr(koff.subprocess, "run", lambda *a, **k: pytest.fail("must validate before packing"))
    with pytest.raises(koff.PreparationError, match="measurement provenance"):
        koff.prepare(package, tmp_path / "out.koff", binary)
    assert not list(tmp_path.glob("out.koff*"))


def test_changed_during_pack_is_rejected_and_staging_removed(package, tmp_path, koff_bin, monkeypatch):
    original_run = subprocess.run

    def mutate_before_pack(command, **kwargs):
        if command[1] == "pack-gguf":
            with (package / "fixture.gguf").open("r+b") as stream:
                stream.seek(-1, 2)
                stream.write(b"X")
        return original_run(command, **kwargs)

    monkeypatch.setattr(koff.subprocess, "run", mutate_before_pack)
    with pytest.raises((koff.PreparationError, subprocess.CalledProcessError)):
        koff.prepare(package, tmp_path / "out.koff", koff_bin)
    assert not list(tmp_path.glob("out.koff*"))
    assert not list(tmp_path.glob(".koff-prepare-*"))


def test_publication_race_preserves_other_writer_and_removes_own_files(package, tmp_path, koff_bin, monkeypatch):
    original_link = os.link
    competing_path = tmp_path / "out.koff.LICENSE"

    def race_on_licence(source, destination):
        if destination == competing_path:
            competing_path.write_text("other writer", encoding="utf-8")
        original_link(source, destination)

    monkeypatch.setattr(koff.os, "link", race_on_licence)
    with pytest.raises(FileExistsError):
        koff.prepare(package, tmp_path / "out.koff", koff_bin)
    assert competing_path.read_text(encoding="utf-8") == "other writer"
    assert not (tmp_path / "out.koff").exists()
    assert not (tmp_path / "out.koff.provenance.json").exists()
