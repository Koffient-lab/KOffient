"""Wrap an existing, traced GGUF release package in KOFF without changing its weights.

Run with ``python -m koffient_tooling.koff --help``. Only the standard library is
needed; the existing Rust ``koff`` executable performs packing and validation.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import struct
import subprocess
import tempfile

CHUNK_SIZE = 64 * 1024
MAX_METADATA_BYTES = 4 * 1024 * 1024
SOURCE_PATTERN = re.compile(r"hf:[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+@[0-9a-f]{40}")
SHA_PATTERN = re.compile(r"[0-9a-f]{64}")


class PreparationError(ValueError):
    """The package cannot establish the provenance of the output payload."""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(CHUNK_SIZE):
            digest.update(chunk)
    return digest.hexdigest()


def _small_file(path: Path) -> bytes:
    with path.open("rb") as stream:
        data = stream.read(MAX_METADATA_BYTES + 1)
    if not data or len(data) > MAX_METADATA_BYTES:
        raise PreparationError(f"empty or oversized metadata: {path.name}")
    return data


def _layout(file: dict, model: dict) -> tuple[str, dict | None]:
    evidence = file.get("layout")
    if evidence is None:
        return "original-gguf", None
    if (not isinstance(evidence, dict) or evidence.get("policy") != "granite-topological-first-use-v1"
            or model.get("architecture") != "granite"):
        raise PreparationError("unknown or incompatible GGUF layout policy")
    for field in ("source_sha256", "trace_sha256", "backend_sha256", "planner_sha256",
                  "plan_sha256", "tensor_identity_sha256"):
        value = evidence.get(field)
        if not isinstance(value, str) or not SHA_PATTERN.fullmatch(value):
            raise PreparationError(f"unknown layout evidence hash: {field}")
    commit = evidence.get("backend_commit")
    if not isinstance(commit, str) or not re.fullmatch(r"[0-9a-f]{40}", commit):
        raise PreparationError("layout backend must have a pinned full revision")
    alignment, changed = evidence.get("alignment"), evidence.get("changed_tensors")
    if (type(alignment) is not int or not 32 <= alignment <= 1_048_576
            or alignment & (alignment - 1) or type(changed) is not int or changed < 0):
        raise PreparationError("invalid layout alignment or changed-tensor count")
    return evidence["policy"], evidence


def _package(package: Path, expected_sha256: str | None, expected_source: str | None):
    manifest_bytes = _small_file(package / "manifest.json")
    try:
        manifest = json.loads(manifest_bytes)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise PreparationError("invalid package manifest JSON") from exc
    if not isinstance(manifest, dict) or manifest.get("manifest_version") != 1:
        raise PreparationError("expected a version 1 release package manifest")
    model, file = manifest.get("model"), manifest.get("file")
    if not isinstance(model, dict) or not isinstance(file, dict):
        raise PreparationError("missing model/file metadata")
    source = model.get("source")
    if not isinstance(source, str) or not SOURCE_PATTERN.fullmatch(source):
        raise PreparationError("unknown source: require hf:owner/repository@full-40-hex-revision")
    if expected_source is not None and source != expected_source:
        raise PreparationError("source does not match --expect-source")
    licence = model.get("licence")
    if not isinstance(licence, str) or licence.strip().lower() in ("", "unknown", "none", "n/a"):
        raise PreparationError("unknown source licence")
    licence_bytes = _small_file(package / "LICENSE")
    name = model.get("name")
    if not isinstance(name, str) or not name or len(name.encode("utf-8")) > 4096:
        raise PreparationError("model name must contain 1..4096 UTF-8 bytes")
    filename = file.get("name")
    if (not isinstance(filename, str) or not filename or filename in (".", "..")
            or any(c in filename for c in "/\\:\x00")):
        raise PreparationError("model filename must be a basename inside the package")
    payload = (package / filename).resolve(strict=True)
    if payload.parent != package or not payload.is_file():
        raise PreparationError("model file escapes the package directory")
    if file.get("format") != "gguf":
        raise PreparationError("only an explicitly declared GGUF package is supported")
    recorded_sha = file.get("sha256")
    if not isinstance(recorded_sha, str) or not SHA_PATTERN.fullmatch(recorded_sha):
        raise PreparationError("unknown source payload SHA-256")
    if expected_sha256 is not None:
        if not SHA_PATTERN.fullmatch(expected_sha256) or expected_sha256 != recorded_sha:
            raise PreparationError("package hash does not match --expect-sha256")
    size = file.get("bytes")
    if type(size) is not int or size < 24 or payload.stat().st_size != size:
        raise PreparationError("source payload size does not match the manifest")
    if sha256_file(payload) != recorded_sha:
        raise PreparationError("source payload SHA-256 does not match the manifest")
    runtime = manifest.get("runtime")
    if (not isinstance(runtime, dict) or runtime.get("engine") != "llama.cpp"
            or not isinstance(runtime.get("engine_tag"), str) or not runtime["engine_tag"]):
        raise PreparationError("package must declare the llama.cpp runtime and version")
    if not isinstance(manifest.get("id"), str) or not manifest["id"]:
        raise PreparationError("package model id is required")
    if not isinstance(file.get("recipe"), str) or not file["recipe"]:
        raise PreparationError("package quantization recipe is required")
    return manifest, manifest_bytes, licence_bytes, payload


def _container_hashes(path: Path, payload_bytes: int) -> tuple[str, str, int]:
    """Check the payload range and hash container + payload in one bounded pass.

    Rust is the authoritative validator. This small independent directory read
    establishes byte identity for the provenance record, not another format parser.
    """
    size = path.stat().st_size
    with path.open("rb") as stream:
        header = stream.read(64)
        if len(header) != 64 or header[:8] != b"KOFF\x00\x00\x03\x00":
            raise PreparationError("packer did not emit a GGUF KOFF 0.3 container")
        recorded_size, directory_offset, directory_bytes = struct.unpack_from("<QQQ", header, 16)
        if (recorded_size != size or directory_offset < 64 or directory_bytes == 0
                or directory_bytes % 48 or directory_bytes > 4096 * 48
                or directory_offset + directory_bytes > size):
            raise PreparationError("invalid container directory bounds")
        stream.seek(directory_offset)
        payloads = []
        for _ in range(directory_bytes // 48):
            entry = stream.read(48)
            if len(entry) != 48:
                raise PreparationError("truncated container directory")
            if struct.unpack_from("<I", entry)[0] == 2:
                payloads.append(struct.unpack_from("<QQ", entry, 8))
        if len(payloads) != 1:
            raise PreparationError("expected exactly one GGUF payload")
        offset, length = payloads[0]
        if length != payload_bytes or offset < directory_offset + directory_bytes or offset + length != size:
            raise PreparationError("payload length or EOF boundary differs from the package")
        stream.seek(0)
        container_hash, payload_hash = hashlib.sha256(), hashlib.sha256()
        position = 0
        while chunk := stream.read(CHUNK_SIZE):
            container_hash.update(chunk)
            start = max(0, offset - position)
            if start < len(chunk):
                payload_hash.update(memoryview(chunk)[start:])
            position += len(chunk)
        if position != size:
            raise PreparationError("container changed while hashing")
    return container_hash.hexdigest(), payload_hash.hexdigest(), offset


def prepare(package: Path, output: Path, koff_bin: Path, *, expected_sha256: str | None = None,
            expected_source: str | None = None) -> Path:
    """Create .koff, .koff.LICENSE and .koff.provenance.json without overwriting.

    Prepared weights are treated as immutable. Hash comparison also catches a
    payload change between the source check and packing. Publication uses hard
    links on the output filesystem, so it never copies the model a second time.
    """
    package = package.resolve(strict=True)
    output = output.absolute()
    if output.suffix != ".koff":
        raise PreparationError("output must have the .koff extension")
    output.parent.mkdir(parents=True, exist_ok=True)
    output = output.parent.resolve(strict=True) / output.name
    provenance_path = output.with_name(output.name + ".provenance.json")
    licence_path = output.with_name(output.name + ".LICENSE")
    destinations = [output, licence_path, provenance_path]
    if any(os.path.lexists(path) for path in destinations):
        raise FileExistsError("output or sidecar already exists; choose a new output name")
    manifest, manifest_bytes, licence_bytes, payload = _package(package, expected_sha256, expected_source)
    layout_policy, layout_evidence = _layout(manifest["file"], manifest["model"])
    # Conservatively preserve stronger alignment declared by a verified layout.
    alignment = max(4096, layout_evidence["alignment"] if layout_evidence is not None else 4096)
    koff_bin = koff_bin.resolve(strict=True)
    created = []
    with tempfile.TemporaryDirectory(prefix=".koff-prepare-", dir=output.parent) as temporary:
        staging = Path(temporary).resolve(strict=True)
        if staging.parent != output.parent:
            raise PreparationError("staging directory is outside the output directory")
        staged_koff = staging / output.name
        runtime = dict(manifest["runtime"])
        if layout_evidence is not None:
            runtime.update(layout_policy=layout_policy, layout_evidence=layout_evidence)
        measurement_provenance = manifest.get("measurement_provenance")
        if measurement_provenance is not None:
            if (not isinstance(measurement_provenance, dict)
                    or measurement_provenance.get("subject_payload_sha256") != manifest["file"]["sha256"]):
                raise PreparationError("measurement provenance must describe the exact payload SHA")
            parent = measurement_provenance.get("parent_evidence")
            if layout_evidence is not None and (not isinstance(parent, dict)
                    or parent.get("source_payload_sha256") != layout_evidence["source_sha256"]):
                raise PreparationError("measurement provenance parent must match layout source SHA")
            runtime["measurement_provenance"] = measurement_provenance
        model_metadata = {
            "metadata_version": 1,
            "model_id": manifest["id"],
            "model_name": manifest["model"]["name"],
            "source": manifest["model"]["source"],
            "model_revision": manifest["model"]["source"].rsplit("@", 1)[1],
            "license": manifest["model"]["licence"],
            "license_sha256": hashlib.sha256(licence_bytes).hexdigest(),
            "quantization": manifest["file"]["recipe"],
            "payload": {"format": "gguf", "bytes": manifest["file"]["bytes"],
                        "sha256": manifest["file"]["sha256"]},
            "tokenizer": {"format": "gguf-embedded", "chat_template_key": "tokenizer.chat_template"},
            "runtime": runtime,
        }
        metadata_path = staging / "manifest-input.json"
        metadata_bytes = json.dumps(model_metadata, ensure_ascii=False, sort_keys=True).encode("utf-8")
        if len(metadata_bytes) > MAX_METADATA_BYTES:
            raise PreparationError("embedded model metadata size limit")
        metadata_path.write_bytes(metadata_bytes)
        subprocess.run([str(koff_bin), "pack-gguf", str(payload), str(staged_koff),
                        manifest["model"]["name"], str(alignment), "--manifest-input", str(metadata_path)], check=True)
        subprocess.run([str(koff_bin), "validate", str(staged_koff)], check=True)
        container_sha, payload_sha, offset = _container_hashes(staged_koff, manifest["file"]["bytes"])
        if payload_sha != manifest["file"]["sha256"]:
            raise PreparationError("packed payload SHA-256 differs from the verified source")
        provenance = {
            "provenance_version": 1,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "source": manifest["model"]["source"],
            "package_manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
            "package_manifest": manifest,
            "embedded_metadata_sha256": hashlib.sha256(metadata_bytes).hexdigest(),
            "embedded_metadata": model_metadata,
            "licence": {"id": manifest["model"]["licence"], "file": licence_path.name,
                        "sha256": hashlib.sha256(licence_bytes).hexdigest()},
            "payload": {"format": "gguf", "source_file": payload.name, "sha256": payload_sha,
                        "bytes": manifest["file"]["bytes"], "offset": offset,
                        "byte_identical_to_package": True, "layout": layout_policy},
            "container": {"format": "koff", "version": "0.3", "file": output.name,
                          "bytes": staged_koff.stat().st_size, "sha256": container_sha},
            "preparation": {"wrapper": "koffient_tooling.koff", "wrapper_sha256": sha256_file(Path(__file__)),
                            "packer_sha256": sha256_file(koff_bin), "alignment": alignment,
                            "additional_quantization": False, "wrapper_tensor_reordering": False},
        }
        if layout_evidence is not None:
            provenance["payload"]["layout_evidence"] = layout_evidence
        (staging / licence_path.name).write_bytes(licence_bytes)
        (staging / provenance_path.name).write_text(
            json.dumps(provenance, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        try:
            for destination in destinations:
                os.link(staging / destination.name, destination)
                created.append(destination)
        except BaseException:
            for destination in reversed(created):
                destination.unlink()
            raise
    return provenance_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package", required=True, type=Path, help="directory from koffient model package")
    parser.add_argument("--output", required=True, type=Path, help="new .koff path; no overwrite")
    parser.add_argument("--koff-bin", required=True, type=Path, help="compiled Rust koff executable")
    parser.add_argument("--expect-sha256", help="optional independently recorded GGUF SHA-256")
    parser.add_argument("--expect-source", help="optional independently recorded hf:owner/repo@revision")
    args = parser.parse_args(argv)
    try:
        path = prepare(args.package, args.output, args.koff_bin,
                       expected_sha256=args.expect_sha256, expected_source=args.expect_source)
    except (PreparationError, OSError, subprocess.SubprocessError) as exc:
        parser.exit(1, f"error: {exc}\n")
    print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
