import hashlib
import json
import os
import struct
import subprocess
from pathlib import Path

import pytest

from koffient_tooling import gguf_layout as layout


def string(value):
    raw = value.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def fixture(path, alignment=32):
    fields = {
        "general.architecture": "granite", "general.name": "tiny-dense-granite",
        "general.alignment": alignment, "granite.block_count": 2, "granite.embedding_length": 32,
        "granite.feed_forward_length": 64, "granite.vocab_size": 16, "granite.attention.head_count": 1,
        "granite.attention.head_count_kv": 1, "granite.expert_count": 0,
        "tokenizer.chat_template": "Unicode and escapes: \u043f\u0440\u0438\u0432\u0435\u0442\n\"{{input}}\"",
    }
    shapes = {"output_norm.weight": (32,), "token_embd.weight": (32, 16)}
    for i in range(2):
        shapes.update({f"blk.{i}.{name}.weight": shape for name, shape in {
            "attn_k": (32, 32), "attn_norm": (32,), "attn_output": (32, 32), "attn_q": (32, 32),
            "attn_v": (32, 32), "ffn_down": (64, 32), "ffn_gate": (32, 64), "ffn_norm": (32,), "ffn_up": (32, 64),
        }.items()})
    header = bytearray(b"GGUF" + struct.pack("<IQQ", 3, len(shapes), len(fields)))
    for key, value in fields.items():
        header += string(key)
        header += struct.pack("<I", 8 if isinstance(value, str) else 4)
        header += string(value) if isinstance(value, str) else struct.pack("<I", value)
    data = bytearray()
    for i, (name, shape) in enumerate(shapes.items(), 1):
        data.extend(bytes((-len(data)) % alignment))
        kind = 0 if len(shape) == 1 else 2
        block, quantum = layout.QUANTS[kind]
        size = __import__("math").prod(shape) // block * quantum
        header += string(name) + struct.pack("<I", len(shape))
        header += struct.pack("<" + "Q" * len(shape), *shape) + struct.pack("<IQ", kind, len(data))
        data.extend(bytes((j * 17 + i) % 256 for j in range(size)))
    header.extend(bytes((-len(header)) % alignment))
    path.write_bytes(header + data)
    return layout.read_catalog(path)


def trace_for(catalog, digest, backend="b" * 64):
    # A fixture DAG with shared weights and independent branches. The live integration uses the
    # actual backend trace; no architecture/name sorting is used to manufacture that graph.
    ids = [t.id for t in reversed(catalog.tensors)]
    nodes = [{"id": i + 1, "parents": [] if i == 0 else [i], "weights": [weight]}
             for i, weight in enumerate(ids)]
    nodes.append({"id": len(nodes) + 1, "parents": [1], "weights": [ids[0]]})
    return {"schema_version": 1, "source_sha256": digest, "backend_sha256": backend,
            "backend_commit": layout.BACKEND_COMMIT, "capture": {"architecture": "granite", "backend": "CPU",
            "backend_commit": layout.BACKEND_COMMIT,
            "weights": [{"id": t.id, "name": t.name, "bytes": t.size} for t in catalog.tensors], "nodes": nodes}}


def fixture_plan(path, catalog, trace):
    order = layout.validate_trace(trace, catalog, trace["source_sha256"], trace["backend_sha256"])
    graph = path.with_suffix(".graph")
    layout.write_graph(graph, catalog, trace)
    planner = os.environ.get("KOFF_BIN")
    if not planner:
        pytest.skip("real Rust planner integration requires KOFF_BIN")
    subprocess.run([planner, "topo-export", str(graph), str(path), str(catalog.alignment), "topology"], check=True)
    return layout.read_plan(path, catalog, trace, order)


def test_streaming_reorder_uses_real_rust_plan_and_preserves_every_tensor(tmp_path):
    source, output = tmp_path / "source.gguf", tmp_path / "reordered.gguf"
    catalog = fixture(source)
    before = source.read_bytes()
    digest = layout.sha256_file(source)
    trace = trace_for(catalog, digest)
    rows = fixture_plan(tmp_path / "plan.tsv", catalog, trace)
    identities = layout.stream_reorder(source, output, catalog, rows)
    assert source.read_bytes() == before
    assert len(identities) == len(catalog.tensors)
    assert any(row["old_offset"] != row["new_offset"] for row in identities)
    restored = layout.read_catalog(output)
    assert restored.header_identity() == catalog.header_identity()
    assert restored.fields == catalog.fields
    assert output.stat().st_size == source.stat().st_size
    with source.open("rb") as old, output.open("rb") as new:
        restored_by_name = {tensor.name: tensor for tensor in restored.tensors}
        for original in catalog.tensors:
            moved = restored_by_name[original.name]
            assert (original.name, original.shape, original.kind, original.size) == (moved.name, moved.shape, moved.kind, moved.size)
            old.seek(catalog.data_offset + original.offset)
            new.seek(restored.data_offset + moved.offset)
            assert old.read(original.size) == new.read(moved.size)
    with pytest.raises(FileExistsError):
        layout.stream_reorder(source, output, catalog, rows)


@pytest.mark.parametrize("mutation, message", [
    (lambda t: t.update(source_sha256="0" * 64), "identity mismatch"),
    (lambda t: t.update(backend_sha256="0" * 64), "identity mismatch"),
    (lambda t: t.update(backend_commit="0" * 40), "pinned"),
    (lambda t: t["capture"].update(backend="GPU"), "architecture/backend"),
    (lambda t: t["capture"]["weights"].pop(), "inventory"),
    (lambda t: t["capture"]["nodes"][0].update(parents=[2]), "cycle"),
    (lambda t: t["capture"]["nodes"][0].update(parents=[99999]), "unknown DAG parent"),
    (lambda t: t["capture"]["nodes"][1].update(weights=[]), "missing model weights"),
    (lambda t: t["capture"]["nodes"][1].update(parents=[1, 1]), "duplicate dependencies"),
])
def test_rejects_unbound_or_invalid_dag(tmp_path, mutation, message):
    source = tmp_path / "source.gguf"
    catalog = fixture(source)
    digest = layout.sha256_file(source)
    trace = trace_for(catalog, digest)
    mutation(trace)
    with pytest.raises(layout.LayoutError, match=message):
        layout.validate_trace(trace, catalog, digest, "b" * 64)


@pytest.mark.parametrize("offset", [1, 2**63, 2**32])
def test_rejects_misaligned_or_out_of_bounds_offsets(tmp_path, offset):
    source = tmp_path / "source.gguf"
    catalog = fixture(source)
    data = bytearray(source.read_bytes())
    struct.pack_into("<Q", data, catalog.tensors[1].offset_field, offset)
    source.write_bytes(data)
    with pytest.raises(layout.LayoutError, match="range|alignment"):
        layout.read_catalog(source)


def test_rejects_overlapping_tensors_and_truncation(tmp_path):
    source = tmp_path / "source.gguf"
    catalog = fixture(source)
    data = bytearray(source.read_bytes())
    struct.pack_into("<Q", data, catalog.tensors[1].offset_field, catalog.tensors[0].offset)
    source.write_bytes(data)
    with pytest.raises(layout.LayoutError, match="overlapping"):
        layout.read_catalog(source)
    source.write_bytes(data[:30])
    with pytest.raises(layout.LayoutError, match="truncated"):
        layout.read_catalog(source)


def test_architecture_gate_rejects_unknown_tensor_set(tmp_path):
    source = tmp_path / "source.gguf"
    fixture(source)
    source.write_bytes(source.read_bytes().replace(b"granite", b"unknown", 1))
    with pytest.raises(layout.LayoutError, match="only dense Granite"):
        layout.read_catalog(source)


def test_hash_stream_is_bounded_and_detects_truncation():
    import io
    class Limited(io.BytesIO):
        def read(self, length=-1):
            assert 0 < length <= layout.BUFFER
            return super().read(length)
    data = b"x" * (layout.BUFFER * 3 + 17)
    assert layout.hash_stream(Limited(data), len(data)) == hashlib.sha256(data).hexdigest()
    with pytest.raises(layout.LayoutError, match="truncated"):
        layout.hash_stream(Limited(data), len(data) + 1)


def test_json_duplicate_keys_and_limits(tmp_path):
    path = tmp_path / "trace.json"
    path.write_text('{"a":1,"a":2}')
    with pytest.raises(layout.LayoutError, match="duplicate key"):
        layout.load_json(path)
    with pytest.raises(layout.LayoutError, match="size budget"):
        layout.load_json(path, limit=2)


def test_rust_plan_tampering_is_rejected(tmp_path):
    source = tmp_path / "source.gguf"
    catalog = fixture(source)
    trace = trace_for(catalog, layout.sha256_file(source))
    order = layout.validate_trace(trace, catalog, trace["source_sha256"], trace["backend_sha256"])
    plan = tmp_path / "plan.tsv"
    fixture_plan(plan, catalog, trace)
    original = plan.read_text()
    rows = original.splitlines()
    i = next(i for i, row in enumerate(rows) if row and not row.startswith("#"))
    columns = rows[i].split("\t")
    columns[2] = "1"
    rows[i] = "\t".join(columns)
    plan.write_text("\n".join(rows))
    with pytest.raises(layout.LayoutError, match="placement order/offset"):
        layout.read_plan(plan, catalog, trace, order)


@pytest.fixture
def transform_case(tmp_path, monkeypatch):
    from koffient_tooling import builds
    planner = os.environ.get("KOFF_BIN")
    if not planner:
        pytest.skip("real Rust planner integration requires KOFF_BIN")
    source, output = tmp_path / "source.gguf", tmp_path / "new.gguf"
    catalog = fixture(source)
    digest = layout.sha256_file(source)
    trace_binary = tmp_path / "trace-fixture"
    trace_binary.write_bytes(b"not executed: unit fixture uses a bound reusable trace")
    parity_binary = tmp_path / "parity-fixture"
    parity_binary.write_bytes(b"not executed: unit fixture has no language tokenizer")
    trace = trace_for(catalog, digest, layout.sha256_file(trace_binary))
    trace_path = tmp_path / "trace.json"
    trace_path.write_text(json.dumps(trace))
    actual_run = subprocess.run
    validations = []
    parity_mutations = []
    fresh_capture = json.loads(json.dumps(trace["capture"]))
    def fake_trace_only(command, **kwargs):
        if command[0] == str(parity_binary):
            source_sha, output_sha = layout.sha256_file(Path(command[1])), layout.sha256_file(Path(command[2]))
            parity = {"ok": True, "backend": "CPU", "fixtures": 3, "steps": 96,
                      "source_sha256": source_sha, "output_sha256": output_sha,
                      "source_sha256_after": source_sha, "output_sha256_after": output_sha,
                      "inputs_unchanged": True, "backend_commit": layout.BACKEND_COMMIT,
                      "parity_binary_sha256": layout.sha256_file(parity_binary),
                      "logits_bitwise_identical": True, "greedy_tokens_identical": True,
                      "float_logits_compared": 96 * 16}
            for change in parity_mutations:
                change(parity)
            Path(command[3]).write_text(json.dumps(parity))
            return subprocess.CompletedProcess(command, 0)
        if command[0] != str(trace_binary):
            return actual_run(command, **kwargs)
        validations.append(command[1])
        # Tiny fixture tensors have no language tokenizer; only this external CPU probe is mocked.
        Path(command[3]).write_text(json.dumps(fresh_capture))
        return subprocess.CompletedProcess(command, 0)
    monkeypatch.setattr(layout.subprocess, "run", fake_trace_only)
    results = tmp_path / "results"
    builds.append({"schema_version": 1, "build_id": "parent", "started_at": "2026-01-01T00:00:00Z",
                   "kind": "transform", "status": "ok", "tooling_commit": "fixture", "recipe": "q4_0",
                   "source": "hf:fixture/granite@" + "1" * 40, "input": {"build_id": "fixture-parent"},
                   "raw_dir": "raw/fixture", "output": {"file": str(source), "sha256": digest,
                   "passport": {"name": "fixture", "architecture": "granite", "file": source.name}}}, results)
    args = dict(expected_sha256=digest, trace_binary=trace_binary, parity_binary=parity_binary,
                planner=Path(planner), results=results, reusable_trace=trace_path)
    return source, output, args, trace, validations, parity_mutations


def test_full_transform_records_parent_and_rejects_overwrite(transform_case, tmp_path):
    from koffient_tooling import builds
    source, output, args, trace, validations, _ = transform_case
    results, digest = args["results"], args["expected_sha256"]
    record = layout.reorder(source, output, **args)
    assert record["input"]["build_id"] == "parent"
    assert record["layout"]["policy"] == layout.POLICY
    assert record["layout"]["changed_tensors"] > 0
    assert record["output"]["sha256"] == layout.sha256_file(output)
    assert builds.find_by_sha(builds.load(results), record["output"]["sha256"])["build_id"] == record["build_id"]
    report = layout.load_json(output.with_name(output.name + ".layout.json"))
    assert report["output_sha256"] == record["output"]["sha256"]
    assert report["output_cpu_decode_validated"] and len(validations) == 1
    assert report["fresh_dag_matches_planned_trace"]
    assert record["report_sha256"] == layout.sha256_file(Path(record["report"]))
    assert record["parity"]["sha256"] == layout.sha256_file(Path(record["parity"]["report"]))
    assert report["parity"]["source_sha256"] == digest
    assert report["parity"]["output_sha256"] == record["output"]["sha256"]
    assert report["parity_sha256"] == record["parity"]["sha256"]
    assert report["layout"]["trace_sha256"] == hashlib.sha256(layout.canonical(trace)).hexdigest()
    assert source.exists() and layout.sha256_file(source) == digest
    with pytest.raises(layout.LayoutError, match="overwrite"):
        layout.reorder(source, output, **args)
    args["expected_sha256"] = "0" * 64
    with pytest.raises(layout.LayoutError, match="source SHA256 mismatch"):
        layout.reorder(source, tmp_path / "another.gguf", **args)
    assert not (tmp_path / "another.gguf").exists()


def test_self_attested_reusable_trace_must_match_fresh_backend_dag(transform_case):
    source, output, args, trace, _, _ = transform_case
    trace["capture"]["nodes"][0]["op"] = "forged but structurally valid operation"
    args["reusable_trace"].write_text(json.dumps(trace))
    with pytest.raises(layout.LayoutError, match="fresh backend DAG differs"):
        layout.reorder(source, output, **args)
    assert not output.exists() and not output.with_suffix(".gguf.layout.json").exists()


@pytest.mark.parametrize("field,value", [
    ("source_sha256", "0" * 64), ("output_sha256_after", "0" * 64),
    ("backend_commit", "0" * 40), ("parity_binary_sha256", "0" * 64),
    ("logits_bitwise_identical", False), ("steps", 95), ("float_logits_compared", 1),
    ("inputs_unchanged", 1),
])
def test_parity_report_identity_and_exact_contract_required(transform_case, field, value):
    source, output, args, _, _, changes = transform_case
    changes.append(lambda result: result.update({field: value}))
    with pytest.raises(layout.LayoutError, match="CPU parity report failed"):
        layout.reorder(source, output, **args)
    assert not output.exists() and not output.with_suffix(".gguf.layout.json").exists()


@pytest.mark.parametrize("failure", ["raw-evidence", "append", "second-link"])
def test_failed_publication_leaves_neither_model_nor_report(transform_case, monkeypatch, failure):
    from koffient_tooling import builds
    source, output, args, _, _, _ = transform_case
    def fail(*unused_args, **unused_kwargs):
        raise OSError("injected publication failure")
    if failure == "append":
        monkeypatch.setattr(builds, "append", fail)
    elif failure == "raw-evidence":
        write_bytes = Path.write_bytes
        def fail_raw(path, content):
            if path.name == "trace.json" and "raw" in path.parts:
                fail()
            return write_bytes(path, content)
        monkeypatch.setattr(Path, "write_bytes", fail_raw)
    else:
        link = os.link
        def fail_report(existing, destination):
            if str(destination).endswith(".layout.json"):
                fail()
            return link(existing, destination)
        monkeypatch.setattr(layout.os, "link", fail_report)
    with pytest.raises(OSError, match="injected publication failure"):
        layout.reorder(source, output, **args)
    assert not output.exists() and not output.with_suffix(".gguf.layout.json").exists()
    assert len(builds.load(args["results"])) == 1


def test_rollback_does_not_remove_concurrently_replaced_output(transform_case, monkeypatch):
    from koffient_tooling import builds
    source, output, args, _, _, _ = transform_case
    def replace_and_fail(*unused_args):
        output.unlink()
        output.write_bytes(b"concurrent unrelated replacement")
        raise OSError("injected after replacement")
    monkeypatch.setattr(builds, "append", replace_and_fail)
    with pytest.raises(OSError, match="injected after replacement"):
        layout.reorder(source, output, **args)
    assert output.read_bytes() == b"concurrent unrelated replacement"
    assert not output.with_suffix(".gguf.layout.json").exists()


def test_rejects_directory_order_that_upstream_cannot_load(tmp_path):
    source = tmp_path / "source.gguf"
    catalog = fixture(source)
    first, second = catalog.tensors[:2]
    data = source.read_bytes()
    source.write_bytes(data[:first.entry_start] + data[second.entry_start:second.entry_end] +
                       data[first.entry_start:first.entry_end] + data[second.entry_end:])
    with pytest.raises(layout.LayoutError, match="noncanonical.*directory"):
        layout.read_catalog(source)


def test_output_keeps_full_tensor_alignment_padding(tmp_path):
    source = tmp_path / "source.gguf"
    catalog = fixture(source, alignment=256)
    trace = trace_for(catalog, layout.sha256_file(source))
    rows = fixture_plan(tmp_path / "plan.tsv", catalog, trace)
    output = tmp_path / "moved.gguf"
    layout.stream_reorder(source, output, catalog, rows)
    restored = layout.read_catalog(output)
    assert (output.stat().st_size - restored.data_offset) % 256 == 0
    assert restored.header_identity() == catalog.header_identity()
