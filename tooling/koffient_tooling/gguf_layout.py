"""Bounded, lossless physical tensor placement for the pinned dense Granite backend.

GGUF contains tensor descriptions, not an execution DAG. A separate CPU trace binary captures
the pinned llama.cpp graph; the existing Rust planner orders its weights by topological first use.
Only tensor directory order/offsets and physical placement change. This does not claim an inference speedup.
"""
from __future__ import annotations

import argparse
import hashlib
import heapq
import json
import math
import os
import re
import struct
import subprocess
import tempfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import BinaryIO

POLICY = "granite-topological-first-use-v1"
BACKEND_COMMIT = "372dc5ca157276beb6c67b2e92477e8d662e964a"
BUFFER = 64 * 1024
MAX_HEADER = 64 * 1024 * 1024
MAX_TRACE = 64 * 1024 * 1024
SHA = re.compile(r"[0-9a-f]{64}\Z")
# This first exporter deliberately supports the chosen recipe, not arbitrary future GGUF types.
QUANTS = {0: (1, 4), 1: (1, 2), 2: (32, 18)}  # F32, F16, Q4_0
SCALARS = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}


class LayoutError(ValueError):
    pass


def sha256_file(path: Path) -> str:
    with path.open("rb") as handle:
        return hash_stream(handle, path.stat().st_size)


def hash_stream(handle: BinaryIO, length: int, output: BinaryIO | None = None) -> str:
    digest = hashlib.sha256()
    while length:
        chunk = handle.read(min(BUFFER, length))
        if not chunk:
            raise LayoutError("truncated file while streaming tensor bytes")
        digest.update(chunk)
        if output is not None:
            output.write(chunk)
        length -= len(chunk)
    return digest.hexdigest()


def canonical(value: object) -> bytes:
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n").encode("utf-8")


@dataclass(frozen=True)
class Tensor:
    id: int
    name: str
    shape: tuple[int, ...]
    kind: int
    size: int
    offset: int
    offset_field: int
    entry_start: int
    entry_end: int


@dataclass
class Catalog:
    header: bytes
    fields: dict
    tensors: list[Tensor]
    alignment: int
    file_size: int

    @property
    def data_offset(self) -> int:
        return len(self.header)

    def header_identity(self) -> str:
        # GGUF's loader requires directory entries to follow physical tensor order. Compare all
        # metadata/padding bytes and each complete tensor descriptor independent of that order.
        digest = hashlib.sha256(self.header[:self.tensors[0].entry_start])
        for tensor in sorted(self.tensors, key=lambda t: t.name):
            normalized = bytearray(self.header[tensor.entry_start:tensor.entry_end])
            relative = tensor.offset_field - tensor.entry_start
            normalized[relative:relative + 8] = bytes(8)
            digest.update(normalized)
        digest.update(self.header[self.tensors[-1].entry_end:])
        return digest.hexdigest()


class HeaderReader:
    def __init__(self, handle: BinaryIO):
        self.handle = handle
        self.raw = bytearray()

    def read(self, length: int) -> bytes:
        if length < 0 or len(self.raw) + length > MAX_HEADER:
            raise LayoutError("GGUF header exceeds the bounded metadata budget")
        data = self.handle.read(length)
        if len(data) != length:
            raise LayoutError("truncated GGUF header")
        self.raw.extend(data)
        return data

    def number(self, kind: str) -> int:
        return struct.unpack("<" + kind, self.read(struct.calcsize(kind)))[0]

    def string(self, keep: bool = True) -> str | None:
        length = self.number("Q")
        raw = self.read(length)
        if not keep:
            return None
        try:
            return raw.decode("utf-8", errors="strict")
        except UnicodeDecodeError as exc:
            raise LayoutError("invalid UTF8 in GGUF metadata/name") from exc

    def value(self, kind: int, keep: bool, depth: int = 0):
        if kind in SCALARS:
            value = self.number(SCALARS[kind])
            return value if keep else None
        if kind == 8:
            return self.string(keep)
        if kind == 9 and depth == 0:
            element, count = self.number("I"), self.number("Q")
            if count > 1_000_000 or element == 9:
                raise LayoutError("unsupported or oversized GGUF metadata array")
            values = [] if keep else None
            for _ in range(count):
                value = self.value(element, keep, depth + 1)
                if keep:
                    values.append(value)
            return values
        raise LayoutError(f"unsupported GGUF metadata type {kind}")


def read_catalog(path: Path, *, architecture_gate: bool = True) -> Catalog:
    with path.open("rb") as handle:
        size = os.fstat(handle.fileno()).st_size
        reader = HeaderReader(handle)
        if reader.read(4) != b"GGUF" or reader.number("I") != 3:
            raise LayoutError("only little-endian GGUF v3 is supported")
        tensor_count, field_count = reader.number("Q"), reader.number("Q")
        if not 1 <= tensor_count <= 100_000 or field_count > 4096:
            raise LayoutError("invalid GGUF tensor/metadata count")
        fields, seen = {}, set()
        for _ in range(field_count):
            key = reader.string()
            if not key or key in seen:
                raise LayoutError("empty or duplicate GGUF metadata key")
            seen.add(key)
            keep = key.startswith("granite.") or key in {"general.architecture", "general.name", "general.alignment"}
            value = reader.value(reader.number("I"), keep)
            if keep:
                fields[key] = value
        alignment = fields.get("general.alignment", 32)
        if type(alignment) is not int or alignment < 32 or alignment > 1_048_576 or alignment & (alignment - 1):
            raise LayoutError("invalid GGUF tensor alignment")
        tensors, names = [], set()
        for index in range(tensor_count):
            entry_start = len(reader.raw)
            name, dimensions = reader.string(), reader.number("I")
            if not name or name in names or any(c in name for c in "\t\n\r\0") or not 1 <= dimensions <= 4:
                raise LayoutError("invalid tensor name/dimensions")
            names.add(name)
            shape = tuple(reader.number("Q") for _ in range(dimensions))
            kind = reader.number("I")
            offset_field = len(reader.raw)
            offset = reader.number("Q")
            if kind not in QUANTS or any(n == 0 or n > 2**31 for n in shape):
                raise LayoutError("unsupported tensor quantization/shape")
            block, quantum = QUANTS[kind]
            if shape[0] % block:
                raise LayoutError("tensor row is not aligned to its quantization block")
            length = math.prod(shape) // block * quantum
            if length > 2**63 - 1 or offset > 2**63 - 1 or offset % alignment:
                raise LayoutError("invalid tensor byte range/alignment")
            tensors.append(Tensor(index + 1, name, shape, kind, length, offset, offset_field, entry_start, len(reader.raw)))
        reader.read((-len(reader.raw)) % alignment)
        end = 0
        for tensor in sorted(tensors, key=lambda t: t.offset):
            if tensor.offset < end or tensor.offset + tensor.size > size - len(reader.raw):
                raise LayoutError("overlapping or out-of-bounds GGUF tensor range")
            end = tensor.offset + tensor.size
        canonical_offset = 0
        for tensor in tensors:
            canonical_offset = (canonical_offset + alignment - 1) & -alignment
            if tensor.offset != canonical_offset:
                raise LayoutError("noncanonical GGUF tensor directory offsets (backend requires physical order)")
            canonical_offset += tensor.size
        catalog = Catalog(bytes(reader.raw), fields, tensors, alignment, size)
    if architecture_gate:
        validate_granite(catalog)
    return catalog


def validate_granite(catalog: Catalog) -> None:
    f = catalog.fields
    if f.get("general.architecture") != "granite" or f.get("granite.expert_count", 0) != 0:
        raise LayoutError("only dense Granite is supported (not MoE, hybrid, or another architecture)")
    keys = ["block_count", "embedding_length", "feed_forward_length", "vocab_size", "attention.head_count"]
    values = [f.get("granite." + key) for key in keys]
    if any(type(n) is not int or n < 1 for n in values):
        raise LayoutError("missing/incompatible Granite architecture dimensions")
    layers, width, ffn, vocab, heads = values
    kv = f.get("granite.attention.head_count_kv")
    if type(kv) is int:
        kv = [kv] * layers
    if layers > 128 or width % heads or not isinstance(kv, list) or len(kv) != layers or any(
        type(h) is not int or h < 1 or h > heads for h in kv
    ):
        raise LayoutError("unsupported Granite attention topology")
    expected = {"token_embd.weight": (width, vocab), "output_norm.weight": (width,)}
    for layer in range(layers):
        prefix = f"blk.{layer}."
        expected.update({prefix + name + ".weight": shape for name, shape in {
            "attn_norm": (width,), "attn_q": (width, width), "attn_k": (width, width // heads * kv[layer]),
            "attn_v": (width, width // heads * kv[layer]), "attn_output": (width, width),
            "ffn_norm": (width,), "ffn_gate": (width, ffn), "ffn_up": (width, ffn), "ffn_down": (ffn, width),
        }.items()})
    actual = {t.name: t.shape for t in catalog.tensors}
    if actual != expected:
        raise LayoutError("tensor set/shapes do not match the supported tied-output dense Granite graph")


def validate_trace(trace: dict, catalog: Catalog, source_sha: str, backend_sha: str) -> list[int]:
    if trace.get("schema_version") != 1 or trace.get("source_sha256") != source_sha or trace.get("backend_sha256") != backend_sha:
        raise LayoutError("trace source/backend identity mismatch")
    if trace.get("backend_commit") != BACKEND_COMMIT:
        raise LayoutError("trace is not from the pinned llama.cpp revision")
    capture = trace.get("capture", {})
    if capture.get("architecture") != "granite" or capture.get("backend") != "CPU" or capture.get("backend_commit") != BACKEND_COMMIT:
        raise LayoutError("trace architecture/backend mismatch")
    expected = [{"id": t.id, "name": t.name, "bytes": t.size} for t in catalog.tensors]
    if canonical(capture.get("weights")) != canonical(expected):
        raise LayoutError("trace tensor inventory mismatch")
    nodes = capture.get("nodes")
    if not isinstance(nodes, list) or not nodes or len(nodes) > 100_000:
        raise LayoutError("missing/oversized execution DAG")
    node_map, used = {}, set()
    weights = {t.id for t in catalog.tensors}
    for node in nodes:
        identity = node.get("id")
        parents, uses = node.get("parents"), node.get("weights")
        if type(identity) is not int or not 1 <= identity < 2**32 or identity in node_map:
            raise LayoutError("invalid/duplicate DAG node id")
        if not isinstance(parents, list) or not isinstance(uses, list) or any(type(x) is not int for x in parents + uses):
            raise LayoutError("invalid DAG dependencies")
        if len(set(parents)) != len(parents) or len(set(uses)) != len(uses) or not set(uses) <= weights:
            raise LayoutError("duplicate dependencies or unknown DAG weight")
        node_map[identity] = node
        used.update(uses)
    if used != weights:
        raise LayoutError("execution DAG is missing model weights")
    indegree, children = {}, {identity: [] for identity in node_map}
    for identity, node in node_map.items():
        indegree[identity] = len(node["parents"])
        for parent in node["parents"]:
            if parent not in node_map:
                raise LayoutError("unknown DAG parent")
            children[parent].append(identity)
    ready = [identity for identity, degree in indegree.items() if not degree]
    heapq.heapify(ready)
    order = []
    while ready:
        identity = heapq.heappop(ready)
        order.append(identity)
        for child in children[identity]:
            indegree[child] -= 1
            if not indegree[child]:
                heapq.heappush(ready, child)
    if len(order) != len(nodes):
        raise LayoutError("cycle in execution DAG")
    return order


def write_graph(path: Path, catalog: Catalog, trace: dict) -> None:
    lines = [f"weight {t.id} {t.size}" for t in catalog.tensors]
    for node in trace["capture"]["nodes"]:
        parents = ",".join(map(str, node["parents"])) or "-"
        weights = ",".join(map(str, node["weights"])) or "-"
        lines.append(f"node {node['id']} {parents} {weights}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def read_plan(path: Path, catalog: Catalog, trace: dict, order: list[int]) -> list[dict]:
    if path.stat().st_size > 16 * 1024 * 1024:
        raise LayoutError("oversized Rust placement plan")
    nodes = {n["id"]: n for n in trace["capture"]["nodes"]}
    first = {}
    for step, identity in enumerate(order):
        for weight in nodes[identity]["weights"]:
            first.setdefault(weight, step)
    tensors = {t.id: t for t in catalog.tensors}
    rows, seen = [], set()
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line or line.startswith("#"):
            continue
        try:
            identity, step, offset, length = map(int, line.split("\t"))
        except (ValueError, TypeError) as exc:
            raise LayoutError("malformed Rust placement row") from exc
        if identity not in tensors or identity in seen or step != first.get(identity) or length != tensors[identity].size:
            raise LayoutError("placement tensor identity/size/first-use mismatch")
        seen.add(identity)
        rows.append({"id": identity, "first_use_step": step, "offset": offset, "bytes": length})
    if seen != set(tensors):
        raise LayoutError("placement plan is missing tensors")
    cursor, previous = 0, (-1, -1)
    for row in rows:
        key = (row["first_use_step"], row["id"])
        cursor = (cursor + catalog.alignment - 1) & -catalog.alignment
        if key <= previous or row["offset"] != cursor:
            raise LayoutError("placement order/offset is not topological first-use")
        previous = key
        cursor += row["bytes"]
    return rows


def stream_reorder(source: Path, staged: Path, catalog: Catalog, rows: list[dict]) -> list[dict]:
    tensors = {t.id: t for t in catalog.tensors}
    header = bytearray(catalog.header[:catalog.tensors[0].entry_start])
    for row in rows:
        tensor = tensors[row["id"]]
        descriptor = bytearray(catalog.header[tensor.entry_start:tensor.entry_end])
        struct.pack_into("<Q", descriptor, tensor.offset_field - tensor.entry_start, row["offset"])
        header.extend(descriptor)
    header.extend(catalog.header[catalog.tensors[-1].entry_end:])
    identities = []
    with source.open("rb") as original, staged.open("xb") as output:
        output.write(header)
        for row in rows:
            tensor = tensors[row["id"]]
            target = catalog.data_offset + row["offset"]
            gap = target - output.tell()
            if gap < 0 or gap >= catalog.alignment:
                raise LayoutError("invalid output placement gap")
            output.write(bytes(gap))
            original.seek(catalog.data_offset + tensor.offset)
            digest = hash_stream(original, tensor.size, output)
            identities.append({"id": tensor.id, "name": tensor.name, "shape": list(tensor.shape), "type": tensor.kind,
                "bytes": tensor.size, "sha256": digest, "old_offset": tensor.offset, "new_offset": row["offset"]})
        output.write(bytes((-(output.tell() - catalog.data_offset)) % catalog.alignment))
        output.flush()
        os.fsync(output.fileno())
    restored = read_catalog(staged)
    if restored.header_identity() != catalog.header_identity():
        raise LayoutError("GGUF metadata/descriptors changed beyond directory order/offsets")
    by_name = {t.name: t for t in restored.tensors}
    with staged.open("rb") as output:
        for identity in identities:
            tensor = by_name[identity["name"]]
            output.seek(restored.data_offset + tensor.offset)
            if hash_stream(output, tensor.size) != identity["sha256"]:
                raise LayoutError(f"tensor byte identity failed: {tensor.name}")
    return identities


def load_json(path: Path, limit: int = MAX_TRACE) -> dict:
    if path.stat().st_size > limit:
        raise LayoutError("JSON artifact exceeds its size budget")
    def unique_pairs(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise LayoutError("duplicate key in JSON artifact")
            result[key] = value
        return result
    result = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=unique_pairs)
    if not isinstance(result, dict):
        raise LayoutError("JSON artifact is not an object")
    return result


def capture_trace(source: Path, catalog: Catalog, trace_binary: Path, stage: Path, source_sha: str,
                  backend_sha: str, reusable_trace: Path | None = None) -> dict:
    if reusable_trace:
        trace = load_json(reusable_trace)
    else:
        inventory = stage / "inventory.tsv"
        inventory.write_text("".join(f"{t.id}\t{t.size}\t{t.name}\n" for t in catalog.tensors), encoding="utf-8")
        raw = stage / "backend-trace.json"
        with (stage / "trace.log").open("w", encoding="utf-8") as log:
            subprocess.run([str(trace_binary), str(source), str(inventory), str(raw)], check=True,
                           stdout=log, stderr=log, timeout=15 * 60)
        capture = load_json(raw)
        trace = {"schema_version": 1, "source_sha256": source_sha, "backend_sha256": backend_sha,
                 "backend_commit": capture.get("backend_commit"), "capture": capture}
    validate_trace(trace, catalog, source_sha, backend_sha)
    return trace


def reorder(source: Path, output: Path, *, expected_sha256: str, trace_binary: Path, planner: Path,
            parity_binary: Path, results: Path, reusable_trace: Path | None = None) -> dict:
    """Publish a new GGUF plus a proof report; append a normal transform build record.

    A real prepared parent build is required. The source is rehashed before publication; the
    independent output pass checks all tensor bytes and metadata/descriptor bytes, allowing only
    descriptor reordering and offset fields. A fresh matching DAG and SHA-bound CPU logits parity
    must pass before publication. All evidence is prepared before the two no-overwrite links.
    """
    from . import builds, record as run_records

    source, output = source.resolve(strict=True), output.absolute()
    script_bytes = Path(__file__).read_bytes()
    script_sha = hashlib.sha256(script_bytes).hexdigest()
    trace_binary, planner = trace_binary.resolve(strict=True), planner.resolve(strict=True)
    parity_binary = parity_binary.resolve(strict=True)
    if not SHA.fullmatch(expected_sha256):
        raise LayoutError("expected source SHA256 must be 64 lowercase hex characters")
    report_path = output.with_name(output.name + ".layout.json")
    if output.exists() or report_path.exists() or source == output:
        raise LayoutError("refusing to overwrite an existing model/report")
    source_sha = sha256_file(source)
    if source_sha != expected_sha256:
        raise LayoutError("source SHA256 mismatch")
    parent = builds.find_by_sha(builds.load(results), source_sha)
    if parent is None or not parent.get("source") or not parent["output"].get("passport"):
        raise LayoutError("source needs a successful prepared build record with provenance")
    catalog = read_catalog(source)
    backend_sha, planner_sha = sha256_file(trace_binary), sha256_file(planner)
    parity_binary_sha = sha256_file(parity_binary)
    output.parent.mkdir(parents=True, exist_ok=True)
    started = datetime.now(timezone.utc)
    recipe = parent["recipe"] + "-topology-v1"
    build_id = builds.new_build_id("transform", catalog.fields.get("general.name", source.stem), recipe, started)
    raw_dir = results / "raw" / "builds" / build_id
    if raw_dir.exists():
        raise LayoutError("build evidence directory already exists; retry with a new build timestamp")
    with tempfile.TemporaryDirectory(prefix=".gguf-topology-", dir=output.parent, ignore_cleanup_errors=True) as temp:
        stage = Path(temp)
        trace = capture_trace(source, catalog, trace_binary, stage, source_sha, backend_sha, reusable_trace)
        order = validate_trace(trace, catalog, source_sha, backend_sha)
        trace_bytes = canonical(trace)
        trace_sha = hashlib.sha256(trace_bytes).hexdigest()
        graph, plan = stage / "graph.txt", stage / "layout.tsv"
        write_graph(graph, catalog, trace)
        planned = subprocess.run([str(planner), "topo-export", str(graph), str(plan), str(catalog.alignment), "topology"],
                                 check=True, timeout=120, capture_output=True, text=True)
        (stage / "planner.log").write_text(planned.stdout + planned.stderr, encoding="utf-8")
        rows = read_plan(plan, catalog, trace, order)
        staged = stage / "reordered.gguf"
        identities = stream_reorder(source, staged, catalog, rows)
        # Validate with the actual backend, not just our structural reader. In particular b12199
        # rejects a directory whose descriptor order differs from its physical tensor ordering.
        validation_dir = stage / "validate-output"
        validation_dir.mkdir()
        validated = capture_trace(staged, catalog, trace_binary, validation_dir, sha256_file(staged), backend_sha)
        if canonical(validated["capture"]) != canonical(trace["capture"]):
            raise LayoutError("fresh backend DAG differs from the trace used to plan this layout")
        output_trace_sha = hashlib.sha256(canonical(validated)).hexdigest()
        new_sha = sha256_file(staged)
        parity_path = stage / "parity.json"
        with (stage / "parity.log").open("w", encoding="utf-8") as log:
            subprocess.run([str(parity_binary), str(source), str(staged), str(parity_path)], check=True,
                           stdout=log, stderr=log, timeout=30 * 60)
        parity = load_json(parity_path)
        expected_parity = {"ok": True, "backend": "CPU", "fixtures": 3, "steps": 96,
                           "source_sha256": source_sha, "output_sha256": new_sha,
                           "source_sha256_after": source_sha, "output_sha256_after": new_sha,
                           "inputs_unchanged": True, "backend_commit": BACKEND_COMMIT,
                           "parity_binary_sha256": parity_binary_sha,
                           "logits_bitwise_identical": True, "greedy_tokens_identical": True,
                           "float_logits_compared": 96 * next(t.shape[1] for t in catalog.tensors if t.name == "token_embd.weight")}
        if any(parity.get(key) != value or type(parity.get(key)) is not type(value)
               for key, value in expected_parity.items()):
            raise LayoutError("CPU parity report failed its source/output/backend identity or exact-logits contract")
        parity_sha = sha256_file(parity_path)
        if (sha256_file(source) != source_sha or sha256_file(trace_binary) != backend_sha or
                sha256_file(planner) != planner_sha or sha256_file(parity_binary) != parity_binary_sha or
                sha256_file(staged) != new_sha or sha256_file(Path(__file__)) != script_sha):
            raise LayoutError("source/output/backend/planner/parity/script changed during preparation")
        changed = sum(row["old_offset"] != row["new_offset"] for row in identities)
        identity_rows = [{k: row[k] for k in ("id", "name", "shape", "type", "bytes", "sha256")}
                         for row in sorted(identities, key=lambda row: row["id"])]
        evidence = {"policy": POLICY, "source_sha256": source_sha, "trace_sha256": trace_sha,
                    "backend_sha256": backend_sha, "backend_commit": BACKEND_COMMIT,
                    "planner_sha256": planner_sha, "plan_sha256": sha256_file(plan),
                    "tensor_identity_sha256": hashlib.sha256(canonical(identity_rows)).hexdigest(),
                    "changed_tensors": changed, "alignment": catalog.alignment}
        report = {"schema_version": 1, "layout": evidence, "output_sha256": new_sha,
                  "metadata_identity_sha256": catalog.header_identity(), "tensor_count": len(identities),
                  "file_bytes": staged.stat().st_size, "tensors": identities,
                  "graph_sha256": sha256_file(graph), "trace": trace,
                  "output_backend_trace_sha256": output_trace_sha, "output_cpu_decode_validated": True,
                  "fresh_dag_matches_planned_trace": True, "parity": parity, "parity_sha256": parity_sha,
                  "performance_claim": "none; physical placement does not imply runtime allocation or throughput improvement"}
        staged_report = stage / "report.json"
        staged_report.write_bytes(canonical(report))
        raw_dir.mkdir(parents=True)
        (raw_dir / "trace.json").write_bytes(trace_bytes)
        (raw_dir / "output-trace.json").write_bytes(canonical(validated))
        (raw_dir / "gguf_layout.py").write_bytes(script_bytes)
        (raw_dir / "graph.txt").write_bytes(graph.read_bytes())
        (raw_dir / "layout.tsv").write_bytes(plan.read_bytes())
        (raw_dir / "planner.log").write_bytes((stage / "planner.log").read_bytes())
        (raw_dir / "output-trace.log").write_bytes((validation_dir / "trace.log").read_bytes())
        (raw_dir / "parity.json").write_bytes(parity_path.read_bytes())
        (raw_dir / "parity.log").write_bytes((stage / "parity.log").read_bytes())
        if (stage / "trace.log").exists():
            (raw_dir / "trace.log").write_bytes((stage / "trace.log").read_bytes())
        file_bytes = staged.stat().st_size
        passport = {**parent["output"]["passport"], "file": output.name, "file_bytes": file_bytes}
        record = {"schema_version": builds.SCHEMA_VERSION, "build_id": build_id,
              "started_at": started.strftime("%Y-%m-%dT%H:%M:%SZ"), "kind": "transform", "status": "ok",
              "error": None, "tooling_commit": run_records.tooling_commit(), "recipe": recipe,
              "source": parent["source"], "input": {"file": str(source), "sha256": source_sha, "build_id": parent["build_id"]},
              "tool": {"name": POLICY, "script_sha256": script_sha, "trace_binary": str(trace_binary),
                       "planner": str(planner), "parity_binary": str(parity_binary)}, "layout": evidence,
              "output": {"file": str(output), "sha256": new_sha, "file_bytes": file_bytes, "passport": passport,
                         "vocab_tensor_types": parent["output"].get("vocab_tensor_types", {})},
              "raw_dir": str(raw_dir.relative_to(results)), "report": str(report_path),
              "report_sha256": sha256_file(staged_report),
              "parity": {"sha256": parity_sha, "report": str(raw_dir / "parity.json"),
                         "source_sha256": source_sha, "output_sha256": new_sha,
                         "backend_commit": BACKEND_COMMIT, "parity_binary_sha256": parity_binary_sha}}
        builds.validate(record)
        canonical(record)  # Ensure serialization cannot fail after publication.
        # Hard links publish without overwriting or making another model-sized allocation.
        published = []
        try:
            for existing, destination in ((staged, output), (staged_report, report_path)):
                os.link(existing, destination)
                published.append((existing, destination))
            builds.append(record, results)
        except BaseException:
            for existing, destination in reversed(published):
                if destination.exists() and os.path.samefile(destination, existing):
                    destination.unlink()
            raise
        return record


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--expect-sha256", required=True)
    parser.add_argument("--trace-bin", type=Path, required=True)
    parser.add_argument("--koff-bin", type=Path, required=True)
    parser.add_argument("--parity-bin", type=Path, required=True)
    parser.add_argument("--results", type=Path, required=True, help="Existing preparation results directory containing builds.jsonl")
    parser.add_argument("--trace", type=Path, help="Reuse a captured trace only when source/backend hashes still match")
    args = parser.parse_args(argv)
    try:
        record = reorder(args.input, args.output, expected_sha256=args.expect_sha256, trace_binary=args.trace_bin,
                         planner=args.koff_bin, parity_binary=args.parity_bin, results=args.results, reusable_trace=args.trace)
        print(json.dumps({"ok": True, "build_id": record["build_id"], "output": record["output"]["file"],
                          "sha256": record["output"]["sha256"], "layout": record["layout"]}, indent=2))
        return 0
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        print(f"ERROR: {exc}", file=__import__("sys").stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
