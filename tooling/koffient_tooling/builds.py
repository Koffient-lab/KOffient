"""Our own model files: fetch the source from Hugging Face, convert it to GGUF, quantize it.

Every step appends one record to builds.jsonl. The records chain: a quantized file points to the converted file it
was made from, the converted file points to the fetched source. Measurement records find their file here by sha256.
"""

from __future__ import annotations

import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

from . import record as runs
from .model import describe_model, sha256_file

SCHEMA_VERSION = 1
BUILDS_FILE = "builds.jsonl"
KINDS = ("fetch", "convert", "quantize", "imatrix", "transform")
CONVERTER = "convert_hf_to_gguf.py"
QUANTIZER = "llama-quantize.exe"
IMATRIX = "llama-imatrix.exe"
# Packages that decide what the converter writes; their versions go into the build record.
CONVERTER_PACKAGES = ("torch", "transformers", "numpy", "sentencepiece", "safetensors", "tokenizers")

_REQUIRED = {
    "schema_version": int,
    "build_id": str,
    "started_at": str,
    "kind": str,
    "status": str,
    "tooling_commit": str,
    "recipe": str,
    "output": dict,
    "raw_dir": str,
}


class BuildError(RuntimeError):
    pass


def recipe_name(qtype: str, embedding_type: str | None = None, imatrix: bool = False,
                tensor_types: list[str] | None = None) -> str:
    """Short name of a quantization recipe: the llama-quantize type plus overrides,
    e.g. `q4_k_m-emb-q5_0-imat` or `q4_0-imat-ffn_down-q4_0`."""
    name = qtype.lower()
    if embedding_type:
        name += f"-emb-{embedding_type.lower()}"
    if imatrix:
        name += "-imat"
    for spec in tensor_types or []:
        pattern, _, ttype = spec.partition("=")
        name += f"-{runs.slug(pattern)}-{runs.slug(ttype)}"  # a regex pattern must not leak into the file name
    return name


def new_build_id(kind: str, model_slug: str, recipe: str, now: datetime | None = None) -> str:
    now = now or datetime.now(timezone.utc)
    return "-".join([now.strftime("%Y%m%dT%H%M%SZ"), kind, runs.slug(model_slug), runs.slug(recipe)])


def validate(record: dict) -> None:
    for key, expected in _REQUIRED.items():
        if key not in record:
            raise ValueError(f"record is missing '{key}'")
        if not isinstance(record[key], expected):
            raise ValueError(f"record field '{key}' must be {expected.__name__}")
    if record["kind"] not in KINDS:
        raise ValueError(f"kind must be one of {KINDS}")
    if record["status"] == "ok":
        needed = {"fetch": ("dir", "files"), "imatrix": ("file", "sha256")}.get(record["kind"],
                                                                                ("file", "sha256", "passport"))
        missing = [key for key in needed if key not in record["output"]]
        if missing:
            raise ValueError(f"status is ok but the output block is missing {missing}")
        if record["kind"] != "fetch" and not record.get("input"):
            raise ValueError(f"a '{record['kind']}' record needs an 'input' block")
    elif record["status"] == "failed":
        if not record.get("error"):
            raise ValueError("a failed record needs an 'error'")
    else:
        raise ValueError("status must be 'ok' or 'failed'")


def append(record: dict, results_dir: Path) -> Path:
    validate(record)
    results_dir.mkdir(parents=True, exist_ok=True)
    path = results_dir / BUILDS_FILE
    with open(path, "a", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    return path


def load(results_dir: Path) -> list[dict]:
    path = results_dir / BUILDS_FILE
    if not path.is_file():
        return []
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def find_by_sha(records: list[dict], sha256: str) -> dict | None:
    """The latest successful build that produced a file with this checksum."""
    found = None
    for record in records:
        if record["status"] == "ok" and record["output"].get("sha256") == sha256:
            found = record
    return found


def find_fetch(records: list[dict], source_dir: Path) -> dict | None:
    found = None
    for record in records:
        if record["kind"] == "fetch" and record["status"] == "ok" \
                and Path(record["output"]["dir"]).resolve() == source_dir.resolve():
            found = record
    return found


def build_ref(records: list[dict], sha256: str) -> dict | None:
    """What a measurement record stores about a file we built ourselves; None for files we did not build."""
    build = find_by_sha(records, sha256)
    if build is None:
        return None
    return {"build_id": build["build_id"], "recipe": build["recipe"], "source": build["source"]}


def attach(model: dict, results_dir: Path) -> dict:
    """Add the build reference to a model passport of a measurement record; fill `source` from it when empty."""
    ref = build_ref(load(results_dir), model["sha256"])
    model["build"] = ref
    if ref and not model.get("source"):
        model["source"] = ref["source"]
    return model


def _base_record(kind: str, build_id: str, started: datetime, recipe: str, source: str | None) -> dict:
    return {
        "schema_version": SCHEMA_VERSION,
        "build_id": build_id,
        "started_at": started.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "kind": kind,
        "status": "failed",
        "error": None,
        "tooling_commit": runs.tooling_commit(),
        "recipe": recipe,
        "source": source,
        "input": None,
        "tool": None,
        "args": None,
        "output": {},
        "raw_dir": f"raw/builds/{build_id}",
    }


def _file_passport(path: Path) -> dict:
    """Output block for a GGUF file: checksum and contents, plus the type the vocabulary table got."""
    import gguf

    passport = describe_model(path)
    types = {t.name: t.tensor_type.name for t in gguf.GGUFReader(str(path)).tensors
             if t.name in ("token_embd.weight", "output.weight")}
    return {"file": str(path), "sha256": passport.pop("sha256"), "file_bytes": passport["file_bytes"],
            "vocab_tensor_types": types, "passport": passport}


def fetch(repo: str, revision: str, work: Path, results: Path) -> dict:
    """Download every file of a Hugging Face model repository at a fixed revision and record the checksums."""
    from huggingface_hub import HfApi, snapshot_download

    started = datetime.now(timezone.utc)
    source = f"hf:{repo}@{revision}"
    model_slug = repo.split("/")[-1].lower()
    record = _base_record("fetch", new_build_id("fetch", model_slug, revision[:7], started), started, "source",
                          source)
    record["source_repo"] = {"repo": repo, "revision": revision}
    try:
        if len(revision) != 40:
            raise BuildError("pass the full 40-character commit hash as --revision, not a branch name")
        info = HfApi().model_info(repo, revision=revision, files_metadata=True)
        expected = {s.rfilename: s.lfs.sha256 for s in info.siblings if s.lfs}
        card = info.card_data.to_dict() if info.card_data else {}
        record["source_repo"]["license"] = card.get("license")
        out_dir = work / "sources" / model_slug / revision[:7]
        snapshot_download(repo, revision=revision, local_dir=str(out_dir))
        files = {}
        for path in sorted(p for p in out_dir.rglob("*") if p.is_file() and ".cache" not in p.parts):
            name = path.relative_to(out_dir).as_posix()
            digest = sha256_file(path)
            if name in expected and expected[name] != digest:
                raise BuildError(f"{name}: sha256 {digest} does not match the repository's {expected[name]}")
            files[name] = {"sha256": digest, "bytes": path.stat().st_size}
        record["output"] = {"dir": str(out_dir), "files": files}
        record["status"] = "ok"
    except (BuildError, OSError) as exc:
        record["error"] = f"{type(exc).__name__}: {exc}"
    append(record, results)
    return record


def _converter_tool(python: Path, llama_cpp: Path) -> dict:
    def git(*args: str) -> str | None:
        proc = subprocess.run(["git", "-C", str(llama_cpp), *args], capture_output=True, text=True, timeout=60)
        return proc.stdout.strip() if proc.returncode == 0 else None

    probe = ("import importlib.metadata as m, json; "
             f"print(json.dumps({{p: m.version(p) for p in {list(CONVERTER_PACKAGES)!r}}}))")
    proc = subprocess.run([str(python), "-I", "-c", probe], capture_output=True, text=True, timeout=120)
    if proc.returncode != 0:
        raise BuildError(f"cannot read package versions of {python}: {proc.stderr.strip()[:300]}")
    return {
        "name": "llama.cpp " + CONVERTER,
        "tag": git("describe", "--tags", "--exact-match"),
        "commit": (git("rev-parse", "--short", "HEAD") or "unknown"),
        "dirty": bool(git("status", "--porcelain", "--untracked-files=no")),
        "script_sha256": sha256_file(llama_cpp / CONVERTER),
        "python": str(python),
        "packages": json.loads(proc.stdout),
    }


def convert(source_dir: Path, model_name: str, outtype: str, work: Path, results: Path, *,
            python: Path, llama_cpp: Path) -> dict:
    """Convert a fetched Hugging Face model to GGUF with the converter script from the engine's own source tree."""
    started = datetime.now(timezone.utc)
    fetched = find_fetch(load(results), source_dir)
    source = fetched["source"] if fetched else None
    model_slug = runs.slug(model_name)
    record = _base_record("convert", new_build_id("convert", model_slug, outtype, started), started, outtype, source)
    raw = results / record["raw_dir"]
    try:
        if fetched is None:
            raise BuildError(f"{source_dir} was not fetched with `model fetch`: its origin is unknown")
        weights = {name: entry for name, entry in fetched["output"]["files"].items()
                   if name.endswith((".safetensors", ".bin", ".json", ".txt", ".model"))}
        record["input"] = {"dir": str(source_dir), "fetch_build_id": fetched["build_id"], "files": weights}
        record["tool"] = _converter_tool(python, llama_cpp)
        out = work / "models" / model_slug / fetched["source_repo"]["revision"][:7] / f"{model_slug}-{outtype}.gguf"
        if out.exists():
            raise BuildError(f"{out} already exists; remove it first")
        out.parent.mkdir(parents=True, exist_ok=True)
        raw.mkdir(parents=True, exist_ok=True)
        # The converter imports modules from its own folder, so it cannot run in isolated mode (-I). It reads the
        # downloaded folder as data only; -E -s keep environment variables and user site-packages out.
        args = ["-E", "-s", CONVERTER, str(source_dir), "--outtype", outtype, "--outfile", str(out),
                "--model-name", model_name]
        record["args"] = args
        with open(raw / "convert.log", "w", encoding="utf-8") as log:
            proc = subprocess.run([str(python), *args], cwd=llama_cpp, stdout=log, stderr=subprocess.STDOUT,
                                  timeout=3600)
        if proc.returncode != 0 or not out.is_file():
            raise BuildError(f"converter exited with {proc.returncode}, see {raw / 'convert.log'}")
        record["output"] = _file_passport(out)
        record["status"] = "ok"
    except (BuildError, OSError, subprocess.TimeoutExpired) as exc:
        record["error"] = f"{type(exc).__name__}: {exc}"
    append(record, results)
    return record


def tie_output(input_path: Path, results: Path) -> dict:
    """Write a copy of a converted GGUF without `output.weight` when it is a byte-identical copy of `token_embd`.

    Some checkpoints store lm_head separately although the embeddings are tied (Qwen3-0.6B); the converter keeps it,
    so the vocabulary table is in the file twice. Without the output tensor llama.cpp uses token_embd for both.
    """
    import gguf

    started = datetime.now(timezone.utc)
    records = load(results)
    input_sha = sha256_file(input_path)
    parent = find_by_sha(records, input_sha)
    model_slug, _, outtype = input_path.stem.rpartition("-")
    record = _base_record("transform", new_build_id("transform", model_slug, "tied", started), started, "tied",
                          parent["source"] if parent else None)
    try:
        if parent is None or parent["kind"] != "convert":
            raise BuildError(f"{input_path} was not made by `model convert`")
        record["input"] = {"file": str(input_path), "sha256": input_sha, "build_id": parent["build_id"]}
        reader = gguf.GGUFReader(str(input_path))
        tensors = {t.name: t for t in reader.tensors}
        out_t, emb_t = tensors.get("output.weight"), tensors.get("token_embd.weight")
        if out_t is None or emb_t is None:
            raise BuildError("the file has no separate output.weight: nothing to tie")
        if out_t.tensor_type != emb_t.tensor_type or bytes(out_t.data.tobytes()) != bytes(emb_t.data.tobytes()):
            raise BuildError("output.weight differs from token_embd.weight: tying would change the model")
        out = input_path.with_name(f"{model_slug}-tied-{outtype}.gguf")
        if out.exists():
            raise BuildError(f"{out} already exists; remove it first")
        arch = reader.get_field(gguf.Keys.General.ARCHITECTURE).contents()
        writer = gguf.GGUFWriter(str(out), arch=arch, endianess=reader.endianess)
        for field in reader.fields.values():
            if field.name == gguf.Keys.General.ARCHITECTURE or field.name.startswith("GGUF."):
                continue
            val_type = field.types[0]
            sub_type = field.types[-1] if val_type == gguf.GGUFValueType.ARRAY else None
            writer.add_key_value(field.name, field.contents(), val_type, sub_type=sub_type)
        kept = [t for t in reader.tensors if t.name != "output.weight"]
        for t in kept:
            writer.add_tensor_info(t.name, t.data.shape, t.data.dtype, t.data.nbytes, t.tensor_type)
        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_ti_data_to_file()
        for t in kept:
            writer.write_tensor_data(t.data, tensor_endianess=reader.endianess)
        writer.close()
        record["args"] = ["drop output.weight (identical to token_embd.weight)"]
        record["output"] = _file_passport(out)
        record["status"] = "ok"
    except (BuildError, OSError) as exc:
        record["error"] = f"{type(exc).__name__}: {exc}"
    append(record, results)
    return record


def imatrix(input_path: Path, calibration: list[Path], results: Path, *, engine_dir: Path, chunks: int = 200,
            gpu_layers: str | None = None, threads: int = 16) -> dict:
    """Importance matrix of a converted model over calibration text, for quantize --imatrix."""
    from .quality.server import ServerError, describe_host_engine

    started = datetime.now(timezone.utc)
    records = load(results)
    input_sha = sha256_file(input_path)
    parent = find_by_sha(records, input_sha)
    model_slug = input_path.stem.rsplit("-", 1)[0]
    record = _base_record("imatrix", new_build_id("imatrix", model_slug, f"c{chunks}", started), started,
                          "imatrix", parent["source"] if parent else None)
    raw = results / record["raw_dir"]
    try:
        if parent is None or parent["kind"] not in ("convert", "transform"):
            raise BuildError(f"{input_path} was not made by `model convert` (or `model tie-output` from it)")
        raw.mkdir(parents=True, exist_ok=True)
        text = raw / "calibration.txt"  # the exact text used, kept next to the record
        text.write_text("\n\n".join(p.read_text(encoding="utf-8") for p in calibration), encoding="utf-8",
                        newline="\n")
        record["input"] = {"file": str(input_path), "sha256": input_sha, "build_id": parent["build_id"],
                           "calibration": [{"file": str(p), "sha256": sha256_file(p)} for p in calibration],
                           "calibration_sha256": sha256_file(text)}
        tool = describe_host_engine(engine_dir)
        tool["binaries_sha256"][IMATRIX] = sha256_file(engine_dir / IMATRIX)
        record["tool"] = tool
        out = input_path.with_name(f"{model_slug}-imatrix-c{chunks}.gguf")
        if out.exists():
            raise BuildError(f"{out} already exists; remove it first")
        args = ["-m", str(input_path), "-f", str(text), "-o", str(out), "--chunks", str(chunks), "-c", "512",
                "-t", str(threads)] + (["-ngl", gpu_layers] if gpu_layers else [])
        record["args"] = args
        with open(raw / "llama-imatrix.log", "w", encoding="utf-8") as log:
            proc = subprocess.run([str(engine_dir / IMATRIX), *args], stdout=log, stderr=subprocess.STDOUT,
                                  timeout=7200)
        if proc.returncode != 0 or not out.is_file():
            raise BuildError(f"llama-imatrix exited with {proc.returncode}, see {raw / 'llama-imatrix.log'}")
        record["output"] = {"file": str(out), "sha256": sha256_file(out), "file_bytes": out.stat().st_size}
        record["status"] = "ok"
    except (BuildError, ServerError, OSError, subprocess.TimeoutExpired) as exc:
        record["error"] = f"{type(exc).__name__}: {exc}"
    append(record, results)
    return record


def quantize(input_path: Path, qtype: str, results: Path, *, engine_dir: Path, embedding_type: str | None = None,
             imatrix_path: Path | None = None, tensor_types: list[str] | None = None, threads: int = 16) -> dict:
    """Quantize a file from `model convert` with llama-quantize from the official build of the same engine version.

    tensor_types: llama-quantize --tensor-type overrides, e.g. ["ffn_down=q4_0"].
    """
    from .quality.server import ServerError, describe_host_engine

    started = datetime.now(timezone.utc)
    recipe = recipe_name(qtype, embedding_type, imatrix=imatrix_path is not None, tensor_types=tensor_types)
    records = load(results)
    input_sha = sha256_file(input_path)
    parent = find_by_sha(records, input_sha)
    if parent is not None and parent["kind"] == "transform":
        recipe += f"-{parent['recipe']}"  # e.g. q4_k_m-tied: the transform is part of how the file was made
    model_slug = input_path.stem.rsplit("-", 1)[0]
    record = _base_record("quantize", new_build_id("quantize", model_slug, recipe, started), started, recipe,
                          parent["source"] if parent else None)
    raw = results / record["raw_dir"]
    try:
        if parent is None or parent["kind"] not in ("convert", "transform"):
            raise BuildError(f"{input_path} was not made by `model convert`: quantize only our own converted files")
        record["input"] = {"file": str(input_path), "sha256": input_sha, "build_id": parent["build_id"]}
        if imatrix_path is not None:
            imat = find_by_sha(records, sha256_file(imatrix_path))
            if imat is None or imat["kind"] != "imatrix" or imat["input"]["sha256"] != input_sha:
                raise BuildError(f"{imatrix_path} was not made by `model imatrix` for this input file")
            record["input"]["imatrix"] = {"file": str(imatrix_path), "sha256": imat["output"]["sha256"],
                                          "build_id": imat["build_id"]}
        quantizer = engine_dir / QUANTIZER
        if not quantizer.is_file():
            raise BuildError(f"{QUANTIZER} not found in {engine_dir}")
        tool = describe_host_engine(engine_dir)
        tool["binaries_sha256"][QUANTIZER] = sha256_file(quantizer)
        record["tool"] = tool
        out = input_path.with_name(f"{model_slug}-{recipe}.gguf")
        if out.exists():
            raise BuildError(f"{out} already exists; remove it first")
        overrides = []
        if embedding_type:
            # With a shared vocabulary table llama.cpp gives token_embd the output type; set both to be explicit.
            overrides = ["--output-tensor-type", embedding_type, "--token-embedding-type", embedding_type]
        if imatrix_path is not None:
            overrides += ["--imatrix", str(imatrix_path)]
        for spec in tensor_types or []:
            overrides += ["--tensor-type", spec]
        args = [*overrides, str(input_path), str(out), qtype.upper(), str(threads)]
        record["args"] = args
        raw.mkdir(parents=True, exist_ok=True)
        with open(raw / "llama-quantize.log", "w", encoding="utf-8") as log:
            proc = subprocess.run([str(quantizer), *args], stdout=log, stderr=subprocess.STDOUT, timeout=3600)
        if proc.returncode != 0 or not out.is_file():
            raise BuildError(f"llama-quantize exited with {proc.returncode}, see {raw / 'llama-quantize.log'}")
        record["output"] = _file_passport(out)
        record["status"] = "ok"
    except (BuildError, ServerError, OSError, subprocess.TimeoutExpired) as exc:
        record["error"] = f"{type(exc).__name__}: {exc}"
    append(record, results)
    return record
