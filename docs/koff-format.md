# KOFF binary container, versions 0.1–0.3

Status: implementation contract for `native/crates/koffient-format`. KOFF 0.1/0.2
are the ONNX format from `origin/koffient-format` (`286fc14`). Version 0.3 adds
an explicitly typed GGUF/llama.cpp payload without changing the existing byte layout.
See [ADR 0001](adr/0001-gguf-container.md) and the compatible optional
[metadata extension](adr/0002-optional-model-metadata.md).

All integer fields are unsigned and little-endian. All offsets are absolute file
offsets except tensor offsets in a KTL1 layout, which are relative to its external
weights section. No compression, executable code, or archive is embedded by KOFF.

## Header: exactly 64 bytes

| Offset | Bytes | Field |
|---|---:|---|
| 0 | 4 | ASCII `KOFF` |
| 4 | 2 | Major version, 0 |
| 6 | 2 | Minor version, 1, 2, or 3 |
| 8 | 4 | Flags, must be zero |
| 12 | 4 | Header size, must be 64 |
| 16 | 8 | Exact physical file size |
| 24 | 8 | Section directory offset, at least 64 |
| 32 | 8 | Directory length, positive multiple of 48 |
| 40 | 24 | Reserved, all zero |

Readers reject unsupported versions; they must not guess a backend or parse a new
version as an old one. There are at most 4096 directory entries. The header,
directory, and all section ranges must fit inside the physical file and be disjoint.
Offset-plus-length arithmetic is checked before conversion to a host index.

## Directory entry: exactly 48 bytes

| Offset | Bytes | Field |
|---|---:|---|
| 0 | 4 | Section kind |
| 4 | 4 | Flags: bit 0 means critical; all other bits rejected |
| 8 | 8 | Section offset |
| 16 | 8 | Section byte length, nonzero |
| 24 | 8 | Logical length, must equal byte length |
| 32 | 4 | Alignment, power of two from 1 through 1,048,576 |
| 36 | 4 | Section ID |
| 40 | 4 | CRC32 IEEE 802.3 of the exact section bytes |
| 44 | 4 | Reserved, zero |

The section offset must be divisible by alignment. A `(kind, id)` pair is unique.
CRC32 detects accidental corruption, not authenticity. A correctly recalculated
CRC does not make an untrusted model safe or identify its publisher.

Known kinds: 1 = manifest; 2 = model payload; 3 = ONNX external weights;
4 = ONNX topology layout; 5 = optional model metadata. Unknown critical kinds are rejected. Unknown noncritical
kinds are range-checked and checksum-checked but otherwise ignored. Padding has no
meaning and is not included in section checksums; writers zero it.

## KMF1 manifest

Exactly one manifest section is required. Its size is at most 4116 bytes.

| Offset | Bytes | Field |
|---|---:|---|
| 0 | 4 | ASCII `KMF1` |
| 4 | 2 | Model format |
| 6 | 2 | Required backend hint |
| 8 | 4 | UTF-8 model name length, 1 through 4096 |
| 12 | 4 | Referenced model payload section ID |
| 16 | 4 | Reserved, zero |
| 20 | variable | Model name, exact length with no trailing bytes |

Supported pairs are `(1, 1)` = ONNX / ONNX Runtime and `(2, 2)` = GGUF / llama.cpp.
Unknown values and mismatched pairs are errors. There must be exactly one payload
section matching the manifest's payload ID. Public Rust enums are `ModelFormat`
and `Backend`; the original raw numeric manifest fields remain source compatible.

The binary manifest remains unchanged. Optional section 5 carries source revision,
license, tokenizer/chat references, quantization and runtime input provenance.
GGUF retains its tokenizer/chat bytes; the backend reads them from GGUF itself.
The external provenance record additionally carries the container SHA256.

## Optional model metadata (section 5)

At most one section, flags=0, KOFF 0.3 GGUF only, before the final payload.
UTF-8 JSON, 1..4,194,304 bytes. Schema version 1 has these required fields:

| Field | Contract |
|---|---|
| `metadata_version` | integer 1 |
| `model_id`, `model_name` | nonempty package ID; name equals the KMF1 model name |
| `source`, `model_revision` | `hf:owner/repository@40lowerhex`; matching full revision |
| `license`, `license_sha256` | known declared licence ID; 64 lowerhex SHA256 of copied licence text |
| `quantization` | nonempty prepared-package recipe |
| `payload` | `format="gguf"`, exact integer `bytes`, 64 lowerhex `sha256` |
| `tokenizer` | `format="gguf-embedded"`, `chat_template_key="tokenizer.chat_template"` |
| `runtime` | `engine="llama.cpp"`, nonempty `engine_tag`, additional declared settings |

Top-level unknown fields and duplicate known fields are rejected. Before JSON
allocation, nesting is limited to 32 and structural punctuation to 65,536 tokens.
The section CRC and payload SHA256 are verified during the normal chunked scan.
Licence text and model-source claims are not independently authenticated.

`pack-gguf ... [name] [alignment] --manifest-input metadata.json` accepts this
normalized input schema; the Python wrapper builds it from a release package.
`inspect` emits the parsed metadata JSON. Container SHA256 must stay outside the
container to avoid a circular checksum. Older readers ignore section 5 semantics
because its critical flag is zero; new readers still accept files without it.

## Payload versions

### KOFF 0.1: opaque ONNX

The model payload is opaque ONNX bytes. KOFF validates container integrity, not ONNX
graph semantics. External weights/layout sections are forbidden in 0.1. Existing
`pack_onnx` and `koff pack` continue to write 0.1.

### KOFF 0.2: ONNX with optional external weights

ONNX may include one external weights section and one KTL1 layout section; either
both exist or neither does. ONNX external_data offsets refer to the beginning of
the weights section, not the beginning of the container. `pack_onnx_external` and
`koff pack-external` continue to write 0.2. The graph must already contain matching
`weights.bin` references. Container validation cannot prove that the ONNX graph's
references agree with the layout; the ONNX exporter/integration test checks this.

KTL1 begins with `KTL1`, alignment:u32, count:u32, reserved:u32=0, followed by exactly
`count` 24-byte records: tensor_id:u32, first_use_step:u32, offset:u64, length:u64.
Count is 1–1,000,000; alignment is a power of two from 16 through 1,048,576. IDs
are unique, lengths positive, offsets aligned, ranges disjoint and inside weights.
The planner physically orders weights by first consumer and preserves shared weights.

### KOFF 0.3: self-contained GGUF / llama.cpp

The GGUF pair `(2, 2)` requires version 0.3. ONNX pairs remain accepted by the new
reader, while existing ONNX writers retain their original versions. GGUF has these
additional requirements:

- Exactly one model payload section; ONNX weights/layout sections are forbidden.
- Payload alignment is at least 32 bytes; `pack-gguf` defaults to 4096.
- `payload.offset + payload.length == physical_file_size`: the payload is last,
  with no trailing section or padding. Therefore physical EOF is also payload EOF.
- Payload has at least the 24-byte GGUF header, magic `GGUF`, little-endian version
  2 or 3. Complete GGUF tensor/metadata/architecture validation remains the backend's
  responsibility. A valid container is not a claim that inference will succeed.
- Payload bytes are copied unchanged. There is no GGUF tensor rewrite or topology
  optimization in this extension. The existing ONNX topology feature remains separate.

The runtime may retain the validated file descriptor, seek a `FILE*` to the payload
offset and call llama.cpp `b12199` `llama_model_load_from_file_ptr`. Keep the file
immutable through validation/loading. A path reopened after validation could identify
a different file; do not treat an index as authorization to reopen arbitrary paths.
The backend must reject invalid GGUF counts/dimensions rather than trust the container
CRC. The EOF rule prevents reading subsequent container sections but is not a model
sandbox or a guarantee against malicious backend inputs.

## Streaming API and resource limits

`KoffIndex::read(&mut Read+Seek)` validates the header, directory, manifest, every
section CRC and optional KTL1 placements; it returns metadata and offsets only.
`read_with_progress(reader, callback)` takes `FnMut(u64, u64) -> bool`; values are
section bytes scanned and total section bytes, excluding padding. Returning false
cancels CRC scanning at the next 64 KiB boundary with `FormatError::Cancelled`.

GGUF validation keeps one 64 KiB buffer, at most 4096 section records/ranges, and a
manifest of at most 4116 bytes. Memory does not grow with model payload size. ONNX
layout validation additionally stores at most one million `(id, start, end)` records
(24 MB) to check duplicates/overlaps; it never loads external weights. Read lengths
and count limits are checked before allocations. The file length is checked again
after validation; callers must still prevent concurrent modification of its contents.

`KoffFile::parse/read` is the legacy owning API and still keeps a full byte vector.
It delegates validation to the same streaming parser, avoiding a second validation
implementation. Mobile runtime callers must use `KoffIndex` instead.

`pack_gguf(input, output, name, alignment)` streams the payload in 64 KiB blocks into
an empty seekable output, calculates CRC while writing, then writes the directory
and valid header last. CLI output is created exclusively and synced after validation;
an existing file is never overwritten. On a reported error the CLI removes its own
incomplete output. A process killed mid-write may leave an invalid file, which must
be removed before retrying. Publication/renaming is the caller's responsibility.
