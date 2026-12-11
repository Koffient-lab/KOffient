# ADR 0002 — Optional model provenance inside KOFF 0.3

Status: accepted for this integration on 2026-12-11. The integration owner approved
the format/Core/Python contract before implementation. This extends ADR 0001;
it does not change payload format, C ABI, or GGUF tensor layout.

Section kind **5**, flags **0** (noncritical), contains UTF-8 JSON input metadata.
It is optional, appears at most once, and currently applies to GGUF/llama.cpp
KOFF 0.3. The binary KMF1 manifest remains unchanged. The payload still ends at
physical EOF; metadata is stored before it. Consumers must obtain the payload
offset from the directory instead of assuming 4096.

Schema version 1 records model id/name, fixed source revision, licence and licence
text SHA256, quantization recipe, payload format/byte length/SHA256, embedded
tokenizer/chat-template references, and the declared runtime settings. It contains
input provenance only. A container SHA cannot appear inside itself and remains
in the external `.koff.provenance.json` beside the copied licence text. The exact
schema is in [the wire specification](../koff-format.md).

The Python wrapper derives JSON from the existing prepared package and passes
it to `koff pack-gguf ... --manifest-input metadata.json`. The CLI accepts this
normalized schema for standalone use; it does not interpret an arbitrary release
manifest as if it were this schema. `inspect` prints validated metadata as JSON.

## Compatibility

The header version remains 0.3 and the directory structure is unchanged. The
pre-extension reader already validates CRCs of unknown noncritical sections and
skips their semantics. It can therefore load a newly packaged file. New readers
continue accepting 0.3 GGUF files without section 5 and existing ONNX 0.1/0.2 files.
The Rust index gains optional parsed metadata; no C ABI structures/signatures change.

The new reader rejects invalid metadata when present. Older readers cannot enforce
source/SHA semantics they do not know; compatibility does not promise identical
validation strength. Metadata is not marked critical because the backend already
has sufficient execution information in the binary manifest and embedded GGUF.

## Validation and resources

JSON length is limited to 4 MiB before allocation. A lexical pre-check limits depth
to 32 and structural punctuation to 65,536 tokens before serde constructs a tree.
UTF-8, JSON/schema, duplicate known fields, identity/revision, licence presence,
payload/backend/tokenizer agreement, size and lowercase SHA256 syntax are checked.
Top-level unknown schema fields are rejected, including a container hash.

All sections retain CRC validation. The payload SHA is calculated in the same
64 KiB pass and compared with the embedded expected SHA. The packer also checks
SHA while copying, before writing the valid header. No extra payload read or
model-sized allocation is introduced by SHA. CRC/SHA prove integrity, not a
signature or independent proof of a licence.

The implementation adds serde, serde_json and sha2, locked in `native/Cargo.lock`.
Every KOFF load performs CRC and, when metadata exists, SHA validation. This cost
must be included in cold/warm measurements. Tokenizer/template execution semantics
remain the backend's responsibility. GGUF bytes and tensor order remain unchanged;
ONNX topological placement does not establish a topology optimization of GGUF.
