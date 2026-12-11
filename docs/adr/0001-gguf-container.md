# ADR 0001: reuse KOFF for the selected GGUF models

Date: 2026-12-11. Status: implemented in the isolated integration worktree; not merged.

## Context

The model preparation and Android Lab use Granite/Qwen GGUF through llama.cpp
`b12199`. The team clarified that ONNX is not mandatory and GGUF is acceptable.
The existing format branch (`286fc14`) implements a real section-based KOFF
container with ONNX topology packaging, but explicitly accepts only ONNX/ORT.
Reading that entire container into a `Vec<u8>` would add a full copy of model
weights to an already memory-sensitive Android process.

## Decision

Extend the existing byte layout instead of creating a competing container. Preserve
ONNX wire values, writers and topology tests. Assign GGUF model format 2 and
llama.cpp backend 2; write KOFF version 0.3 for this pair so an older reader rejects
it explicitly. Never mark GGUF as ONNX to pass an older validator.

Use a shared bounded-memory parser (`KoffIndex`) for stream validation and the
legacy owning API. Check all section CRCs in fixed-size chunks with a cancellation
callback. Stream GGUF packing, preserving the original payload bytes. Require that
the aligned GGUF payload be the final bytes of the file, allowing the existing
llama.cpp open-FILE loader to use a validated descriptor without extraction.

## Consequences

- Existing ONNX 0.1/0.2 files and APIs stay supported. No new runtime dependency is
  added to the format crate.
- GGUF file SHA256 and model output need not change. KOFF size overhead is padding,
  header/directory and a small manifest; it is not an optimization claim.
- The mobile bridge must keep the same file alive between validation and loading,
  preserve `LLAMA_LOAD_MODE_NONE`, and own cancellation/load/run/close correctly.
- KOFF integrity checks do not replace backend validation of malicious model metadata.
- The old ONNX topology algorithm remains a separate implemented feature; this work
  does not claim that GGUF tensors have been topologically rearranged.
- The existing preparation manifest retains SHA256, source revision and license.
  Adding those fields to KMF1 is deferred to a separately versioned change.
- Integration and phone measurements are still required before full MVP acceptance.

The complete wire contract and resource limits are in [koff-format.md](../koff-format.md).
