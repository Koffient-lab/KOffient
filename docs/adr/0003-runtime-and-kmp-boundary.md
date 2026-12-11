# ADR 0003 — Rust Core ownership and Android KMP boundary

Status: implemented for the current Android MVP integration, 2026-12-11.
This records the integration decision; it does not claim separate approval from named team members.

## Context

The Lab previously called a llama.cpp JNI singleton directly. Container tooling alone did not establish the
required `.koff → Rust Core → native backend → Kotlin` execution path. The app already had serialized engine
work, history persistence and foreground-service ownership that needed to remain intact during integration.

## Decision

- Rust Core owns opaque `u64` registry IDs, the open model descriptor, cancellation, execution exclusion and
  backend lifetime. C ABI version 1 is defined in
  [`koffient_core.h`](../../native/crates/koffient-core/include/koffient_core.h), not by pointer casts in Kotlin.
- Core validates KOFF directory/bounds/checksums and optional payload SHA using a 64 KiB buffer. It passes the
  same descriptor plus payload offset/length to the registered llama adapter. The adapter duplicates the fd,
  loads without mmap and never extracts a second full GGUF file. Raw GGUF remains an explicit baseline path.
- `prepare/load/run/unload` are exclusive. `cancel` can run concurrently. `prepare` arms an idle runtime before
  work is submitted, so early Stop survives queueing. `close` returns BUSY while an operation is active; the
  Kotlin wrapper cancels and waits before destroying the handle. Borrowed callback buffers expire on return.
- `apps/lab-android/sdk` is the KMP module: common public configuration/listener/runtime types and an Android
  actual implementation with a dedicated executor. `load/warmup/chat/unload/close` suspend their callers.
  The AAR builds and packages Rust Core plus the native adapter. The app consumes this module.
- Backend results remain UTF-8 JSON bytes with `ok`, answer/error and statistics. The public SDK preserves this
  compatibility boundary; it does not promise a typed cross-backend result model. Invalid trailing token UTF-8
  is replaced with U+FFFD before JSON serialization, preserving the partial answer and metrics on cancellation.
- The current llama adapter permits one live engine per process. Android ARM64, CPU-only, is the supported
  target. iOS and multiple concurrent model instances are outside this MVP.

## Consequences and verification

The app's process session owns one runtime across Activity recreation. Foreground-service completion waits for
history persistence and any required background model release. Runtime cancellation, app lifecycle and cache
policy remain separate responsibilities with explicit ownership.

The format, adapter and KMP changes were coordinated between the implementation agents before integration;
existing ONNX container versions and the C ABI were preserved during later metadata/CRC changes. Rich metadata
has its own [compatible extension decision](0002-optional-model-metadata.md).

Core lifecycle tests exercise an instrumented backend, KMP tests exercise a fake JNI backend, and app tests cover
service/state/persistence failures. Real native and phone tests establish the complete chain separately.
See the [SDK contract](../../apps/lab-android/sdk/README.md) and
[phone acceptance report](../PHONE-QA-2026-12-11.md) for precise tested artifacts and limits.
