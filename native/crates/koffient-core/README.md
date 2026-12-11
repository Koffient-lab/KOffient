# Rust Core

`koffient-core` owns runtime handles, model file descriptors, execution exclusion,
cancellation state and backend lifetime. Its C ABI is in `include/koffient_core.h`.
The engine adapter supplies llama.cpp execution; the core does not duplicate model
weights or copy a container into a `Vec`.

Loading `.koff` validates its directory and section CRCs with a bounded 64 KiB
streaming buffer. Only an explicit GGUF/llama.cpp manifest is accepted by this
runtime. The validated payload must end at physical EOF. The same open descriptor,
payload offset and length go to the backend, which duplicates the descriptor and
uses `llama_model_load_from_file_ptr` with non-mmap loading. No extracted GGUF is
created. Raw GGUF v2/v3 is also accepted as an explicit baseline path.

Do not modify a model file while it is loaded. CRC is corruption detection, not
authentication. A `.koff` load currently revalidates the full payload on every
load; its IO cost must be included in benchmarks, not hidden as a warm cache hit.

Call `create → prepare → load → prepare → run` and eventually `unload` or `close`.
`prepare` arms cancellation before scheduling an operation; load/run must not
clear a Stop request already queued. Run operation 1 warms the fixed prefix and
operation 2 generates a chat response. Results use the Lab UTF8 JSON contract;
progress/token callbacks are synchronous and must not unwind across FFI.

All heavy calls are exclusive. `cancel` is safe concurrently with load/run.
`close` returns `KOFF_BUSY` while work is in flight: cancel, wait, then close.
Registry IDs reject stale handles, and reference counting keeps backend resources
alive through concurrent cancellation. Android's KMP wrapper implements this wait
on its dedicated worker. The current llama adapter permits one runtime per process;
the registry itself supports multiple independent backend instances.

Tests with an instrumented backend verify ownership, stale IDs, cancelling queued
loads, invalid containers and concurrent cancel/close. They do not measure model
quality or prove llama execution. Real-model integration has a separate host and
phone acceptance record.

```sh
cargo test -p koffient-core
cargo clippy -p koffient-core --all-targets --no-deps -- -D warnings
rustup target add aarch64-linux-android
cargo build --locked -p koffient-core --release --target aarch64-linux-android
```

The Android output is a static archive. NDK CMake links it into the JNI shared
library; no external model service or accelerator is required.
