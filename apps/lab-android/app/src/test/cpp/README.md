# Native regression checks

Recorded host acceptance, exact final artifact identifiers and the limits of checkpoint timing
measurements are in [the 2026-12-11 native acceptance record](../../../../../../docs/NATIVE-ACCEPTANCE-2026-12-11.md).

The default target needs no model or Android device:

```sh
cmake -S . -B /path/to/host-tests -DLLAMA_DIR=/path/to/llama.cpp
cmake --build /path/to/host-tests
ctest --test-dir /path/to/host-tests --output-on-failure
```

It covers sticky history trimming, cache rollback rejection, checkpoint selection, model-file
identity changes, bounded checkpoint metadata and same-size payload corruption. Use the same pinned
`llama.cpp` source as the Android build (`b12199`).

CPU policy cases cover core_ctl isolation despite unchanged online masks, capacity recovery,
unreadable/invalid capacity and user limits. Android checks matching complete CPU clusters once a
second between decode graphs and applies `llama_set_n_threads` on the engine thread. It never writes
sysfs or changes system CPU configuration. Unavailable topology/capacity is logged once per model
load and preserves the configured limit. Idle pool polling is disabled. Phone comparisons are still
needed: a policy test cannot establish foreground or screen-off throughput.

## Real backend smoke test (Linux / WSL, CPU only)

`prefix_backend_smoke` compiles the production `lab_jni.cpp` with a minimal JNI byte-array/callback
shim. It loads actual GGUF weights, runs the model's real chat template and six tools, and checks:

- Fixed-prefix reuse for the first question and after live cache loss.
- Native unload, model reload, and checkpoint restoration from disk.
- Identical greedy output before and after restoring the same fixed-prefix checkpoint.
- Rejection of a corrupt checkpoint, one recomputation, and subsequent reuse of the repaired file.
- A graph abort after 48 streamed tokens, exact native KV preservation, and continuation.
- Context overflow, retention of the selected history boundary on the next request, and history reuse.
- One recent-conversation snapshot on ordinary unload, native KV byte equivalence after reload, and continuation.
- The per-file cache size limit and Qwen template reasoning delimiters (including quoted content).

Optional final argument `f16` selects an f16 K cache. Without it, K is q8_0 and V remains f16.
Checkpoints stream to disk: fixed prefix is capped at 192 MiB, one recent conversation at 256 MiB,
and the native cache directory at 512 MiB including the temporary write. No full KV RAM copy is kept.
The recent snapshot is skipped after cancellation or critical pressure. Its write and seal/fsync
timings are logged separately; callers must retain foreground execution until ordinary unload returns.

Candidate 6 also skips a redundant recent write when the fixed-prefix file is at least 32 MiB,
was saved or fully verified in this model lifetime, its stat receipt is unchanged, and the live
untrimmed history adds only 1–128 tokens (one prefill batch) beyond that exact prefix. Short plain-chat
prefixes and trimmed windows retain the existing snapshot behavior. Missing/replaced/changed prefix
files fall back to saving recent. Loading any checkpoint still performs full integrity validation.
An older redundant recent can be discarded after bounded footer/header/prefix-token peeks; unverified
fields are used only to discard the disposable file, never to restore state or select a history window.

`prefix_backend_smoke ... --recent-policy` uses the selected Granite with a fixed 2026-12-11 date and
the stock six-tool definitions. It exercises the real 1233-token / 77,354,564-byte prefix, stale recent
eviction, short history reconstruction, missing-prefix fallback, long-tail exact KV restoration,
and preservation of a useful recent snapshot for the 43-token plain-chat prefix.
It also verifies that a repeated in-memory warmup refreshes the prefix receipt, asserts the actual
short tail before missing-prefix fallback, and mutates a same-size prefix with a deterministic
timestamp change before checking fallback, integrity rejection and recovery.

`prefix_backend_smoke ... --recent-ancestor` checks a large recent checkpoint followed by short
continuations. A dirty state with zero additional tokens and cumulative tails of at most 128 tokens
must keep the verified file's bytes, size, inode and timestamps unchanged. After unloading and
reloading, full history must resume from that ancestor. Once the cumulative tail exceeds 128 tokens,
a new fully valid checkpoint must replace it. The fixture records actual model token counts rather
than requiring a particular freeform response length.
The threshold-crossing sequence uses several steps smaller than 128 tokens, separated by unload/load,
so counting only the last step cannot pass. It also bounds the resumed prefill and checks the dirty
flag resets after successful retention/save; an unchanged file caused by a failed save is insufficient.

Long greedy continuations can diverge between cold and cached inference because batch shape changes
floating-point rounding. The smoke records text equality but checks exact KV bytes and successful
continuation instead of treating freeform text equality as a model-quality score.

Copy only the NDK's `jni.h` into a separate include directory. Do not add the complete Android sysroot
to the host compiler's include paths. The test uses Linux's libc, not Android's.

```sh
cmake -S . -B /path/to/backend-tests \
  -DLLAMA_DIR=/path/to/llama.cpp \
  -DLAB_BACKEND_SMOKE=ON \
  -DLAB_JNI_INCLUDE_DIR=/path/to/directory-containing-jni-header \
  -DCMAKE_BUILD_TYPE=Release
cmake --build /path/to/backend-tests --target prefix_backend_smoke -j 4
/path/to/backend-tests/prefix_backend_smoke \
  /path/to/model.gguf /path/to/disposable-test-cache ../../main/assets/tools.json
```

Use a disposable cache directory: the test deliberately corrupts and repairs its own checkpoint.
It prints one JSON result to stdout and diagnostic logs to stderr. GPU backends are disabled in this
test target. Host results verify native behavior; Android lifecycle, phone memory and timings still
require device tests. On WSL, keep the build directory outside `/tmp` if that directory is a tmpfs.

## Rust Core and SDK JNI integration

Build the real host Rust static library from the repository root, then enable the additional target:

```sh
export CARGO_TARGET_DIR=/path/to/separate-host-rust-target
cargo build --manifest-path native/Cargo.toml -p koffient-core -p koffient-cli --release
cmake -S apps/lab-android/app/src/test/cpp -B /path/to/backend-tests \
  -DLLAMA_DIR=/path/to/llama.cpp -DLAB_CORE_SMOKE=ON \
  -DLAB_JNI_INCLUDE_DIR=/path/to/directory-containing-jni-header \
  -DKOFFIENT_CORE_INCLUDE_DIR="$PWD/native/crates/koffient-core/include" \
  -DKOFFIENT_CORE_LIBRARY="$CARGO_TARGET_DIR/release/libkoffient_core.a" \
  -DCMAKE_BUILD_TYPE=Release
cmake --build /path/to/backend-tests --target core_backend_smoke -j 4
"$CARGO_TARGET_DIR/release/koff" pack-gguf /path/to/model.gguf /path/to/model.koff smoke
/path/to/backend-tests/core_backend_smoke \
  /path/to/model.gguf /path/to/model.koff /path/to/disposable-test-cache \
  apps/lab-android/app/src/main/assets/tools.json
```

This target calls the SDK JNI entry points, the real Rust registry and validation, and the actual
llama.cpp CPU backend. Both raw GGUF and packaged `.koff` must load, warm and generate. It also checks
callback cancellation, busy/stale handle rejection, singleton ownership, cleanup after an early
cancelled replacement, invalid container rejection and descriptor counts after close. The adapter
duplicates Core's validated descriptor, seeks to the payload, and keeps its stream open until llama
resources are destroyed; it does not extract a second GGUF or reopen the path.

The current native backend supports one live SDK runtime per process; a second create fails explicitly.
Legacy direct-GGUF JNI remains available for baseline probes when no SDK runtime owns the backend.

`core_backend_smoke --edge-only` runs without model weights. It checks final JSON containing a
truncated UTF-8 token, preserving partial content/metrics, and verifies that completed container
validation resets only the inactivity clock while cancellation and the overall 15-minute deadline
remain effective. These cases also run before each full Core smoke.
