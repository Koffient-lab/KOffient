# Independent integration review

Read-only review of the newly integrated Koffient runtime. User authorized Claude Fable to act as senior reviewer.
Read/Glob/Grep only. No edits, builds, device commands, subprocesses, network, or subagents. Do not read credentials,
chat histories, unrelated user files or Claude session logs. Read only the source/tests/README paths below.

Review current main workspace paths:
- native/crates/koffient-core/** and native/crates/koffient-format/** (exclude target/build output)
- apps/lab-android/sdk/src/** and sdk/README.md
- apps/lab-android/app/src/main/cpp/** and app/src/test/cpp/**
- apps/lab-android/app/src/main/java/dev/koffient/lab/{ChatSession,InferenceService,KmpInferenceEngine,MainActivity,LabApplication}.kt
- apps/lab-android/app/src/test/java/dev/koffient/lab/**

Goal: find concrete ownership, cancellation, FFI/JNI, fd/offset, cache corruption, background cleanup and state
machine failures before the final phone pass. C++ Core adapter is completing concurrently: distinguish missing
unfinished integration from a proven bug. Do not claim tests were run. Avoid speculative platform claims that
require source/API verification outside your allowed paths. Return at most five high-impact findings with exact
file/line, trigger, consequence, proposed fix and a regression scenario. State what is an unverified hypothesis.

Key contracts:
- Rust registry IDs own backend lifetime and the open model descriptor; callbacks must not unwind. load/run/prepare/
  unload are exclusive, cancel concurrent, close BUSY until work returns. Model FILE is a duplicate fd positioned
  at a validated payload offset. GGUF payload ends at physical EOF. No model-sized RAM copy/extraction.
- Current llama adapter deliberately supports one live Core backend per process; second creation must reject.
- KMP uses one dedicated engine thread, serialized calls, cancel-before-dispatch is preserved. close waits for in-flight
  work and destroys exactly once. NativeBridge prepare/cancel/unload/close return Unit, report failures via JNI exception.
- Fixed prefix capped192MiB, one recent conversation capped256MiB, combined512MiB; CRC-sealed atomic checkpoints.
- Idle onStop cleanup now starts a foreground-service operation immediately, waits1.5s, then releases while FGS/wake
  lock remain active. Returning during grace retains model. If service startup fails, cancel flag skips optional recent
  checkpoint and a plain unload releases RAM. Critical idle pressure also cancels before unload.
- No GPU use. Raw GGUF is the explicit baseline; KOFF payload is byte-identical. Header validation/packaging alone is
  not proof of quality, performance or Android readiness. KMPAndroid-only support is intentional.

Validation already run by root/agents: 47 app JVM +8 SDK JVM checks,31 Rust tests,94 Python tests, C++ policy and real
Granite/Qwen CPU tests for abort KV preservation, same-size checkpoint corruption, recent restore/sticky trimming.
Final Core native smoke and final integrated phone APK are still pending. Do not turn these facts into an approval
of paths you did not inspect.
