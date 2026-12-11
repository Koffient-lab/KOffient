# Independent Android Lab review

Act as the senior reviewer for Koffient Lab. The user explicitly requested Claude Fable to work with the manager and technical lead. Read-only review: do not modify any files, run builds, operate the phone, install anything, or read account credentials/configuration/personal chat histories.

Review only `apps/lab-android/app/src/main/`, `apps/lab-android/app/src/test/`, `apps/lab-android/README.md`, and `docs/WORKLOG-2026-12-11.md`. You may read the two synthetic host smoke results/logs in `C:/koffient-work/native-smoke-tools/` (granite-result.json, qwen-result.json, granite.log, qwen.log). Do not inspect other directories outside the project.

The main goal is a usable on-device application, fixing redundant prompt computation, memory retention after backgrounding, cancellation and persistence. The full MVP also requires binary .koff, Rust Core and a KMP API; these are absent, so do not equate this standalone Lab with a finished SDK.

Current changes:
- A process owns one session and one native worker. Native calls except prepare/cancel are serialized.
- Idle background release uses a 1.5-second grace period; completed background operations persist the final answer and unload before releasing the foreground service.
- Android trim callbacks are checked against current MemoryInfo.lowMemory before interrupting visible work. Real OnePlus 9R API32 sends RUNNING_CRITICAL despite lowMemory=false and 1.6-2GB available.
- Native unload purges freed allocator pages. Observed RSS 1422828 -> 123060 KiB in 246ms.
- Disk prefix cache has per-file 128MiB and total 256MiB/3-file limits, atomic saves, model-file identity in keys, validation, repair after corruption, fallback after lost live state. Batch allocation matches actual decode chunks (128).
- Chat snapshots and metadata run on a serial IO dispatcher, pending snapshots are coalesced, final commit is awaited before FGS teardown; reopening awaits pending saves. Chat metadata uses rebuildable sidecars.
- Composer/dialg drafts survive navigation/recreation. Stop available for load/warmup as well as generation; settings scroll; empty functions field means [] instead of silently restoring six functions.

Verification to date: 36 JVM test executions passed; Android release/lint successful; CTest policy tests passed; actual Granite and Qwen CPU host smoke passed production JNI code for cache reuse/load/corruption/repair. On OnePlus9R, two new chats reused 1233 cached tokens with TTFT 503/909ms. Quality caveat: Granite sometimes calls send_message for a simple text response when six tools are enabled; the app never executes calls. The broader quality suite is not replaced by these smoke tests.

Return a concise Russian review with concrete P0/P1/P2 findings, exact paths and line locations, reproduction or causal evidence, and suggested minimum fixes. Focus on resource lifetimes, lifecycle/service races, cache correctness, persistence/data loss, misleading UI states, and missing meaningful tests. If no serious issue is found, say so and list limits of your review. Do not invent device results. The manager is continuing physical-phone tests in parallel.
