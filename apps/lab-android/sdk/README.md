# Koffient SDK (`:sdk`)

Kotlin Multiplatform module with the public API of the on-device engine, package `dev.koffient.sdk`.

| Source set | Contents |
|---|---|
| `commonMain` | `RuntimeConfig`, `EngineListener`, `expect class KoffientRuntime`. Kotlin stdlib only. |
| `androidMain` | `actual class KoffientRuntime`, the JNI declarations (`NativeBridge`), one engine thread per runtime. |
| `androidUnitTest` | Lifecycle tests of the Kotlin wrapper against a fake backend. |

## Platform support

- **Android only.** `androidTarget` is the single target: `compileSdk` 36, `minSdk` 31, Java 17, Kotlin 2.3.0,
  AGP 8.13.2. There is no iOS, desktop or JS implementation, and nothing in the module stands in for one. A new
  target needs its own `actual class KoffientRuntime`.
- **CPU only.** `RuntimeConfig` has no GPU or offload setting, so the API cannot request GPU inference.
- **The Android AAR includes the native library.** This module builds Rust Core and the llama adapter with NDK
  CMake, for `arm64-v8a`, targeting ARMv8.2-A with DotProd and FP16. This is the tested Snapdragon 870 CPU target,
  not a guarantee of compatibility with every older ARM64 processor. `NativeBridge` loads `koffient_lab`;
  the consuming app receives it through the AAR.
- `commonMain` imports nothing outside the Kotlin stdlib. With a single target Gradle does not compile it separately
  from Android, so the build does not enforce that; it holds because the three files have no such imports. Adding a
  second target would make Gradle check it.

## Build integration

The module declares its plugins without versions and takes AGP and the Kotlin Gradle plugin from the root build,
which already loads both (`apply false`). It needs two changes outside this directory:

```kotlin
// settings.gradle.kts
include(":app", ":sdk")

// app/build.gradle.kts
dependencies {
    implementation(project(":sdk"))
}
```

`kotlinx-coroutines-core:1.10.2` is an `implementation` dependency of the Android source set; no coroutine type is
part of the public API. `consumer-rules.pro` keeps the JNI-visible names if the application enables R8.

For the standalone AAR from the local release bundle, file dependencies do not carry a Maven POM. Add its runtime
dependency explicitly in a compatible Android/Kotlin project (the tested Kotlin version is 2.3.0):

```kotlin
dependencies {
    implementation(files("libs/koffient-sdk.aar"))
    implementation("org.jetbrains.kotlinx:kotlinx-coroutines-core:1.10.2")
}
```

The host application owns model-file placement, UI state and any foreground service/wake lock needed for background
execution. The Lab app provides that integration; creating `KoffientRuntime` alone does not start an Android service.

Checks (after the two changes above):

```
gradlew :sdk:testDebugUnitTest :sdk:assembleRelease
```

### Native symbols the library must export

`NativeBridge` is a Kotlin `object` with instance methods, so each function receives `(JNIEnv*, jobject, ...)`.

| Symbol | Kotlin signature |
|---|---|
| `Java_dev_koffient_sdk_NativeBridge_create` | `create(): Long` |
| `..._prepare` | `prepare(handle: Long)` |
| `..._cancel` | `cancel(handle: Long)` |
| `..._load` | `load(handle: Long, path: ByteArray, nCtx: Int, nThreads: Int, kvQ8: Boolean, cpuMask: Long): ByteArray` |
| `..._warmup` | `warmup(handle: Long, system: ByteArray, tools: ByteArray, enableThinking: Boolean, cacheDir: ByteArray, listener: EngineListener): ByteArray` |
| `..._chat` | `chat(handle: Long, messages: ByteArray, tools: ByteArray, enableThinking: Boolean, maxTokens: Int, listener: EngineListener): ByteArray` |
| `..._unload` | `unload(handle: Long)` |
| `..._close` | `close(handle: Long)` |

What the Kotlin side assumes about them:

- `cancel` is thread-safe and returns immediately while a heavy call runs. `prepare` only arms an idle runtime
  before work is enqueued; Rust Core rejects it with BUSY during a native operation.
- The listener is called on the thread that entered `warmup`/`chat`, by method name (`onProgress(II)V`,
  `onDelta([B)V`) on the object's class. That object is the SDK's wrapper, not the application's listener.
- `load`, `warmup` and `chat` never return `null`.

The Kotlin side never passes a handle to `prepare`/`cancel` after it has passed it to `close`, and calls `close`
at most once per handle.

## Lifecycle

```kotlin
// Constructed once by whatever owns inference for the process (a session object held by the Application).
// This adapter currently allows one live native engine per process; a second creation is rejected.
val runtime = KoffientRuntime()

// Starting an operation. prepare() clears a previous Stop; call it while nothing is in flight.
runtime.prepare()
scope.launch {
    val loaded = runtime.load(RuntimeConfig(path = modelPath, threads = bigCores, cpuMask = bigCoreMask))
    val warmed = runtime.warmup(system, tools, enableThinking = false, cacheDir, listener)
}

// Stop button, from any thread, at any time, including before the operation reached the engine thread.
runtime.cancel()

// Teardown. Stops the call in flight, waits for it, frees the handle, ends the engine thread.
runtime.close()
```

Rules:

- **One engine thread.** `load`, `warmup`, `chat`, `unload` and the native `close` run one at a time on a thread
  named `koffient-engine-<n>`, so the CPU affinity set by `load` applies to every later call.
- **Only `prepare()` clears cancellation.** A call does not clear it on entry. Without a `prepare()` before the
  next operation, that operation returns as cancelled.
- **`prepare()` requires an idle runtime.** Call it before submitting work; Rust Core rejects it during a native
  operation. Kotlin does not separately reject queued work, so callers must not arm a runtime with queued calls.
- **Cancelling the calling coroutine** while its call executes is forwarded to the backend like `cancel()`. The
  call throws `CancellationException` after the backend has returned. The flag stays set until `prepare()`. A call
  still waiting for the engine thread is dropped without touching the backend, but it completes only when the
  engine thread reaches it.
- **Listener callbacks** arrive on the engine thread and must be quick. None is delivered after the call returned
  or after `close()` was requested. If a callback throws, the call is cancelled and the exception is rethrown from
  `warmup`/`chat`; that call's JSON result is dropped.
- **`close()`** is safe to call twice, concurrently, and from a cancelled scope. Do not call it from a listener
  callback: it waits for the call that is delivering the callback.
- **After `close()`**: `load`, `warmup`, `chat`, `unload` and `prepare` throw `IllegalStateException`; `cancel` and
  `close` do nothing.
- **Validation** (`IllegalArgumentException`): `RuntimeConfig` rejects a blank `path`, `contextSize < 512` and
  `threads <= 0` when constructed; `chat` rejects `maxTokens <= 0`.
- If construction fails (library missing, `create` throws), nothing is left behind: the engine thread starts only
  with the first call.

## JSON result contract

`load`, `warmup` and `chat` return the backend's UTF-8 JSON as a `ByteArray`. The SDK passes it through and does
not parse, validate or version it. That keeps `commonMain` free of a JSON dependency and of `org.json`; the price
is that the result shape is a compatibility boundary between the application and the native library, not something
this module guarantees. A change in the backend's JSON reaches the application unnoticed by the SDK.

The shapes below are what the current C++ bridge produces (`app/src/main/cpp/lab_jni.cpp`, read on 2026-12-11).
The handle-based native library is expected to keep them; this module cannot check that.

Failure of any call: `{"ok":false,"error":"<text>"}`. The text may be user-facing Russian. A cancelled `load` or
`warmup` is a failure with `"error":"cancelled"`.

| Call | Success |
|---|---|
| `load` | `{"ok":true,"load_ms":<number>,"n_ctx":<int>,"desc":"<model description>"}` |
| `warmup` | `{"ok":true,"restored":"none"\|"disk"\|"memory","prefix_tokens":<int>,"ms":<number>,"cache_persisted":<bool>,"cache_bytes":<int>,"cache_limit_bytes":<int>}`, plus `"saved_bytes"` when `restored` is `"none"` |
| `chat` | `{"content":"...","reasoning":"...","tool_calls":[{"name":"...","arguments":"<JSON text>","id":"..."}],"ok":true,"stop":"eog"\|"max"\|"cancel"\|"timeout"\|"error","dropped_turns":<int>,"metrics":{"ttft_ms","prompt_cached","prompt_new","prompt_ms","prompt_tps","gen_tokens","gen_tps","total_ms","n_ctx","kv_used"}}` |

A `chat` stopped before generation starts returns only
`{"ok":true,"content":"","tool_calls":[],"stop":"cancel"|"timeout"}`, without `reasoning`, `metrics` or
`dropped_turns`. Read those fields as optional.

`onDelta` bytes are raw token text. One token can end inside a UTF-8 sequence, so append the bytes to a buffer and
decode the buffer, not each delta.

## Tests

`KoffientRuntimeLifecycleTest` runs on the host JVM with a fake `EngineBackend`. It covers the single engine
thread, close-twice, use after close, `close()` during a call, no listener delivery after close, cancellation that
is not cleared on entry, forwarding of caller cancellation, a throwing listener and argument validation.

It does not load `libkoffient_lab.so` and proves nothing about the native side: the handle registry, where the
backend checks cancellation, CPU affinity and the JSON shapes above are outside its reach.
