# Koffient Lab (Android)

Internal app for testing the MVP models by hand on a phone: chat with the model, see its tool calls (shown, never
executed; the tester can answer for a function), and the cost of every answer (time to first token, tokens/s).

The integration under test is Compose → KMP SDK → JNI → Rust Core → llama.cpp. The SDK's Android AAR packages
the native library; the app consumes the SDK module. Runtime handles, cancellation and open model descriptors
belong to Rust Core. KOFF 0.3 contains an explicit GGUF payload loaded directly by file offset, without extraction.
See the [SDK API](sdk/README.md), [format specification](../../docs/koff-format.md) and
[current worklog](../../docs/WORKLOG-2026-12-11.md) for what has actually been verified.

It runs the configuration from [`docs/models/sdk-runtime-requirements.md`](../../docs/models/sdk-runtime-requirements.md):
llama.cpp `b12199` built like the phone measurements (`armv8.2-a+dotprod+fp16`, no KleidiAI, no OpenMP), load
without mmap, flash attention off, K cache `q8_0` (or f16) with V cache f16, `n_ctx` 4096, a persistent thread pool
on the big cores outside a single-core prime cluster (cpu4-6 on a Snapdragon 870), greedy sampling, the
model's chat template from the GGUF, tool calls parsed by llama.cpp's chat session, and the KV state of the common
prompt prefix kept between requests (the system prompt and tools are computed once).

## Build

Needs JDK 17+ (Gradle 8.14 does not run on JDK 25), Android SDK platform 36, NDK `29.0.14206865`, CMake 3.31.6 and a
llama.cpp source tree at tag `b12199`, Python 3 and Rust with the `aarch64-linux-android` target.
On Windows, Rust runs in WSL; on Linux it runs directly. Development used JDK 21 and Rust 1.100.1.

```
# local.properties
sdk.dir=C\:\\Android
llama.dir=C\:/koffient-work/llama.cpp

rustup target add aarch64-linux-android  # run inside WSL on Windows
gradlew :sdk:assembleRelease :app:assembleRelease  # release is signed with the debug key for local installs
adb install -r <build>/app/outputs/apk/release/app-release.apk
```

Build output goes to `C:/koffient-work/lab-build` (override with `-Pkoffient.buildRoot=...`), outside the source
folder. If the source path contains non-ASCII characters, build from an ASCII junction to this folder.
Rust is built by `:sdk:buildRustCore`. `-Pkoffient.coreDir=...` overrides the repository native workspace;
`-Pkoffient.python=...` selects Python. The SDK AAR is in `<build>/sdk/outputs/aar/`.
In PowerShell, quote each complete `-P` argument, for example
`'-Pkoffient.buildRoot=C:/koffient-work/new-build'`.

## Models

Models are not bundled. Push KOFF or raw GGUF files into the app folder (shown when no models are present).
KOFF packaging preserves the prepared GGUF's bytes; it is not additional quantization or compression.

```
adb push granite-4.0-1b-q4_0-emb-q4_0-imat-ffn_down-q4_0.gguf /sdcard/Android/data/dev.koffient.lab/files/models/
adb push qwen3-0.6b-tied-q4_k_m-tied.gguf /sdcard/Android/data/dev.koffient.lab/files/models/
adb push granite-4.0-1b-q4_0.koff /sdcard/Android/data/dev.koffient.lab/files/models/
```

## Layout

| Path | What |
|---|---|
| `sdk/src/commonMain/`, `sdk/src/androidMain/` | common API and Android runtime ownership/threading |
| `../../native/crates/koffient-core/` | C ABI handles, streaming model validation, file ownership |
| `app/src/main/cpp/lab_jni.cpp` | JNI bridge: load, chat (template, prefix reuse, generation, parsing, metrics), cancel |
| `app/src/main/java/dev/koffient/lab/ChatSession.kt` | process-owned state, settings, one engine thread, guarded operations |
| `app/src/main/java/dev/koffient/lab/InferenceService.kt` | foreground notification, cancellation, CPU wake lock during an operation |
| `app/src/main/java/dev/koffient/lab/ui/` | Compose screens: chat, settings sheet, prompt and tools editor |
| `app/src/main/assets/tools.json` | the six tools of the phone measurements, OpenAI `tools` format |
| `design/mockup.html` | the approved mockup |
| `PRODUCT.md` | product context for design work |

## Background execution and recovery

Loading, prompt warmup and generation run under a `specialUse` foreground service. Its notification opens the chat
or stops the operation. A partial wake lock lasts only while the operation is running (with a 16-minute safety
timeout). The process owns one session and engine worker, so returning to a recreated Activity reconnects to the
same answer. The service is not restarted automatically after process death.

An idle background session starts releasing its model after 1.5 seconds. Active generation is allowed to finish;
its final history write and native release complete before the foreground service and wake lock stop. Returning
reloads the model. Confirmed critical memory pressure cancels work before unloading; advisory pressure does not
cancel visible work. No always-on screen flag is used.

On this OnePlus 9R, the vendor Hans freezer interrupted screen-off work despite a foreground service and wake
lock until the app's own **Allow background activity** setting was enabled. A link to app settings is provided.
This setting and the Android foreground service do not establish behavior on other manufacturers' phones.

JNI checks cancellation inside CPU graph execution, as well as between prompt chunks and tokens. Stop also applies
before work enters JNI. An operation aborts after 120 seconds without progress or 15 minutes overall. This is
cooperative cancellation: it cannot recover a native deadlock that never reaches an abort callback. No second
native call starts before the previous one has returned.

Decode failures clear uncertain native state; a cancelled graph retains prior KV only after verifying its token
positions. Rejected rollback restores a matching disk prefix when available. Long conversations remove
complete oldest user turns from the model input, preserving the system prompt and the latest turn's tool calls
and results. The full chat stays on disk, and the answer notes when older turns were omitted. An oversized latest
turn produces an explicit error.

Disk checkpoints are disposable: fixed prefix up to 192 MiB, one recent conversation up to 256 MiB, total budget
512 MiB. They use model/config identity, token checks, corruption checks, temporary-file replacement and fsync.
Recent state is saved on eligible unload only when changed, never on every token. Chat history has separate atomic
JSON persistence and small metadata sidecars; streaming updates do not reread every saved chat on the UI thread.

A short conversation does not duplicate a large durable prefix: with a previously verified fixed checkpoint of
at least 32 MiB, an unchanged file receipt, an exact token-prefix match and 1–128 additional tokens, native unload
skips the recent write. This only applies before history trimming. Resume restores the fixed prefix and computes
the small tail from the saved chat. Missing or changed prefix files fall back to saving recent; small prefixes and
long conversations retain recent caching. Old redundant recent files are discarded using a bounded hint only;
every checkpoint actually loaded into the runtime still receives the full integrity check.

For a long conversation, a previously restored and verified recent checkpoint of at least 32 MiB can remain
unchanged while the cumulative tail is 0–128 tokens. Its complete token prefix, model/config identity, all history
window fields and file receipt must still match. The next resume restores that ancestor and computes the tail;
more than 128 accumulated tokens causes a new save. Retention performs no full checkpoint read or write on unload.

Partial answer text is checkpointed about every two seconds using an atomic file replacement. If Android kills
the process, the next launch restores that checkpoint with an interruption note and reloads the model. It does
not pretend generation continued through process death.

## Regression checks

```
gradlew :sdk:testReleaseUnitTest :app:testReleaseUnitTest :sdk:assembleRelease :app:assembleRelease :app:lintRelease

# Host C++ tests, using the same llama.cpp source tree; no model/device required.
cmake -S app/src/test/cpp -B <host-test-build> -DLLAMA_DIR=<llama.cpp>
cmake --build <host-test-build>
ctest --test-dir <host-test-build> --output-on-failure
```

The JVM tests use a fake engine to cover failures, early cancellation, stale callbacks, service startup failure,
atomic chat replacement and shared session ownership. Service tests run at API 32 and 34 and check notification,
wake lock lifetime and cancellation. SDK tests verify thread ownership, close, cancellation and listener failures.
Host policy tests need no model. Extended real-model CPU smoke tests are documented in
[`app/src/test/cpp/README.md`](app/src/test/cpp/README.md), including limits of comparing greedy outputs.

On 2026-12-11, 51 app and 8 SDK JVM tests, both release lint tasks and release AAR/APK assembly passed with
`--no-build-cache`. Candidate 4 was built in a new output directory; candidate 5 changed UI state persistence
and passed the full checks again. Candidate 7 changes native checkpoint retention; its rebuilt release AAR/APK
and both lint tasks passed, while the unchanged JVM tests were up-to-date. It passed seven process-cold loads
and twenty warm answers with the final topology KOFF on the OnePlus 9R. The cache retest covered fixed-prefix
skip, retained recent ancestors, accumulated-tail replacement, and subsequent recovery. Background release,
offline inference, cancellation and process-death recovery have separate scenario records identifying the exact
candidate used. Candidate 7 also completed an exact offline response in airplane mode with Wi-Fi and mobile data off and an
84-token response while the phone remained Dozing. Host tests and phone evidence distinguish earlier candidates
from the final binaries.
See the [phone QA report](../../docs/PHONE-QA-2026-12-11.md) for exact APK/model hashes and individual outcomes.

On the OnePlus 9R, install the release APK with `adb install -r` (preserves models and chats), then verify:

1. Start a long answer, press Home, turn the screen off and return after several minutes. The completed answer
   should be saved; the service notification and wake lock should disappear on completion.
2. Stop a running answer from the notification, reopen the app and send a new question in a new chat.
3. Return to the chat after Activity recreation. It must share the current operation, without loading a second
   model. Repeat with Granite and Qwen.
4. Continue a conversation beyond `n_ctx`. Earlier full turns should be omitted from inference with an explicit
   note; the full visible history must remain. Test tool results near the context boundary.
5. Kill the app process while an answer is in progress, then reopen it. Expect an interruption note with saved
   partial text, model reload and a working new request.

Capture device evidence with `adb logcat -s koffient-lab llama AndroidRuntime` and inspect the service with
`adb shell dumpsys activity services dev.koffient.lab`. During an uninterrupted screen-off test, avoid `dumpsys
meminfo`: on this phone its binder request wakes the vendor-frozen process and changes the result. Read passive
logcat/proc counters, then collect memory after completion. Host tests cannot prove device background behavior.
