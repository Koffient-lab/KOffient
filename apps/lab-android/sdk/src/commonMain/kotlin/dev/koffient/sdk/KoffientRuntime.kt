package dev.koffient.sdk

/**
 * One on-device inference engine: one native handle and one engine thread.
 *
 * ## Ownership
 * The SDK creates no runtime implicitly. The component that outlives screens (a process-level session, not an
 * Activity) constructs the runtime, shares it and eventually calls [close]. The current Android backend permits
 * one live runtime per process and rejects a second creation until the first has closed.
 *
 * ## Threading
 * [load], [warmup], [chat], [unload] and the native part of [close] run one at a time on the runtime's dedicated
 * engine thread, so CPU affinity set by [load] holds for every later call. They suspend the caller; they never block
 * the calling thread. [prepare] and [cancel] do not suspend and may be called from any thread, including the main
 * thread. [cancel] is safe during an executing call; [prepare] must precede submission while the runtime is idle.
 *
 * ## Cancellation
 * Cancellation is a flag inside the backend. [cancel] sets it, [prepare] clears it, and nothing else clears it. In
 * particular a call does **not** clear it when it starts, so a Stop pressed before the call reached the engine thread
 * still stops it. Call [prepare] once, while no call is in flight, before submitting an operation (which may be
 * several calls, such as `load` followed by `warmup`). Cancelling the coroutine that is suspended in a call that is
 * executing has the same effect as [cancel]; the call then ends with `CancellationException` once the backend has
 * returned.
 *
 * ## Results
 * Results are the backend's UTF-8 JSON, returned as bytes and not interpreted by the SDK. A backend-level failure
 * (`"ok":false`) and a cancelled call are JSON results, not exceptions. See the module README for the shapes produced
 * by the current backend. Byte arrays are handed to the backend as they are; do not modify them until the call
 * returns.
 *
 * ## After close
 * [load], [warmup], [chat], [unload] and [prepare] throw [IllegalStateException]. [cancel] and [close] do nothing.
 *
 * ## Platforms
 * Android is the only implemented target.
 */
public expect class KoffientRuntime() {
    /**
     * Clears the cancellation flag and restarts the backend's deadlines for the operation about to be submitted.
     * Call it only while no call is in flight or queued. Rust Core rejects it during a native operation.
     *
     * @throws IllegalStateException after [close] has been requested.
     */
    public fun prepare()

    /**
     * Asks the call that is executing, and any call submitted before the next [prepare], to stop as soon as it can.
     * Safe from any thread, idempotent, and a no-op once the runtime is closed.
     */
    public fun cancel()

    /**
     * Loads the model described by [config], replacing a previously loaded one.
     *
     * @return UTF-8 JSON: `{"ok":true,...}` or `{"ok":false,"error":"..."}`.
     * @throws IllegalStateException after [close] has been requested.
     */
    public suspend fun load(config: RuntimeConfig): ByteArray

    /**
     * Computes the fixed prompt prefix ([system] prompt and [tools], both UTF-8) and keeps it in the KV cache, saving
     * it under [cacheDir] (UTF-8 path) and restoring it from there on later calls. Only
     * [EngineListener.onProgress] is used.
     *
     * @return UTF-8 JSON: `{"ok":true,...}` or `{"ok":false,"error":"..."}`.
     * @throws IllegalStateException after [close] has been requested.
     */
    public suspend fun warmup(
        system: ByteArray,
        tools: ByteArray,
        enableThinking: Boolean,
        cacheDir: ByteArray,
        listener: EngineListener,
    ): ByteArray

    /**
     * Answers a conversation. [messages] and [tools] are UTF-8 JSON arrays in the OpenAI chat format ([tools] may
     * be empty). At most [maxTokens] tokens are generated.
     *
     * @return UTF-8 JSON with the parsed answer, the stop reason and metrics, or `{"ok":false,"error":"..."}`.
     * @throws IllegalArgumentException if [maxTokens] is not positive.
     * @throws IllegalStateException after [close] has been requested.
     */
    public suspend fun chat(
        messages: ByteArray,
        tools: ByteArray,
        enableThinking: Boolean,
        maxTokens: Int,
        listener: EngineListener,
    ): ByteArray

    /**
     * Frees the model and its caches but keeps the runtime usable; [load] may be called again.
     *
     * @throws IllegalStateException after [close] has been requested.
     */
    public suspend fun unload()

    /**
     * Cancels the call in flight, waits for it to return, releases the native handle and stops the engine thread.
     * When it returns, no native code of this runtime is running and no [EngineListener] callback will follow.
     *
     * It completes even if the calling coroutine has been cancelled. Later calls, and concurrent ones, release
     * nothing a second time; a concurrent call waits for the first to finish. Do not call it from an
     * [EngineListener] callback.
     */
    public suspend fun close()
}
