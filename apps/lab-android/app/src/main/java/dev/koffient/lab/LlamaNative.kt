package dev.koffient.lab

/** JNI bridge to llama.cpp. All engine calls except [prepare]/[cancel] run on one worker. */
object LlamaNative : InferenceEngine {
    init {
        System.loadLibrary("koffient_lab")
    }

    interface Listener {
        /** Prompt reading progress: [done] of [total] new tokens. */
        fun onProgress(done: Int, total: Int)

        /** Raw UTF-8 bytes of one generated token; may end inside a character, so accumulate bytes, not strings. */
        fun onDelta(bytes: ByteArray)
    }

    /** Returns UTF-8 JSON {"ok":true,"load_ms","n_ctx","desc"} or {"ok":false,"error"}. */
    /** [cpuMask]: bit per CPU the engine threads may run on (the big cores); 0 leaves placement to the scheduler. */
    external override fun load(path: ByteArray, nCtx: Int, nThreads: Int, kvQ8: Boolean, cpuMask: Long): ByteArray

    external override fun unload()

    /**
     * Computes the fixed prompt prefix (system prompt + tools) and keeps it in the KV cache; saves the state to
     * [cacheDir] and restores it from there next time. Returns {"ok","restored":"none|disk|memory","prefix_tokens","ms"}.
     */
    external override fun warmup(system: ByteArray, tools: ByteArray, enableThinking: Boolean, cacheDir: ByteArray, listener: Listener): ByteArray

    /** Returns UTF-8 JSON with the parsed answer, "stop" and "metrics", or {"ok":false,"error"}. */
    external override fun chat(messages: ByteArray, tools: ByteArray, enableThinking: Boolean, maxTokens: Int, listener: Listener): ByteArray

    /** Arm cancellation and deadlines before submitting an operation, while the worker is idle. */
    external override fun prepare()

    /** Safe from any thread, including during a prompt decode or model load. */
    external override fun cancel()

    /** Resident memory of the app process, KiB. */
    external fun rssKb(): Long
}
