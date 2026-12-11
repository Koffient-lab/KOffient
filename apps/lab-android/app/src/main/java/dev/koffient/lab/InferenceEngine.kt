package dev.koffient.lab

/** One engine worker per process; only prepare/cancel may be called on the main thread. */
interface InferenceEngine {
    fun prepare()
    fun cancel()
    fun unload()
    fun load(path: ByteArray, nCtx: Int, nThreads: Int, kvQ8: Boolean, cpuMask: Long): ByteArray
    fun warmup(system: ByteArray, tools: ByteArray, enableThinking: Boolean, cacheDir: ByteArray, listener: LlamaNative.Listener): ByteArray
    fun chat(messages: ByteArray, tools: ByteArray, enableThinking: Boolean, maxTokens: Int, listener: LlamaNative.Listener): ByteArray
}
