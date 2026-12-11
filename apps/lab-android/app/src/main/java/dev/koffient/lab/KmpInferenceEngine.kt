package dev.koffient.lab

import dev.koffient.sdk.EngineListener
import dev.koffient.sdk.KoffientRuntime
import dev.koffient.sdk.RuntimeConfig
import kotlinx.coroutines.runBlocking

/** Compatibility adapter for the process ChatSession; execution goes through KMP and Rust Core. */
object KmpInferenceEngine : InferenceEngine {
    private val runtime by lazy { KoffientRuntime() }

    override fun prepare() = runtime.prepare()
    override fun cancel() = runtime.cancel()
    override fun unload() = runBlocking { runtime.unload() }

    // ChatSession invokes these only from its worker. KMP owns the stable inference thread;
    // runBlocking adapts the existing synchronous test seam and never blocks Android's UI.
    override fun load(path: ByteArray, nCtx: Int, nThreads: Int, kvQ8: Boolean, cpuMask: Long): ByteArray =
        runBlocking { runtime.load(RuntimeConfig(String(path, Charsets.UTF_8), nCtx, nThreads, kvQ8, cpuMask)) }

    override fun warmup(system: ByteArray, tools: ByteArray, enableThinking: Boolean,
        cacheDir: ByteArray, listener: LlamaNative.Listener): ByteArray =
        runBlocking { runtime.warmup(system, tools, enableThinking, cacheDir, listener.bridge()) }

    override fun chat(messages: ByteArray, tools: ByteArray, enableThinking: Boolean,
        maxTokens: Int, listener: LlamaNative.Listener): ByteArray =
        runBlocking { runtime.chat(messages, tools, enableThinking, maxTokens, listener.bridge()) }

    private fun LlamaNative.Listener.bridge() = object : EngineListener {
        override fun onProgress(done: Int, total: Int) = this@bridge.onProgress(done, total)
        override fun onDelta(bytes: ByteArray) = this@bridge.onDelta(bytes)
    }
}
