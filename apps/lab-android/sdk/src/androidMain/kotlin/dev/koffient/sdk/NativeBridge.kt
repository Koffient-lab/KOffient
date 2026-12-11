package dev.koffient.sdk

/**
 * What [KoffientRuntime] needs from an engine. [NativeBridge] is the only production implementation; the interface
 * exists so the lifecycle can be tested on a host JVM, where `libkoffient_lab.so` cannot be loaded.
 *
 * Requirements on an implementation:
 * - [cancel] is thread-safe, does not block, and may run while another call executes on the engine thread.
 *   [prepare] only arms an idle runtime before work is enqueued; a concurrent native operation rejects it.
 *   Neither is called with a handle that was passed to [close].
 * - Every other function is called on the runtime's engine thread only, one call at a time.
 * - A listener is used only on the calling thread and only until the function it was passed to returns.
 */
internal interface EngineBackend {
    fun create(): Long
    fun prepare(handle: Long)
    fun cancel(handle: Long)
    fun load(handle: Long, path: ByteArray, nCtx: Int, nThreads: Int, kvQ8: Boolean, cpuMask: Long): ByteArray
    fun warmup(
        handle: Long,
        system: ByteArray,
        tools: ByteArray,
        enableThinking: Boolean,
        cacheDir: ByteArray,
        listener: EngineListener,
    ): ByteArray

    fun chat(
        handle: Long,
        messages: ByteArray,
        tools: ByteArray,
        enableThinking: Boolean,
        maxTokens: Int,
        listener: EngineListener,
    ): ByteArray

    fun unload(handle: Long)
    fun close(handle: Long)
}

/**
 * JNI entry points in `libkoffient_lab.so`, built and packaged by this SDK module into the Android AAR.
 *
 * Symbols are `Java_dev_koffient_sdk_NativeBridge_<name>` and take `(JNIEnv*, jobject, ...)`: these are instance
 * methods of the object, not static ones. Keep the functions non-`internal` (Kotlin would mangle their JVM names)
 * and keep their names and parameter types in step with the native side.
 */
internal object NativeBridge : EngineBackend {
    init {
        System.loadLibrary("koffient_lab")
    }

    external override fun create(): Long

    external override fun prepare(handle: Long)

    external override fun cancel(handle: Long)

    external override fun load(
        handle: Long,
        path: ByteArray,
        nCtx: Int,
        nThreads: Int,
        kvQ8: Boolean,
        cpuMask: Long,
    ): ByteArray

    external override fun warmup(
        handle: Long,
        system: ByteArray,
        tools: ByteArray,
        enableThinking: Boolean,
        cacheDir: ByteArray,
        listener: EngineListener,
    ): ByteArray

    external override fun chat(
        handle: Long,
        messages: ByteArray,
        tools: ByteArray,
        enableThinking: Boolean,
        maxTokens: Int,
        listener: EngineListener,
    ): ByteArray

    external override fun unload(handle: Long)

    external override fun close(handle: Long)
}
