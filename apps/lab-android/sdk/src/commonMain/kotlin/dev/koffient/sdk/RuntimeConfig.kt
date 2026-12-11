package dev.koffient.sdk

/**
 * How a model is loaded by [KoffientRuntime.load].
 *
 * An instance is always valid: the constructor (and therefore `copy`) throws [IllegalArgumentException] for a blank
 * [path], a [contextSize] below [MIN_CONTEXT_SIZE] or a non-positive [threads].
 *
 * There is no GPU setting. Inference is CPU-only and this API offers no way to request offload.
 *
 * @property path Absolute path of a KOFF container or baseline GGUF model, passed to Core as UTF-8.
 * @property contextSize Context window in tokens (`n_ctx`).
 * @property threads Number of engine threads.
 * @property quantizedKeyCache Keep the K half of the KV cache as `q8_0` instead of f16 (the backend's `kvQ8` flag).
 * @property cpuMask One bit per CPU the engine threads may run on; `0` leaves placement to the scheduler.
 */
public data class RuntimeConfig(
    public val path: String,
    public val contextSize: Int = 4096,
    public val threads: Int = 3,
    public val quantizedKeyCache: Boolean = true,
    public val cpuMask: Long = 0,
) {
    init {
        require(path.isNotBlank()) { "path must not be blank" }
        require(contextSize >= MIN_CONTEXT_SIZE) { "contextSize must be at least $MIN_CONTEXT_SIZE, was $contextSize" }
        require(threads > 0) { "threads must be positive, was $threads" }
    }

    public companion object {
        /** Smallest context window [RuntimeConfig] accepts. */
        public const val MIN_CONTEXT_SIZE: Int = 512
    }
}
