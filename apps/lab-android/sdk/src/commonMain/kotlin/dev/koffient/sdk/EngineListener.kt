package dev.koffient.sdk

/**
 * Receives progress of one [KoffientRuntime.warmup] or [KoffientRuntime.chat] call.
 *
 * Callbacks arrive synchronously on the runtime's engine thread, between tokens, so they must return quickly and
 * must not block on, or call back into, the suspending functions of the same runtime. Hand the data to your own
 * thread or coroutine instead.
 *
 * No callback is delivered after the call that received this listener has returned, nor after
 * [KoffientRuntime.close] has been requested. If a callback throws, delivery stops, the native call is cancelled
 * and the exception is rethrown from the `warmup`/`chat` call.
 */
public interface EngineListener {
    /** The prompt is being read: [done] of [total] new tokens have been computed. */
    public fun onProgress(done: Int, total: Int)

    /**
     * Raw UTF-8 bytes of one generated token.
     *
     * A token may end in the middle of a Unicode code point. Accumulate the bytes and decode the accumulated
     * buffer; decoding each delta separately corrupts characters that span two tokens.
     */
    public fun onDelta(bytes: ByteArray)
}
