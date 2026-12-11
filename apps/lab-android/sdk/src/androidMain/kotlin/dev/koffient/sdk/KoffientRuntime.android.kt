package dev.koffient.sdk

import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.ExecutorCoroutineDispatcher
import kotlinx.coroutines.Job
import kotlinx.coroutines.NonCancellable
import kotlinx.coroutines.asCoroutineDispatcher
import kotlinx.coroutines.awaitCancellation
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.withContext

/** Numbers engine threads so they can be told apart in logs and traces. Naming only; no runtime is kept here. */
private val engineThreadIds = AtomicInteger()

private const val CLOSED = "KoffientRuntime is closed"

/**
 * Android implementation: a handle in `libkoffient_lab.so` driven through [NativeBridge] from one engine thread.
 *
 * Invariants the code below relies on:
 * - [handle] is passed to the backend only while [state] is not [State.RELEASED]. [prepare] and [cancel] check that
 *   and call the backend under [handleLock]; [close] moves to `RELEASED` under the same lock before it frees the
 *   handle, so neither can reach the backend with a freed handle.
 * - Every other backend call happens on [engine] with [mutex] held, and the mutex is released on the engine thread
 *   as soon as the backend returns. Nothing a caller's dispatcher does (or fails to do) can keep it locked.
 * - Only [prepare] clears the backend's cancellation flag. Entering a call never does.
 */
public actual class KoffientRuntime internal constructor(private val backend: EngineBackend) {

    /** Creates a runtime backed by `libkoffient_lab.so`. Throws what the library load or handle creation throws. */
    public actual constructor() : this(NativeBridge)

    private enum class State { OPEN, CLOSING, RELEASED }

    // The executor starts its thread on first use, so a failed construction below leaves no thread behind.
    private val engine: ExecutorCoroutineDispatcher = Executors.newSingleThreadExecutor { task ->
        Thread(task, "koffient-engine-${engineThreadIds.incrementAndGet()}").apply {
            isDaemon = true
            priority = Thread.MAX_PRIORITY
        }
    }.asCoroutineDispatcher()

    private val handle: Long = try {
        backend.create()
    } catch (failure: Throwable) {
        engine.close()
        throw failure
    }

    private val handleLock = Any()

    /** Written under [handleLock]; read without it where a stale value is harmless. */
    @Volatile
    private var state = State.OPEN

    /**
     * Held for the whole of each backend call. The single engine thread already runs the calls one after another;
     * the mutex keeps that true if a suspension point is ever added inside a call, and it is what [close] waits on.
     */
    private val mutex = Mutex()

    /** Completes when the first [close] has finished, so that concurrent ones can wait for it. */
    private val closed = Job()

    public actual fun prepare() {
        synchronized(handleLock) {
            check(state == State.OPEN) { CLOSED }
            backend.prepare(handle)
        }
    }

    public actual fun cancel() {
        synchronized(handleLock) {
            if (state != State.RELEASED) backend.cancel(handle)
        }
    }

    public actual suspend fun load(config: RuntimeConfig): ByteArray {
        val path = config.path.encodeToByteArray()
        return onEngine {
            backend.load(handle, path, config.contextSize, config.threads, config.quantizedKeyCache, config.cpuMask)
        }
    }

    public actual suspend fun warmup(
        system: ByteArray,
        tools: ByteArray,
        enableThinking: Boolean,
        cacheDir: ByteArray,
        listener: EngineListener,
    ): ByteArray = streaming(listener) { guarded ->
        backend.warmup(handle, system, tools, enableThinking, cacheDir, guarded)
    }

    public actual suspend fun chat(
        messages: ByteArray,
        tools: ByteArray,
        enableThinking: Boolean,
        maxTokens: Int,
        listener: EngineListener,
    ): ByteArray {
        require(maxTokens > 0) { "maxTokens must be positive, was $maxTokens" }
        return streaming(listener) { guarded ->
            backend.chat(handle, messages, tools, enableThinking, maxTokens, guarded)
        }
    }

    public actual suspend fun unload() {
        onEngine { backend.unload(handle) }
    }

    public actual suspend fun close() {
        if (!beginClose()) {
            closed.join()
            return
        }
        try {
            // NonCancellable: a caller whose scope is already cancelled must still release the handle.
            // The block queues behind the call in flight, which beginClose() has just asked to stop.
            withContext(NonCancellable + engine) {
                mutex.withLock {
                    markReleased()
                    backend.close(handle)
                }
            }
        } finally {
            engine.close()
            closed.complete()
        }
    }

    /** Returns false if a close has already been requested. Otherwise stops new work and the call in flight. */
    private fun beginClose(): Boolean = synchronized(handleLock) {
        if (state != State.OPEN) {
            false
        } else {
            // From here prepare() refuses to run, so nothing can clear the flag set below.
            state = State.CLOSING
            try {
                backend.cancel(handle)
            } catch (ignored: Throwable) {
                // Best effort. Closing proceeds and waits for the call in flight to end by itself.
            }
            true
        }
    }

    /** After this returns no cancel() is inside the backend and none will enter it. */
    private fun markReleased() {
        synchronized(handleLock) { state = State.RELEASED }
    }

    private fun checkOpen() {
        check(state == State.OPEN) { CLOSED }
    }

    /** Runs [call] on the engine thread, serialized with every other backend call of this runtime. */
    private suspend fun <T> onEngine(call: () -> T): T {
        checkOpen()
        try {
            return withContext(engine) {
                mutex.withLock {
                    // close() may have been requested while this call waited for the engine thread.
                    checkOpen()
                    // The backend call below blocks this thread and cannot observe coroutine cancellation, so a
                    // watcher turns cancellation of the caller into a backend cancel. It runs on whichever thread
                    // cancels the caller.
                    val inFlight = AtomicBoolean(true)
                    val watcher = launch(Dispatchers.Unconfined) {
                        try {
                            awaitCancellation()
                        } finally {
                            if (inFlight.get()) this@KoffientRuntime.cancel()
                        }
                    }
                    try {
                        ensureActive()
                        call()
                    } finally {
                        inFlight.set(false)
                        watcher.cancel()
                    }
                }
            }
        } catch (cancellation: CancellationException) {
            // If close() shut the engine down between checkOpen() and the dispatch, the rejected dispatch surfaces
            // as a cancellation although nobody cancelled the caller. Report what actually happened.
            if (state != State.OPEN && currentCoroutineContext().isActive) throw IllegalStateException(CLOSED, cancellation)
            throw cancellation
        }
    }

    private suspend fun streaming(listener: EngineListener, call: (EngineListener) -> ByteArray): ByteArray {
        val guarded = GuardedListener(listener)
        return onEngine {
            val result = try {
                call(guarded)
            } finally {
                guarded.detach()
            }
            guarded.failure?.let { throw it }
            result
        }
    }

    /**
     * The object the backend actually calls. It stops delivering once the call has returned or a close has been
     * requested, and it keeps exceptions of the application's listener from crossing into native code, where a
     * pending exception would break the next JNI call.
     */
    private inner class GuardedListener(private val delegate: EngineListener) : EngineListener {
        @Volatile
        private var attached = true

        @Volatile
        var failure: Throwable? = null
            private set

        fun detach() {
            attached = false
        }

        override fun onProgress(done: Int, total: Int) {
            if (muted()) return
            try {
                delegate.onProgress(done, total)
            } catch (thrown: Throwable) {
                fail(thrown)
            }
        }

        override fun onDelta(bytes: ByteArray) {
            if (muted()) return
            try {
                delegate.onDelta(bytes)
            } catch (thrown: Throwable) {
                fail(thrown)
            }
        }

        private fun muted(): Boolean = !attached || failure != null || state != State.OPEN

        private fun fail(thrown: Throwable) {
            failure = thrown
            this@KoffientRuntime.cancel()
        }
    }
}
