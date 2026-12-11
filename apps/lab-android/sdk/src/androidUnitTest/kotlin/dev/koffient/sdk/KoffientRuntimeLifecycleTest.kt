package dev.koffient.sdk

import java.util.concurrent.CopyOnWriteArrayList
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.async
import kotlinx.coroutines.cancelAndJoin
import kotlinx.coroutines.launch
import kotlinx.coroutines.runBlocking
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Assert.fail
import org.junit.Test

private const val HANDLE = 41L
private const val TIMEOUT_MS = 20_000L
private val EMPTY = ByteArray(0)
private val CONFIG = RuntimeConfig(path = "/models/model.gguf")

/**
 * Lifecycle rules of the Kotlin wrapper, checked against a scripted in-memory [EngineBackend].
 *
 * These tests run on the host JVM. They do not load `libkoffient_lab.so`, run a model or exercise JNI, and they say
 * nothing about the native side (its handle registry, its cancellation points, CPU affinity).
 */
class KoffientRuntimeLifecycleTest {

    /** Stands in for the native library: a cancel flag that only prepare() clears, and a record of every call. */
    private class FakeBackend : EngineBackend {
        val events = CopyOnWriteArrayList<String>()
        val engineThreads = CopyOnWriteArrayList<String>()
        val prepares = AtomicInteger()
        val cancels = AtomicInteger()
        val closes = AtomicInteger()
        val callsWithBadHandle = AtomicInteger()
        val cancelled = AtomicBoolean()
        val chatEntered = CountDownLatch(1)

        @Volatile var released = false
        @Volatile var chatRunsUntilCancelled = false
        @Volatile var lastListener: EngineListener? = null

        private fun record(handle: Long, name: String, onEngine: Boolean) {
            if (released || handle != HANDLE) callsWithBadHandle.incrementAndGet()
            events += name
            if (onEngine) engineThreads += Thread.currentThread().name
        }

        private fun result(): ByteArray = (if (cancelled.get()) "cancelled" else "ok").encodeToByteArray()

        override fun create(): Long = HANDLE

        override fun prepare(handle: Long) {
            record(handle, "prepare", onEngine = false)
            prepares.incrementAndGet()
            cancelled.set(false)
        }

        override fun cancel(handle: Long) {
            record(handle, "cancel", onEngine = false)
            cancels.incrementAndGet()
            cancelled.set(true)
        }

        override fun load(
            handle: Long,
            path: ByteArray,
            nCtx: Int,
            nThreads: Int,
            kvQ8: Boolean,
            cpuMask: Long,
        ): ByteArray {
            record(handle, "load", onEngine = true)
            return result()
        }

        override fun warmup(
            handle: Long,
            system: ByteArray,
            tools: ByteArray,
            enableThinking: Boolean,
            cacheDir: ByteArray,
            listener: EngineListener,
        ): ByteArray {
            record(handle, "warmup", onEngine = true)
            lastListener = listener
            listener.onProgress(1, 2)
            return result()
        }

        override fun chat(
            handle: Long,
            messages: ByteArray,
            tools: ByteArray,
            enableThinking: Boolean,
            maxTokens: Int,
            listener: EngineListener,
        ): ByteArray {
            record(handle, "chat", onEngine = true)
            lastListener = listener
            listener.onDelta(byteArrayOf(1))
            chatEntered.countDown()
            if (chatRunsUntilCancelled) {
                val deadline = System.nanoTime() + TimeUnit.SECONDS.toNanos(10)
                while (!cancelled.get() && System.nanoTime() < deadline) Thread.sleep(2)
                if (!cancelled.get()) events += "chat-never-cancelled"
            }
            events += "chat-returned"
            return result()
        }

        override fun unload(handle: Long) {
            record(handle, "unload", onEngine = true)
        }

        override fun close(handle: Long) {
            record(handle, "close", onEngine = true)
            closes.incrementAndGet()
            released = true
        }
    }

    private class CountingListener : EngineListener {
        val progress = AtomicInteger()
        val deltas = AtomicInteger()

        override fun onProgress(done: Int, total: Int) {
            progress.incrementAndGet()
        }

        override fun onDelta(bytes: ByteArray) {
            deltas.incrementAndGet()
        }
    }

    private suspend fun assertClosed(call: suspend () -> Unit) {
        try {
            call()
        } catch (expected: IllegalStateException) {
            // CancellationException is an IllegalStateException on the JVM; it must not pass for "closed".
            assertFalse("got a cancellation instead of a closed error", expected is CancellationException)
            return
        }
        fail("expected IllegalStateException")
    }

    private fun assertInvalid(block: () -> Unit) {
        try {
            block()
        } catch (expected: IllegalArgumentException) {
            return
        }
        fail("expected IllegalArgumentException")
    }

    @Test(timeout = TIMEOUT_MS)
    fun heavyCallsShareOneNamedEngineThread(): Unit = runBlocking {
        val backend = FakeBackend()
        val runtime = KoffientRuntime(backend)
        val listener = CountingListener()

        runtime.prepare()
        assertEquals("ok", runtime.load(CONFIG).decodeToString())
        runtime.warmup(EMPTY, EMPTY, false, EMPTY, listener)
        runtime.chat(EMPTY, EMPTY, false, 16, listener)
        runtime.unload()
        runtime.close()

        assertEquals(5, backend.engineThreads.size)
        assertEquals(1, backend.engineThreads.toSet().size)
        assertTrue(backend.engineThreads.first().startsWith("koffient-engine-"))
        assertFalse(backend.engineThreads.first() == Thread.currentThread().name)
        assertEquals(1, listener.progress.get())
        assertEquals(1, listener.deltas.get())
        assertEquals(0, backend.callsWithBadHandle.get())
    }

    @Test(timeout = TIMEOUT_MS)
    fun closeTwiceReleasesTheHandleOnce(): Unit = runBlocking {
        val backend = FakeBackend()
        val runtime = KoffientRuntime(backend)

        runtime.close()
        runtime.close()

        assertEquals(1, backend.closes.get())
        assertEquals(0, backend.callsWithBadHandle.get())
    }

    @Test(timeout = TIMEOUT_MS)
    fun useAfterCloseFailsAndCancelDoesNotReachTheBackend(): Unit = runBlocking {
        val backend = FakeBackend()
        val runtime = KoffientRuntime(backend)
        runtime.close()
        val eventsAtClose = backend.events.toList()

        assertClosed { runtime.load(CONFIG) }
        assertClosed { runtime.warmup(EMPTY, EMPTY, false, EMPTY, CountingListener()) }
        assertClosed { runtime.chat(EMPTY, EMPTY, false, 16, CountingListener()) }
        assertClosed { runtime.unload() }
        assertClosed { runtime.prepare() }
        runtime.cancel()
        runtime.cancel()

        assertEquals(eventsAtClose, backend.events.toList())
        assertEquals(0, backend.callsWithBadHandle.get())
    }

    @Test(timeout = TIMEOUT_MS)
    fun closeStopsTheCallInFlightWaitsForItAndSilencesItsListener(): Unit = runBlocking {
        val backend = FakeBackend().apply { chatRunsUntilCancelled = true }
        val runtime = KoffientRuntime(backend)
        val listener = CountingListener()

        runtime.prepare()
        val chat = async(Dispatchers.Default) { runtime.chat(EMPTY, EMPTY, false, 16, listener) }
        assertTrue(backend.chatEntered.await(10, TimeUnit.SECONDS))
        runtime.close()

        val events = backend.events.toList()
        val returned = events.indexOf("chat-returned")
        val released = events.indexOf("close")
        assertTrue("close() returned before the call in flight did: $events", returned in 0 until released)
        assertFalse(events.contains("chat-never-cancelled"))
        assertEquals("cancelled", chat.await().decodeToString())

        // A backend that wrongly kept the listener still cannot reach the application through it.
        val deltasAtClose = listener.deltas.get()
        val kept = backend.lastListener!!
        kept.onDelta(byteArrayOf(2))
        kept.onProgress(1, 1)
        assertEquals(1, deltasAtClose)
        assertEquals(deltasAtClose, listener.deltas.get())
        assertEquals(0, listener.progress.get())

        assertEquals(1, backend.closes.get())
        assertEquals(0, backend.callsWithBadHandle.get())
    }

    @Test(timeout = TIMEOUT_MS)
    fun enteringACallDoesNotClearAnEarlierCancel(): Unit = runBlocking {
        val backend = FakeBackend()
        val runtime = KoffientRuntime(backend)

        runtime.prepare()
        runtime.cancel() // Stop pressed before the operation reached the engine thread.

        assertEquals("cancelled", runtime.load(CONFIG).decodeToString())
        assertEquals("cancelled", runtime.chat(EMPTY, EMPTY, false, 16, CountingListener()).decodeToString())
        assertEquals(1, backend.prepares.get())
        runtime.close()
    }

    @Test(timeout = TIMEOUT_MS)
    fun cancellingTheCallerStopsTheBackendAndLeavesTheRuntimeUsable(): Unit = runBlocking {
        val backend = FakeBackend().apply { chatRunsUntilCancelled = true }
        val runtime = KoffientRuntime(backend)

        runtime.prepare()
        val caller = launch(Dispatchers.Default) { runtime.chat(EMPTY, EMPTY, false, 16, CountingListener()) }
        assertTrue(backend.chatEntered.await(10, TimeUnit.SECONDS))
        caller.cancelAndJoin()

        assertTrue(backend.events.contains("chat-returned"))
        assertFalse(backend.events.contains("chat-never-cancelled"))

        runtime.prepare()
        assertEquals("ok", runtime.load(CONFIG).decodeToString())
        runtime.close()
        assertEquals(1, backend.closes.get())
        assertEquals(0, backend.callsWithBadHandle.get())
    }

    @Test(timeout = TIMEOUT_MS)
    fun aThrowingListenerCancelsTheCallAndItsExceptionReachesTheCaller(): Unit = runBlocking {
        val backend = FakeBackend()
        val runtime = KoffientRuntime(backend)
        val broken = object : EngineListener {
            override fun onProgress(done: Int, total: Int) = Unit

            override fun onDelta(bytes: ByteArray) {
                throw UnsupportedOperationException("listener bug")
            }
        }

        runtime.prepare()
        try {
            runtime.chat(EMPTY, EMPTY, false, 16, broken)
            fail("expected the listener's exception")
        } catch (expected: UnsupportedOperationException) {
            assertEquals("listener bug", expected.message)
        }

        assertTrue(backend.cancelled.get())
        assertTrue(backend.events.contains("chat-returned"))
        runtime.close()
        assertEquals(1, backend.closes.get())
    }

    @Test(timeout = TIMEOUT_MS)
    fun invalidArgumentsNeverReachTheBackend(): Unit = runBlocking {
        assertInvalid { RuntimeConfig(path = " ") }
        assertInvalid { RuntimeConfig(path = "model.gguf", contextSize = 511) }
        assertInvalid { RuntimeConfig(path = "model.gguf", threads = 0) }
        RuntimeConfig(path = "model.gguf", contextSize = 512, threads = 1)

        val backend = FakeBackend()
        val runtime = KoffientRuntime(backend)
        try {
            runtime.chat(EMPTY, EMPTY, false, 0, CountingListener())
            fail("expected IllegalArgumentException")
        } catch (expected: IllegalArgumentException) {
            // maxTokens must be positive.
        }
        assertFalse(backend.events.contains("chat"))
        runtime.close()
    }
}
