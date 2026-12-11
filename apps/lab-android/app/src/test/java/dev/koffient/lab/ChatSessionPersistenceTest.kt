package dev.koffient.lab

import android.app.Application
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.ExperimentalCoroutinesApi
import kotlinx.coroutines.test.StandardTestDispatcher
import kotlinx.coroutines.test.TestCoroutineScheduler
import kotlinx.coroutines.test.resetMain
import kotlinx.coroutines.test.setMain
import org.junit.After
import org.junit.Assert.*
import org.junit.Before
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.RuntimeEnvironment
import org.robolectric.annotation.Config
import java.io.File

/** Storage is deliberately held back while the UI and engine finish their work. No wall-clock sleeps. */
@OptIn(ExperimentalCoroutinesApi::class)
@RunWith(RobolectricTestRunner::class)
@Config(sdk = [32], application = Application::class)
class ChatSessionPersistenceTest {
    private val mainScheduler = TestCoroutineScheduler()
    private val storageScheduler = TestCoroutineScheduler()
    private val mainDispatcher = StandardTestDispatcher(mainScheduler)
    private val storageDispatcher = StandardTestDispatcher(storageScheduler)
    private val native = FakeEngine()
    private val starts = mutableListOf<Long>()
    private lateinit var app: Application
    private lateinit var session: ChatSession
    private lateinit var disk: ChatStore

    @Before fun setup() {
        Dispatchers.setMain(mainDispatcher)
        app = RuntimeEnvironment.getApplication()
        File(app.getExternalFilesDir(null), "models/granite-test.gguf").apply {
            parentFile!!.mkdirs()
            writeText("fake; never passed to JNI")
        }
        disk = ChatStore(app.filesDir)
        session = ChatSession(app, native, mainDispatcher, storageDispatcher) { starts += it }
        drainCurrentWork()
        session.runPending(starts.last()) { }
        drainCurrentWork()
        assertNotNull(session.loaded)
        assertFalse(session.busy)
    }

    @After fun teardown() { Dispatchers.resetMain() }

    @Test fun `finished callback waits for the final checkpoint not just the first pending write`() {
        session.send("question")
        val id = session.currentId!!
        var finishes = 0
        var contentAtFinish: String? = null
        session.runPending(starts.last()) {
            finishes++
            contentAtFinish = (disk.load(id).last() as ChatItem.Assistant).content
        }

        mainScheduler.runCurrent()
        assertEquals("final answer", (session.items.last() as ChatItem.Assistant).content)
        assertTrue("Foreground work must remain active until storage finishes", session.computing)
        assertEquals(0, finishes)
        assertTrue(disk.load(id).isEmpty())

        // The first IO operation was captured before the engine produced its final result.
        storageScheduler.runCurrent()
        mainScheduler.runCurrent()
        assertEquals("", (disk.load(id).last() as ChatItem.Assistant).content)
        assertEquals(0, finishes)
        assertTrue(session.computing)

        storageScheduler.runCurrent()
        mainScheduler.runCurrent()
        assertEquals(1, finishes)
        assertEquals("final answer", contentAtFinish)
        assertFalse(session.busy)
        assertNull((disk.load(id).last() as ChatItem.Assistant).note)
    }

    @Test fun `opening a chat waits for both in flight and newer pending checkpoint`() {
        val id = enqueueInitialCheckpoint()
        // Service startup failure completes the UI operation while its final checkpoint is still pending.
        session.serviceFailed(starts.last(), "startup interrupted")
        assertFalse(session.busy)
        session.newChat()
        session.openChat(id)
        mainScheduler.runCurrent()
        assertTrue(session.busy)
        assertTrue(session.items.isEmpty())

        storageScheduler.runCurrent() // Old snapshot commits.
        mainScheduler.runCurrent() // New final snapshot is queued; open must still be waiting.
        assertTrue(session.items.isEmpty())
        assertTrue(session.busy)
        assertTrue((disk.load(id).last() as ChatItem.Assistant).note!!.contains("прерван"))

        drainCurrentWork()
        assertFalse(session.busy)
        assertEquals(id, session.currentId)
        assertEquals("question", (session.items.first() as ChatItem.User).text)
        val restored = session.items.last() as ChatItem.Assistant
        assertEquals("Ошибка: startup interrupted", restored.note)
        assertFalse(restored.inProgress)
        assertEquals(disk.load(id), session.items.toList())
    }

    @Test fun `deleting with an in flight save drops the newer pending save and cannot resurrect history`() {
        val id = enqueueInitialCheckpoint()
        session.serviceFailed(starts.last(), "startup interrupted")
        assertFalse(session.busy)
        session.deleteChat(id)
        mainScheduler.runCurrent()
        assertTrue(session.busy)

        // Serial IO commits the already submitted write before deleting the same file.
        // A pending final snapshot must not be submitted after this deletion.
        drainCurrentWork()
        assertFalse(session.busy)
        assertNull(session.currentId)
        assertTrue(session.items.isEmpty())
        assertTrue(session.chats.none { it.id == id })
        assertTrue(disk.list().none { it.id == id })
        assertFalse(File(app.filesDir, "chats/$id.json").exists())

        drainCurrentWork()
        assertTrue(disk.load(id).isEmpty())
        assertFalse(File(app.filesDir, "chats/$id.json").exists())
    }

    @Test fun `partial streaming checkpoint cannot overwrite the final answer when reopening`() {
        native.streamPartial = true
        session.send("question")
        val id = session.currentId!!
        var finishes = 0
        session.runPending(starts.last()) { finishes++ }
        mainScheduler.runCurrent()

        // Streaming updates and final output have reached the UI while storage is still blocked.
        assertEquals("final answer", (session.items.last() as ChatItem.Assistant).content)
        assertEquals(0, finishes)
        session.openChat(id) // Switching history while final persistence is pending is deliberately guarded.
        assertEquals("final answer", (session.items.last() as ChatItem.Assistant).content)
        drainCurrentWork()
        assertEquals(1, finishes)

        session.newChat()
        session.openChat(id)
        drainCurrentWork()
        val restored = session.items.last() as ChatItem.Assistant
        assertEquals("final answer", restored.content)
        assertNull(restored.note)
        assertFalse(restored.inProgress)
        assertEquals(disk.load(id), session.items.toList())
    }

    private fun enqueueInitialCheckpoint(): String {
        session.send("question")
        mainScheduler.runCurrent() // Submit the initial snapshot without running the native operation or IO.
        return session.currentId!!
    }

    private fun drainCurrentWork() {
        // Every storage completion resumes on Main, which may submit another checkpoint or a history read.
        repeat(8) {
            mainScheduler.runCurrent()
            storageScheduler.runCurrent()
        }
        mainScheduler.runCurrent()
    }

    private class FakeEngine : InferenceEngine {
        var streamPartial = false
        override fun prepare() = Unit
        override fun cancel() = Unit
        override fun unload() = Unit
        override fun load(path: ByteArray, nCtx: Int, nThreads: Int, kvQ8: Boolean, cpuMask: Long) =
            """{"ok":true}""".toByteArray()
        override fun warmup(system: ByteArray, tools: ByteArray, enableThinking: Boolean, cacheDir: ByteArray,
            listener: LlamaNative.Listener) = """{"ok":true}""".toByteArray()
        override fun chat(messages: ByteArray, tools: ByteArray, enableThinking: Boolean, maxTokens: Int,
            listener: LlamaNative.Listener): ByteArray {
            if (streamPartial) listener.onDelta("partial answer".toByteArray())
            return """{"ok":true,"content":"final answer","stop":"eog"}""".toByteArray()
        }
    }
}
