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

@OptIn(ExperimentalCoroutinesApi::class)
@RunWith(RobolectricTestRunner::class)
@Config(sdk = [32], application = Application::class)
class ChatSessionTest {
    private val scheduler = TestCoroutineScheduler()
    private val dispatcher = StandardTestDispatcher(scheduler)
    private val native = FakeEngine()
    private val starts = mutableListOf<Long>()
    private lateinit var app: Application
    private lateinit var session: ChatSession
    private var finishes = 0
    private var rejectService = false

    @Before fun setup() {
        Dispatchers.setMain(dispatcher)
        app = RuntimeEnvironment.getApplication()
        File(app.getExternalFilesDir(null), "models/granite-test.gguf").apply {
            parentFile!!.mkdirs()
            writeText("fake; never passed to JNI")
        }
        session = ChatSession(app, native, dispatcher, dispatcher) { id ->
            if (rejectService) throw IllegalStateException("service unavailable")
            starts += id
        }
        scheduler.runCurrent()
        execute()
        assertNotNull(session.loaded)
    }

    @After fun tearDown() { Dispatchers.resetMain() }

    private fun execute() {
        session.runPending(starts.last()) { finishes++ }
        scheduler.runCurrent()
    }

    @Test fun `native exception releases busy and next request succeeds`() {
        native.chatResult = { throw IllegalStateException("decode failed") }
        session.send("first")
        execute()
        assertFalse(session.busy)
        assertEquals(Status.Idle, session.status)
        assertTrue((session.items.last() as ChatItem.Assistant).note!!.contains("decode failed"))
        native.chatResult = { success() }
        session.newChat()
        session.send("second")
        execute()
        assertEquals("answer", (session.items.last() as ChatItem.Assistant).content)
        assertFalse(session.busy)
        assertEquals(3, finishes) // model+warmup, failed request, successful request
    }

    @Test fun `stop before service begins is not lost`() {
        session.send("question")
        session.stop()
        native.chatResult = {
            assertTrue(native.cancelled)
            """{"ok":true,"content":"","stop":"cancel"}""".toByteArray()
        }
        execute()
        assertEquals("Остановлено", (session.items.last() as ChatItem.Assistant).note)
        session.newChat()
        session.send("next")
        assertFalse(native.cancelled)
    }

    @Test fun `stale callback cannot overwrite a new chat or its status`() {
        session.send("first")
        execute()
        val oldListener = native.lastListener!!
        session.newChat()
        session.send("next")
        oldListener.onProgress(10, 500)
        oldListener.onDelta("stale answer".toByteArray())
        scheduler.runCurrent()
        assertEquals(Status.Reading(0, 0, null), session.status)
        assertEquals("", (session.items.last() as ChatItem.Assistant).content)
        execute()
        assertEquals("answer", (session.items.last() as ChatItem.Assistant).content)
    }

    @Test fun `settings and chat switches cannot enqueue work during generation`() {
        session.send("question")
        val originalSettings = session.settings
        val originalId = session.currentId
        session.applySettings(originalSettings.copy(nCtx = 8192), force = true)
        session.newChat()
        session.refreshModels()
        assertEquals(originalSettings, session.settings)
        assertEquals(originalId, session.currentId)
        assertTrue(session.busy)
        assertEquals(2, starts.size)
        execute()
        assertFalse(session.busy)
    }

    @Test fun `service rejection and start timeout permit another request`() {
        rejectService = true
        session.send("rejected")
        assertFalse(session.busy)
        assertTrue((session.items.last() as ChatItem.Assistant).note!!.contains("service unavailable"))
        rejectService = false
        session.send("never started")
        val staleId = starts.last()
        scheduler.advanceTimeBy(10_001)
        scheduler.runCurrent()
        assertFalse(session.busy)
        session.send("new request")
        session.runPending(staleId) { }
        assertTrue(session.busy)
        execute()
        assertFalse(session.busy)
    }

    @Test fun `malformed result cannot strand the session`() {
        native.chatResult = { "not json".toByteArray() }
        session.send("question")
        execute()
        assertFalse(session.busy)
        assertTrue((session.items.last() as ChatItem.Assistant).note!!.startsWith("Ошибка:"))
    }

    @Test fun `persisted partial answer is marked interrupted on reload`() {
        val store = ChatStore(app.filesDir)
        val meta = ChatMeta("partial", "question", 1, "test")
        store.save(meta, listOf(ChatItem.User("question"), ChatItem.Assistant("part of answer", inProgress = true)))
        val restored = store.load(meta.id).last() as ChatItem.Assistant
        assertEquals("part of answer", restored.content)
        assertTrue(restored.note!!.contains("прерван"))
        assertFalse(restored.inProgress)
        store.save(meta, listOf(ChatItem.Assistant("complete")))
        assertEquals("complete", (store.load(meta.id).last() as ChatItem.Assistant).content)
        assertNull((store.load(meta.id).last() as ChatItem.Assistant).note)
    }

    @Test fun `failed model reload clears old loaded state and can be retried`() {
        native.failLoad = true
        session.applySettings(session.settings, force = true)
        execute()
        assertNull(session.loaded)
        assertFalse(session.busy)
        native.failLoad = false
        session.applySettings(session.settings, force = true)
        execute()
        assertNotNull(session.loaded)
        assertFalse(session.busy)
    }

    @Test fun `brief background trip retains model without load or warmup`() {
        session.setForeground(false)
        execute()
        scheduler.advanceTimeBy(500)
        session.setForeground(true)
        scheduler.runCurrent()
        scheduler.advanceTimeBy(ChatSession.BACKGROUND_IDLE_MS)
        scheduler.runCurrent()
        assertNotNull(session.loaded)
        assertEquals(0, native.unloads)
        assertEquals(1, native.loads)
        assertEquals(1, native.warmups)
    }

    @Test fun `idle background releases model and returning reloads exactly once`() {
        session.setForeground(false)
        execute()
        scheduler.advanceTimeBy(ChatSession.BACKGROUND_IDLE_MS + 1)
        scheduler.runCurrent()
        assertNull(session.loaded)
        assertTrue(session.memoryReleased)
        assertEquals(1, native.unloads)
        session.setForeground(true)
        session.setForeground(true)
        execute()
        assertNotNull(session.loaded)
        assertEquals(2, native.loads)
        assertFalse(session.memoryReleased)
    }

    @Test fun `background never unloads during an operation`() {
        session.send("long answer")
        session.runPending(starts.last()) { finishes++ }
        session.setForeground(false)
        native.chatResult = {
            assertEquals(0, native.unloads)
            success()
        }
        scheduler.runCurrent()
        assertEquals(1, native.unloads)
    }

    @Test fun `memory pressure cancels native first and unloads only after it returns`() {
        session.send("long answer")
        session.runPending(starts.last()) { finishes++ }
        session.onMemoryPressure()
        native.chatResult = {
            assertTrue(native.cancelled)
            assertEquals(0, native.unloads)
            """{"ok":true,"content":"partial","stop":"cancel"}""".toByteArray()
        }
        scheduler.runCurrent()
        assertEquals(1, native.unloads)
        assertNull(session.loaded)
        assertFalse(session.busy)
        assertEquals("partial", (session.items.last() as ChatItem.Assistant).content)
        assertEquals(1, native.loads) // no immediate reload loop under memory pressure
    }

    @Test fun `background timer cannot unload newly started request`() {
        session.setForeground(false)
        execute()
        scheduler.advanceTimeBy(ChatSession.BACKGROUND_IDLE_MS - 1)
        session.setForeground(true)
        scheduler.runCurrent()
        session.send("question")
        execute()
        scheduler.advanceTimeBy(100)
        scheduler.runCurrent()
        assertEquals(0, native.unloads)
        assertNotNull(session.loaded)
    }

    @Test fun `advisory low memory does not cancel visible user work`() {
        session.send("question")
        session.onMemoryPressure(critical = false)
        assertFalse(native.cancelled)
        execute()
        assertNotNull(session.loaded)
        assertEquals(0, native.unloads)
    }

    @Test fun `background advisory pressure releases after work without cancelling it`() {
        session.send("question")
        session.setForeground(false)
        session.onMemoryPressure(critical = false)
        assertFalse(native.cancelled)
        execute()
        assertEquals("answer", (session.items.last() as ChatItem.Assistant).content)
        assertEquals(1, native.unloads)
    }

    @Test fun `prefix cache has both byte and entry limits`() {
        val dir = File(app.cacheDir, "prefix-budget").apply { mkdirs() }
        (1..5).forEach { i -> File(dir, "$i.state").apply { writeBytes(ByteArray(40)); setLastModified(i * 1000L) } }
        File(dir, "unfinished.tmp").writeBytes(ByteArray(1))
        ChatSession.prunePrefixCache(dir, maxBytes = 90, keep = 3)
        assertEquals(setOf("5.state", "4.state"), dir.listFiles()!!.map { it.name }.toSet())
        ChatSession.prunePrefixCache(dir, maxBytes = 90, keep = 1)
        assertEquals(listOf("5.state"), dir.listFiles()!!.map { it.name })
    }

    @Test fun `returning after advisory trim keeps model when answer completes`() {
        session.send("question")
        session.setForeground(false)
        session.onMemoryPressure(critical = false)
        session.setForeground(true)
        execute()
        assertNotNull(session.loaded)
        assertEquals(0, native.unloads)
    }

    @Test fun `idle cleanup keeps service until unload returns and blocks early new work`() {
        session.setForeground(false)
        var ended = false
        session.runPending(starts.last()) {
            assertEquals(1, native.unloads)
            assertTrue(session.busy)
            assertFalse(session.send("must not race service teardown"))
            ended = true
        }
        scheduler.runCurrent()
        assertFalse(ended)
        assertEquals(0, native.unloads)
        scheduler.advanceTimeBy(ChatSession.BACKGROUND_IDLE_MS + 1)
        scheduler.runCurrent()
        assertTrue(ended)
        assertFalse(session.busy)
    }

    @Test fun `rejected cleanup service releases without a checkpoint instead of retrying forever`() {
        rejectService = true
        session.setForeground(false)
        scheduler.runCurrent()
        assertTrue(native.cancelled)
        assertEquals(1, native.unloads)
        assertNull(session.loaded)
        assertFalse(session.busy)
    }

    @Test fun `rejected model replacement cannot hide old native ownership from background cleanup`() {
        rejectService = true
        session.applySettings(session.settings.copy(nCtx = 8192))
        assertNull(session.loaded)
        assertFalse(session.busy)
        assertEquals(0, native.unloads)
        rejectService = false
        session.setForeground(false)
        execute()
        scheduler.advanceTimeBy(ChatSession.BACKGROUND_IDLE_MS + 1)
        scheduler.runCurrent()
        assertEquals(1, native.unloads)
        assertFalse(session.busy)
    }

    @Test fun `critical memory pressure releases old model after undispatched replacement`() {
        rejectService = true
        session.applySettings(session.settings.copy(nCtx = 8192))
        session.onMemoryPressure()
        scheduler.runCurrent()
        assertEquals(1, native.unloads)
        assertTrue(native.cancelled)
        assertNull(session.loaded)
        assertFalse(session.busy)
    }

    @Test fun `corrupt history cannot replace or overwrite current chat`() {
        session.send("keep this chat")
        execute()
        val id = session.currentId
        val items = session.items.toList()
        val broken = File(app.filesDir, "chats/broken.json").apply { writeText("{broken") }
        session.openChat("broken")
        scheduler.runCurrent()
        assertEquals(id, session.currentId)
        assertEquals(items, session.items.toList())
        assertTrue(session.error!!.contains("Не удалось открыть"))
        session.send("still the original conversation")
        execute()
        assertEquals("{broken", broken.readText())
    }

    @Test fun `all current function results precede continuation and old replies are rejected`() {
        val first = ToolCall("first", "{}", "1")
        val second = ToolCall("second", "{}", "2")
        session.items += ChatItem.Assistant(toolCalls = listOf(first, second))
        val startsBefore = starts.size
        assertTrue(session.answerTool(first, "one"))
        assertFalse(session.busy)
        assertEquals(startsBefore, starts.size)
        assertFalse(session.answerTool(first, "duplicate"))
        assertTrue(session.answerTool(second, "two"))
        assertEquals(startsBefore + 1, starts.size)
        execute()
        assertFalse(session.answerTool(second, "late reply"))
    }

    @Test fun `rejected send reports false so composer can retain draft`() {
        assertTrue(session.send("first"))
        assertFalse(session.send("draft typed during processing"))
        execute()
        assertTrue(session.send("draft typed during processing"))
        execute()
    }

    private class FakeEngine : InferenceEngine {
        var cancelled = false
        var failLoad = false
        var lastListener: LlamaNative.Listener? = null
        var chatResult: () -> ByteArray = { success() }
        override fun prepare() { cancelled = false }
        override fun cancel() { cancelled = true }
        override fun unload() { unloads++ }
        var unloads = 0
        var loads = 0
        var warmups = 0
        override fun load(path: ByteArray, nCtx: Int, nThreads: Int, kvQ8: Boolean, cpuMask: Long): ByteArray {
            loads++
            if (failLoad) throw IllegalStateException("load failed")
            return """{"ok":true}""".toByteArray()
        }
        override fun warmup(system: ByteArray, tools: ByteArray, enableThinking: Boolean, cacheDir: ByteArray,
            listener: LlamaNative.Listener): ByteArray { warmups++; return """{"ok":true}""".toByteArray() }
        override fun chat(messages: ByteArray, tools: ByteArray, enableThinking: Boolean, maxTokens: Int,
            listener: LlamaNative.Listener): ByteArray {
            lastListener = listener
            return chatResult()
        }
    }

    companion object {
        private fun success() = """{"ok":true,"content":"answer","stop":"eog"}""".toByteArray()
    }
}
