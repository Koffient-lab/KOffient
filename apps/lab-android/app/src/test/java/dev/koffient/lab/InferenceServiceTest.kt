package dev.koffient.lab

import android.content.Intent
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
import org.robolectric.Robolectric
import org.robolectric.RobolectricTestRunner
import org.robolectric.RuntimeEnvironment
import org.robolectric.Shadows.shadowOf
import org.robolectric.annotation.Config
import org.robolectric.shadows.ShadowPowerManager
import java.io.File

@OptIn(ExperimentalCoroutinesApi::class)
@RunWith(RobolectricTestRunner::class)
@Config(sdk = [32, 34], application = InferenceServiceTest.TestApp::class)
class InferenceServiceTest {
    private val scheduler = TestCoroutineScheduler()
    private val dispatcher = StandardTestDispatcher(scheduler)
    private lateinit var app: TestApp
    private lateinit var session: ChatSession

    @Before fun setup() {
        Dispatchers.setMain(dispatcher)
        app = RuntimeEnvironment.getApplication() as TestApp
        app.dispatcher = dispatcher
        File(app.getExternalFilesDir(null), "models/test.gguf").apply { parentFile!!.mkdirs(); writeText("fake") }
        session = app.session
        scheduler.runCurrent()
    }

    @After fun teardown() { Dispatchers.resetMain() }

    @Test fun `foreground operation holds CPU only until it completes`() {
        val controller = Robolectric.buildService(InferenceService::class.java).create()
        val service = controller.get()
        service.onStartCommand(shadowOf(app).nextStartedService, 0, 1)
        val lock = ShadowPowerManager.getLatestWakeLock()
        assertTrue(lock.isHeld)
        assertNotNull(shadowOf(service).lastForegroundNotification)
        assertTrue(session.busy)
        scheduler.runCurrent()
        assertFalse(session.busy)
        assertFalse(lock.isHeld)
        assertTrue(shadowOf(service).isStoppedBySelf)
        controller.destroy()
    }

    @Test fun `notification cancel waits for native work before releasing CPU`() {
        val controller = Robolectric.buildService(InferenceService::class.java).create()
        val service = controller.get()
        service.onStartCommand(shadowOf(app).nextStartedService, 0, 1)
        val lock = ShadowPowerManager.getLatestWakeLock()
        service.onStartCommand(Intent(app, InferenceService::class.java).setAction("dev.koffient.lab.STOP"), 0, 2)
        assertTrue(app.native.cancelled)
        assertTrue(lock.isHeld)
        assertTrue(session.busy)
        scheduler.runCurrent()
        assertFalse(lock.isHeld)
        assertFalse(session.busy)
        controller.destroy()
    }

    @Test fun `duplicate service intent does not release active operation`() {
        val controller = Robolectric.buildService(InferenceService::class.java).create()
        val service = controller.get()
        val intent = shadowOf(app).nextStartedService
        service.onStartCommand(intent, 0, 1)
        val lock = ShadowPowerManager.getLatestWakeLock()
        service.onStartCommand(intent, 0, 2)
        assertTrue(lock.isHeld)
        assertTrue(session.busy)
        assertFalse(shadowOf(service).isStoppedBySelf)
        scheduler.runCurrent()
        assertFalse(lock.isHeld)
        controller.destroy()
    }

    @Test fun `screen view models share the process session`() {
        val first = ChatViewModel(app)
        val second = ChatViewModel(app)
        assertSame(session, first.session)
        assertSame(first.session, second.session)
    }

    @Test fun `stale intent stops an unowned service while another request is pending`() {
        val validIntent = shadowOf(app).nextStartedService
        val controller = Robolectric.buildService(InferenceService::class.java).create()
        val service = controller.get()
        val staleIntent = Intent(app, InferenceService::class.java).putExtra("operation", -1L)
        service.onStartCommand(staleIntent, 0, 1)
        assertTrue(session.busy)
        assertFalse(app.native.cancelled)
        assertTrue(shadowOf(service).isStoppedBySelf)
        assertNull(shadowOf(service).lastForegroundNotification)
        controller.destroy()

        // Stopping the unrelated service must not reject the pending, valid request.
        val validController = Robolectric.buildService(InferenceService::class.java).create()
        val validService = validController.get()
        validService.onStartCommand(validIntent, 0, 2)
        assertTrue(ShadowPowerManager.getLatestWakeLock().isHeld)
        scheduler.runCurrent()
        assertFalse(session.busy)
        validController.destroy()
    }

    class TestApp : LabApplication() {
        lateinit var dispatcher: kotlinx.coroutines.CoroutineDispatcher
        val native = FakeEngine()
        override fun createSession() = ChatSession(this, native, dispatcher, dispatcher)
    }

    class FakeEngine : InferenceEngine {
        var cancelled = false
        override fun prepare() { cancelled = false }
        override fun cancel() { cancelled = true }
        override fun unload() = Unit
        override fun load(path: ByteArray, nCtx: Int, nThreads: Int, kvQ8: Boolean, cpuMask: Long) =
            if (cancelled) """{"ok":false,"error":"cancelled"}""".toByteArray() else """{"ok":true}""".toByteArray()
        override fun warmup(system: ByteArray, tools: ByteArray, enableThinking: Boolean, cacheDir: ByteArray,
            listener: LlamaNative.Listener) = """{"ok":true}""".toByteArray()
        override fun chat(messages: ByteArray, tools: ByteArray, enableThinking: Boolean, maxTokens: Int,
            listener: LlamaNative.Listener) = """{"ok":true,"content":"answer"}""".toByteArray()
    }
}
