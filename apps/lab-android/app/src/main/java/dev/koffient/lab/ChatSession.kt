package dev.koffient.lab

import android.app.Application
import android.content.Context
import android.util.Log
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateListOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import kotlinx.coroutines.CoroutineDispatcher
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.ExperimentalCoroutinesApi
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.asCoroutineDispatcher
import kotlinx.coroutines.delay
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import kotlinx.coroutines.withTimeoutOrNull
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.util.concurrent.Executors

/** Process-owned session: Activity recreation never creates a second native engine or cancels an answer. */
@OptIn(ExperimentalCoroutinesApi::class)
class ChatSession(
    private val app: Application,
    private val native: InferenceEngine = KmpInferenceEngine,
    engineDispatcher: CoroutineDispatcher? = null,
    private val storageDispatcher: CoroutineDispatcher = Dispatchers.IO.limitedParallelism(1),
    private val startService: (Long) -> Unit = { InferenceService.start(app, it) },
) {
    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.Main.immediate)
    /** llama.cpp is not thread-safe: every native call except cancel() goes through this one thread. */
    private val engine = engineDispatcher ?: Executors.newSingleThreadExecutor { r -> Thread(r, "llama").apply { priority = Thread.MAX_PRIORITY } }
        .asCoroutineDispatcher()
    private val prefs = app.getSharedPreferences("lab", Context.MODE_PRIVATE)
    private val threads = Device.bigCores()
    private data class Operation(
        val id: Long,
        val block: suspend () -> Unit,
        val onFailure: (String) -> Unit,
        var started: Boolean = false,
    )
    private var nextOperation = 0L
    private var operation by mutableStateOf<Operation?>(null)
    @Volatile private var foreground = true
    private var releaseSignal: CompletableDeferred<Unit>? = null
    private var releasing by mutableStateOf(false)
    private var finishingOperation by mutableStateOf(false)
    // UI loaded becomes null before a replacement starts. A rejected service/invalid replacement
    // can still leave the previous native model resident; only successful unload proves ownership ended.
    private var nativeMayHoldModel = false
    private var historyLoading by mutableStateOf(false)
    private var releaseAfterOperation = false
    private var criticalRelease = false
    private var cancellationNote: String? = null
    private var resumeAfterRelease = false
    private var historyRevision = 0L
    private var warmedSystem: String? = null
    private var warmedTools: String? = null
    var memoryReleased by mutableStateOf(false); private set

    val modelsDir: File = File(app.getExternalFilesDir(null), "models").apply { mkdirs() }
    val adbPath: String get() = modelsDir.absolutePath.replace("/storage/emulated/0", "/sdcard")

    var models by mutableStateOf<List<ModelFile>>(emptyList()); private set
    var settings by mutableStateOf(loadSettings()); private set
    var loaded by mutableStateOf<ModelFile?>(null); private set
    var status by mutableStateOf<Status>(Status.Idle); private set
    var error by mutableStateOf<String?>(null)
    val items = mutableStateListOf<ChatItem>()

    private val store = ChatStore(app.filesDir)
    private data class SavedChat(val meta: ChatMeta, val items: List<ChatItem>)
    private val pendingSaves = linkedMapOf<String, SavedChat>()
    private var saveJob: Job? = null
    private val prefixDir = File(app.filesDir, "prefix").apply { mkdirs() }
    var chats by mutableStateOf<List<ChatMeta>>(emptyList()); private set
    var currentId by mutableStateOf<String?>(null); private set

    val busy: Boolean get() = operation != null || releasing || historyLoading || finishingOperation
    val computing: Boolean get() = operation != null

    /** A brief trip to another app keeps the cache; an idle background app releases model and KV memory. */
    fun setForeground(visible: Boolean) {
        foreground = visible
        if (visible) {
            releaseSignal?.complete(Unit)
            if (!criticalRelease) releaseAfterOperation = false
            if (releasing) resumeAfterRelease = true
            else if (memoryReleased && !busy) applySettings(settings)
        } else {
            resumeAfterRelease = false
            scheduleRelease()
        }
    }

    fun onMemoryPressure(critical: Boolean = true) {
        // RUNNING_LOW is advisory and commonly emitted while loading a model. Cancelling there
        // makes loading impossible on a busy phone; only critical pressure interrupts visible work.
        if (!critical && foreground) return
        Log.i("koffient-session", "memory pressure: critical=$critical foreground=$foreground computing=$computing")
        releaseSignal?.complete(Unit)
        if (operation != null) {
            releaseAfterOperation = true
            if (critical) {
                criticalRelease = true
                cancellationNote = "Остановлено: недостаточно памяти"
                error = "Недостаточно памяти: обработка остановлена, модель будет выгружена"
                native.cancel()
            }
        } else if (critical) {
            // Do not write a large disposable checkpoint while the system needs memory now.
            native.cancel()
            releaseModel()
        } else scheduleRelease()
    }

    private fun scheduleRelease() {
        if (foreground || busy || !nativeMayHoldModel) return
        val signal = CompletableDeferred<Unit>()
        releaseSignal = signal
        // Start while leaving the visible Activity, not after a background timer: Android can reject a delayed
        // foreground-service start. The service protects both the grace period and disk checkpoint/unload.
        startOperation(onFailure = { message ->
            releaseSignal = null
            Log.w("koffient-session", "cleanup service unavailable; releasing without checkpoint: $message")
            // serviceFailed() has already cancelled native, so unload skips its optional recent checkpoint.
            releaseModel()
        }) {
            try { withTimeoutOrNull(BACKGROUND_IDLE_MS) { signal.await() } }
            finally { releaseSignal = null }
            // runPending's finally releases a background model before stopping the service.
        }
    }

    private fun releaseModel(resumeWhenVisible: Boolean = true): Job? {
        if (operation != null || releasing || historyLoading || !nativeMayHoldModel) return null
        Log.i("koffient-session", "releasing idle model")
        releasing = true
        status = Status.Releasing
        loaded = null
        memoryReleased = true
        warmedSystem = null
        warmedTools = null
        return scope.launch {
            try {
                withContext(engine) { native.unload() }
                nativeMayHoldModel = false
            } catch (e: Exception) {
                error = "Не удалось освободить модель: ${e.message}"
            } finally {
                releasing = false
                status = if (models.isEmpty()) Status.NoModels else Status.Idle
                if (resumeWhenVisible) resumeReleasedModel()
            }
        }
    }

    private fun resumeReleasedModel() {
        val resume = resumeAfterRelease && foreground
        resumeAfterRelease = false
        if (resume) applySettings(settings)
    }

    internal fun acceptsOperation(id: Long): Boolean = operation?.let { it.id == id && !it.started } == true

    /** Called on the main thread only, after the foreground service has acquired its wake lock. */
    internal fun runPending(id: Long, finished: () -> Unit) {
        val op = operation
        if (op == null || op.id != id || op.started) {
            if (op == null) finished()
            return
        }
        op.started = true
        scope.launch {
            try {
                op.block()
            } catch (e: Exception) {
                Log.e("koffient-session", "operation ${op.id} failed", e)
                op.onFailure(e.message ?: e.javaClass.simpleName)
            } finally {
                // Keep foreground priority and the wake lock until the final checkpoint is durable.
                // Otherwise Android may freeze/kill a background process between completion and fsync.
                saveJob?.join()
                finishingOperation = true
                operation = null
                status = if (models.isEmpty()) Status.NoModels else Status.Idle
                if (releaseAfterOperation || !foreground) {
                    releaseAfterOperation = false
                    criticalRelease = false
                    // Finish native cleanup while the FGS still protects this background process.
                    releaseModel(resumeWhenVisible = false)?.join()
                }
                try { finished() } finally { finishingOperation = false }
                resumeReleasedModel()
            }
        }
    }

    private fun startOperation(onFailure: (String) -> Unit = { error = it }, block: suspend () -> Unit) {
        check(operation == null)
        val op = Operation(++nextOperation, block, onFailure)
        operation = op
        cancellationNote = null
        try {
            // Arm before enqueueing work: Stop must also cancel a request that has not entered JNI yet.
            native.prepare()
            startService(op.id)
            scope.launch {
                delay(10_000)
                if (operation === op && !op.started) serviceFailed(op.id, "Не удалось запустить фоновую обработку")
            }
        } catch (e: Exception) {
            serviceFailed(op.id, e.message ?: "Не удалось запустить фоновую обработку")
        }
    }

    internal fun serviceFailed(id: Long, message: String) {
        val op = operation ?: return
        if (op.id != id) return
        native.cancel()
        if (!op.started) {
            operation = null
            status = if (models.isEmpty()) Status.NoModels else Status.Idle
            op.onFailure(message)
            if (releaseAfterOperation) {
                releaseAfterOperation = false
                releaseModel()
            } else scheduleRelease()
        } else {
            error = message
        }
    }

    private fun postUpdate(op: Operation?, update: () -> Unit) {
        scope.launch {
            if (op != null && operation === op) update()
        }
    }

    init {
        refreshModels()
        historyLoading = true
        scope.launch {
            try {
                val selected = prefs.getString("chat", null)
                chats = withContext(storageDispatcher) { store.list() }
                val id = selected?.takeIf { value -> chats.any { it.id == value } }
                val restored = withContext(storageDispatcher) { selected?.let(store::load).orEmpty() }
                currentId = id
                items.addAll(restored)
            } catch (e: Exception) {
                error = "Не удалось восстановить чат: ${e.message}"
            } finally {
                historyLoading = false
            }
            applySettings(settings, force = true)
        }
    }

    // ---- chats ----

    fun newChat() {
        if (busy) return
        historyRevision++
        items.clear()
        currentId = null
        prefs.edit().remove("chat").apply()
    }

    fun openChat(id: String) {
        if (busy) return
        val revision = ++historyRevision
        historyLoading = true
        scope.launch {
            try {
                saveJob?.join()
                val restored = withContext(storageDispatcher) { store.load(id) }
                if (revision == historyRevision) {
                    items.clear()
                    items.addAll(restored)
                    currentId = id
                    prefs.edit().putString("chat", id).apply()
                }
            } catch (e: Exception) {
                error = "Не удалось открыть чат: ${e.message}"
            } finally {
                historyLoading = false
                scheduleRelease()
            }
        }
    }

    fun deleteChat(id: String) {
        if (busy) return
        pendingSaves.remove(id)
        historyLoading = true
        scope.launch {
            try {
                withContext(storageDispatcher) { store.delete(id) }
                chats = chats.filterNot { it.id == id }
                historyLoading = false
                if (currentId == id) newChat()
            } catch (e: Exception) {
                error = "Не удалось удалить чат: ${e.message}"
            } finally {
                historyLoading = false
                scheduleRelease()
            }
        }
    }

    private fun saveChat() {
        val id = currentId ?: java.util.UUID.randomUUID().toString().also {
            currentId = it
            prefs.edit().putString("chat", it).apply()
        }
        val first = items.firstOrNull { it is ChatItem.User } as? ChatItem.User
        val title = first?.text?.lineSequence()?.firstOrNull()?.take(60) ?: "Новый чат"
        val meta = ChatMeta(id, title, System.currentTimeMillis(), loaded?.title ?: "")
        chats = listOf(meta) + chats.filterNot { it.id == id }
        // A slow disk must not accumulate one full history snapshot for every streaming checkpoint.
        pendingSaves[id] = SavedChat(meta, items.toList())
        if (saveJob?.isActive == true) return
        saveJob = scope.launch {
            while (pendingSaves.isNotEmpty()) {
                val nextId = pendingSaves.keys.first()
                val snapshot = pendingSaves.remove(nextId) ?: continue
                try {
                    withContext(storageDispatcher) { store.save(snapshot.meta, snapshot.items) }
                } catch (e: Exception) {
                    error = "Не удалось сохранить чат: ${e.message}"
                }
            }
        }
    }

    fun refreshModels() {
        models = modelsDir.listFiles { f -> f.isFile && f.extension.lowercase() in setOf("gguf", "koff") }
            ?.sortedWith(compareBy({ !it.name.startsWith("granite") }, { it.name }))
            ?.map(::ModelFile).orEmpty()
        if (!busy) status = if (models.isEmpty()) Status.NoModels else Status.Idle
    }

    /** Loads the model again only when the model file, n_ctx or KV type changed (or [force]). */
    fun applySettings(new: Settings, force: Boolean = false) {
        if (busy) return
        val old = settings
        settings = new
        saveSettings(new)
        val model = models.firstOrNull { it.path == new.modelPath } ?: models.firstOrNull() ?: return
        val reload = force || loaded?.path != model.path || old.nCtx != new.nCtx || old.kvQ8 != new.kvQ8
        if (!reload) {
            if (loaded != null && (old.systemPrompt != new.systemPrompt || old.toolsJson != new.toolsJson)) {
                status = Status.Warming(0, 0, null)
                startOperation { warmup() }
            }
            return
        }
        if (new.modelPath != model.path) settings = new.copy(modelPath = model.path).also(::saveSettings)
        status = Status.Loading(model.title)
        loaded = null
        memoryReleased = false
        warmedSystem = null
        warmedTools = null
        nativeMayHoldModel = true
        val requestedAt = System.nanoTime()
        startOperation {
            val r = withContext(engine) {
                JSONObject(String(native.load(model.path.toByteArray(), new.nCtx, threads, new.kvQ8, Device.bigCpuMask())))
            }
            Log.i("koffient-session", JSONObject()
                .put("event", "model_loaded")
                .put("load_e2e_ms", (System.nanoTime() - requestedAt) / 1_000_000.0)
                .put("backend_load_ms", r.optDouble("load_ms", 0.0))
                .put("ok", r.optBoolean("ok"))
                .put("model_format", model.file.extension)
                .put("model_file", model.file.name).toString())
            if (r.optBoolean("ok")) {
                loaded = model
                warmup()
                Log.i("koffient-session", JSONObject()
                    .put("event", "model_prepare_finished")
                    .put("ready_e2e_ms", (System.nanoTime() - requestedAt) / 1_000_000.0)
                    .put("warmup_completed", warmedSystem != null)
                    .put("model_format", model.file.extension).toString())
            } else {
                loaded = null
                val message = r.optString("error")
                if (message != "cancelled") {
                    error = message
                    Log.e("koffient-session", "model load failed: $error")
                }
            }
        }
    }

    /**
     * Computes the system prompt + tools once, right after a load (or a prompt/tools change), instead of on the first
     * question; the state is saved to disk and restored in a fraction of a second on the next launch.
     */
    private suspend fun warmup(systemText: String = Defaults.systemWithDate(settings.systemPrompt)) {
        val system = systemText.toByteArray()
        val toolsText = settings.toolsJson.ifBlank { defaultTools() }
        val tools = toolsText.toByteArray()
        status = Status.Warming(0, 0, null)
        val started = System.nanoTime()
        val op = operation
        val listener = object : LlamaNative.Listener {
            override fun onProgress(done: Int, total: Int) {
                val secs = (System.nanoTime() - started) / 1e9
                val eta = if (done > 0 && done < total) ((total - done) * secs / done).toInt() else null
                postUpdate(op) { status = Status.Warming(done, total, eta) }
            }

            override fun onDelta(bytes: ByteArray) = Unit
        }
        val r = withContext(engine) {
            JSONObject(String(native.warmup(system, tools, false, prefixDir.absolutePath.toByteArray(), listener)))
        }
        if (!r.optBoolean("ok") && r.optString("error") != "cancelled") error = "Предрасчёт промпта: " + r.optString("error")
        if (r.optBoolean("ok")) { warmedSystem = systemText; warmedTools = toolsText }
        if (r.optBoolean("ok") && r.has("cache_persisted") && !r.optBoolean("cache_persisted")) {
            error = "Промпт готов, но его кеш не сохранён на диск. При следующей загрузке подготовка повторится."
        }
        withContext(storageDispatcher) { prunePrefixCache(prefixDir) }
    }

    companion object {
        // A cached process may be frozen after a few seconds. Do not rely on a long background timer.
        internal const val BACKGROUND_IDLE_MS = 1_500L

        internal fun prunePrefixCache(dir: File, maxBytes: Long = 512L * 1024 * 1024, keep: Int = 3) {
            var bytes = 0L
            var count = 0
            dir.listFiles().orEmpty().filter { it.isFile }.sortedByDescending { it.lastModified() }.forEach { file ->
                val size = file.length()
                if (file.name.endsWith(".tmp") || count >= keep || size > maxBytes - bytes) file.delete()
                else { bytes += size; count++ }
            }
        }
    }

    fun send(text: String): Boolean {
        val t = text.trim()
        if (t.isEmpty() || busy || loaded == null) return false
        items += ChatItem.User(t)
        saveChat()
        generate()
        return true
    }

    fun canAnswerTool(call: ToolCall): Boolean {
        val idx = items.indexOfLast { it is ChatItem.Assistant }
        val answer = items.getOrNull(idx) as? ChatItem.Assistant ?: return false
        return call in answer.toolCalls && call.id !in answer.answered &&
            items.drop(idx + 1).all { it is ChatItem.ToolResult }
    }

    /** "Ответить за функцию": the tester supplies the function result, the model continues. */
    fun answerTool(call: ToolCall, result: String): Boolean {
        if (busy || loaded == null || result.isBlank() || !canAnswerTool(call)) return false
        val idx = items.indexOfLast { it is ChatItem.Assistant && call in it.toolCalls }
        if (idx < 0 || call.id in (items[idx] as ChatItem.Assistant).answered) return false
        if (idx >= 0) {
            val a = items[idx] as ChatItem.Assistant
            items[idx] = a.copy(answered = a.answered + call.id)
        }
        items += ChatItem.ToolResult(call.id, call.name, result.trim())
        saveChat()
        val answer = items[idx] as ChatItem.Assistant
        if (answer.toolCalls.all { it.id in answer.answered }) generate()
        return true
    }

    fun stop() { if (computing) native.cancel() }

    private fun generate() {
        val system = Defaults.systemWithDate(settings.systemPrompt)
        val messages = buildMessages(system).toString().toByteArray()
        val toolsText = settings.toolsJson.ifBlank { defaultTools() }
        val tools = toolsText.toByteArray()
        items += ChatItem.Assistant(inProgress = true)
        saveChat()
        val slot = items.lastIndex
        status = Status.Reading(0, 0, null)
        val started = System.nanoTime()
        startOperation(onFailure = { message ->
            val a = items.getOrNull(slot) as? ChatItem.Assistant
            if (a != null) items[slot] = a.copy(note = "Ошибка: $message", inProgress = false)
            saveChat()
        }) {
            // The date is part of the system prompt. Refresh its checkpoint once after midnight,
            // without repeating warmup on every request or invalidating an unchanged conversation.
            if (warmedSystem != system || warmedTools != toolsText) warmup(system)
            val op = operation
            val listener = object : LlamaNative.Listener {
                override fun onProgress(done: Int, total: Int) {
                    val secs = (System.nanoTime() - started) / 1e9
                    val eta = if (done > 0 && done < total) ((total - done) * secs / done).toInt() else null
                    postUpdate(op) { status = Status.Reading(done, total, eta) }
                }

                private val raw = java.io.ByteArrayOutputStream()
                private var lastPost = 0L
                private var lastSave = 0L

                override fun onDelta(bytes: ByteArray) {
                    raw.write(bytes)
                    // At most ~10 UI updates a second: the UI must not compete with the engine threads for the big
                    // cores on every token. The final text arrives with the result anyway.
                    val now = System.nanoTime()
                    val interval = if (foreground) 100_000_000L else 2_000_000_000L
                    if (now - lastPost < interval) return
                    lastPost = now
                    // While streaming show plain text only; the tool call markup is parsed once at the end.
                    val text = String(raw.toByteArray())
                    val shown = text.substringBefore("<tool_call>").trim()
                    val callStarted = "<tool_call>" in text
                    postUpdate(op) {
                        status = Status.Generating
                        val a = items.getOrNull(slot) as? ChatItem.Assistant ?: return@postUpdate
                        items[slot] = a.copy(content = shown, note = if (callStarted) "Готовлю вызов функции…" else null)
                        if (now - lastSave >= 2_000_000_000L) {
                            lastSave = now
                            saveChat()
                        }
                    }
                }
            }
            val r = withContext(engine) {
                JSONObject(String(native.chat(messages, tools, false, Defaults.MAX_TOKENS, listener)))
            }
            val a = (items.getOrNull(slot) as? ChatItem.Assistant ?: ChatItem.Assistant()).copy(note = null, inProgress = false)
            items[slot] = if (!r.optBoolean("ok")) {
                a.copy(note = "Ошибка: " + r.optString("error"))
            } else {
                val (content, calls) = parseMessage(r)
                val m = r.optJSONObject("metrics")
                val cost = m?.let {
                    Cost(it.getDouble("ttft_ms"), it.getInt("prompt_cached"), it.getInt("prompt_new"),
                        it.getDouble("prompt_tps"), it.getInt("gen_tokens"), it.getDouble("gen_tps"))
                }
                val note = when (r.optString("stop")) {
                    "cancel" -> cancellationNote ?: "Остановлено"
                    "max" -> "Обрезано: кончилось место в контексте или лимит ответа"
                    "error" -> "Ошибка генерации"
                    "timeout" -> "Ответ остановлен: модель слишком долго не продвигалась. Можно повторить запрос."
                    else -> null
                }
                val trimmed = r.optInt("dropped_turns")
                val contextNote = if (trimmed > 0) "Ранние сообщения ($trimmed) не вошли в контекст модели; история сохранена." else null
                val emptyNote = if (content.isBlank() && calls.isEmpty() && note == null)
                    "Модель завершила ответ без текста. Переформулируйте запрос или начните новый чат." else null
                a.copy(content = content, toolCalls = calls, cost = cost,
                    note = listOfNotNull(note, contextNote, emptyNote).joinToString("\n").ifEmpty { null })
            }
            // Tap acceptance to the complete result applied to session state. Includes service startup,
            // worker dispatch and any prefix warmup, unlike backend-only TTFT/decode measurements.
            Log.i("koffient-session", JSONObject()
                .put("event", "answer_ready")
                .put("e2e_ms", (System.nanoTime() - started) / 1_000_000.0)
                .put("ok", r.optBoolean("ok"))
                .put("stop", r.optString("stop"))
                .put("model_format", loaded?.file?.extension ?: "unknown")
                .put("gen_tokens", r.optJSONObject("metrics")?.optInt("gen_tokens") ?: 0)
                .toString())
            saveChat()
        }
    }

    private fun buildMessages(system: String): JSONArray {
        val arr = JSONArray()
        arr.put(JSONObject().put("role", "system").put("content", system))
        for (it in items) when (it) {
            is ChatItem.User -> arr.put(JSONObject().put("role", "user").put("content", it.text))
            is ChatItem.Assistant -> {
                if (it.content.isEmpty() && it.toolCalls.isEmpty()) continue
                val m = JSONObject().put("role", "assistant").put("content", it.content)
                if (it.toolCalls.isNotEmpty()) {
                    m.put("tool_calls", JSONArray(it.toolCalls.map { c ->
                        JSONObject().put("id", c.id).put("type", "function")
                            .put("function", JSONObject().put("name", c.name).put("arguments", c.arguments))
                    }))
                }
                arr.put(m)
            }
            is ChatItem.ToolResult -> arr.put(
                JSONObject().put("role", "tool").put("tool_call_id", it.callId).put("name", it.name).put("content", it.content)
            )
        }
        return arr
    }

    private fun parseMessage(o: JSONObject): Pair<String, List<ToolCall>> {
        val calls = o.optJSONArray("tool_calls")?.let { a ->
            (0 until a.length()).map { i ->
                val c = a.getJSONObject(i)
                ToolCall(c.optString("name"), c.optString("arguments"), c.optString("id").ifEmpty { "call_$i" })
            }
        }.orEmpty()
        return o.optString("content").trim() to calls
    }

    fun defaultTools(): String = app.assets.open("tools.json").bufferedReader().use { it.readText() }

    private fun loadSettings() = Settings(
        modelPath = prefs.getString("model", null),
        kvQ8 = prefs.getBoolean("kvQ8", true),
        nCtx = prefs.getInt("nCtx", 4096),
        systemPrompt = prefs.getString("system", null) ?: Defaults.SYSTEM_PROMPT,
        toolsJson = prefs.getString("tools", null) ?: "",
    )

    private fun saveSettings(s: Settings) = prefs.edit()
        .putString("model", s.modelPath).putBoolean("kvQ8", s.kvQ8).putInt("nCtx", s.nCtx)
        .putString("system", s.systemPrompt).putString("tools", s.toolsJson).apply()

}
