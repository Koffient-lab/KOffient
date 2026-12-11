package dev.koffient.lab

import org.json.JSONArray
import org.json.JSONException
import org.json.JSONObject
import java.io.File
import java.io.IOException
import java.nio.file.Files
import java.nio.file.NoSuchFileException
import java.nio.file.StandardCopyOption.ATOMIC_MOVE
import java.nio.file.StandardCopyOption.REPLACE_EXISTING

data class ChatMeta(val id: String, val title: String, val updated: Long, val model: String)

/**
 * Chats as one JSON file each in filesDir/chats. Small, disposable sidecars let the drawer list metadata
 * without parsing every conversation. All disk operations belong on the session's IO worker.
 */
class ChatStore(root: File) {
    private val dir = File(root, "chats").apply { mkdirs() }
    private val metadataDir = File(dir, "metadata")

    @Synchronized
    fun list(): List<ChatMeta> = dir.listFiles { f -> f.isFile && f.extension == "json" }.orEmpty()
        .mapNotNull(::readMetadata).sortedByDescending { it.updated }

    /**
     * A missing file is an empty history; an unreadable or damaged existing file is an error.
     * Callers must retain their current chat on failure instead of saving over a failed restore.
     */
    @Synchronized
    @Throws(IOException::class)
    fun load(id: String): List<ChatItem> {
        val file = chatFile(id)
        val content = try {
            // Unlike File.exists()/readText(), this distinguishes absence from permission/read failures.
            String(Files.readAllBytes(file.toPath()), Charsets.UTF_8)
        } catch (_: NoSuchFileException) {
            return emptyList()
        } catch (e: IOException) {
            throw IOException("Не удалось прочитать чат. Исходная история сохранена.", e)
        }
        return try {
            val o = JSONObject(content)
            metadataFromJson(o, id)
            val a = o.getJSONArray("items")
            (0 until a.length()).map { fromJson(a.getJSONObject(it)) }
        } catch (e: JSONException) {
            throw IOException("Файл чата повреждён или имеет неподдерживаемый формат. Исходная история сохранена.", e)
        } catch (e: IllegalArgumentException) {
            throw IOException("Файл чата повреждён: идентификатор не совпадает. Исходная история сохранена.", e)
        }
    }

    @Synchronized
    fun save(meta: ChatMeta, items: List<ChatItem>) {
        val file = chatFile(meta.id)
        val o = meta.toJson()
            .put("items", JSONArray(items.map(::toJson)))
        // Invalidate before replacing the source, including equal-length writes in the same clock tick.
        // If the process dies after the source commit, list() rebuilds only this missing sidecar.
        val metadata = File(metadataDir, "${meta.id}.json")
        if (metadata.exists() && !metadata.delete()) throw IOException("Cannot invalidate chat metadata: ${meta.id}")
        writeAtomic(file, o.toString(), sync = true)
        cacheMetadata(file, meta)
    }

    private fun writeAtomic(file: File, content: String, sync: Boolean) {
        val tmp = File(file.parentFile, "${file.name}.tmp")
        tmp.outputStream().use { out ->
            out.write(content.toByteArray(Charsets.UTF_8))
            if (sync) out.fd.sync()
        }
        // A process killed during writing leaves the previous JSON intact. A failed rename must be reported.
        Files.move(tmp.toPath(), file.toPath(), ATOMIC_MOVE, REPLACE_EXISTING)
    }

    @Synchronized
    fun delete(id: String) {
        val file = chatFile(id)
        if (file.exists() && !file.delete()) throw IOException("Cannot delete chat: $id")
        File(dir, "$id.json.tmp").delete()
        File(metadataDir, "$id.json").delete()
        File(metadataDir, "$id.json.tmp").delete()
    }

    private fun chatFile(id: String): File {
        require(id.matches(Regex("[A-Za-z0-9_-]+"))) { "Invalid chat ID" }
        return File(dir, "$id.json")
    }

    private fun readMetadata(file: File): ChatMeta? {
        val cached = File(metadataDir, file.name)
        try {
            // A damaged index must not become another full-conversation read/allocation.
            if (cached.isFile && cached.length() <= 16_384) {
                val o = JSONObject(cached.readText())
                if (o.optInt("version") == 1 && o.getLong("length") == file.length() &&
                    o.getLong("modified") == file.lastModified()) {
                    return metadataFromJson(o.getJSONObject("meta"), file.nameWithoutExtension)
                }
            }
        } catch (_: Exception) { /* A missing/corrupt cache is rebuilt from the authoritative chat. */ }
        return try {
            val meta = metadataFromJson(JSONObject(file.readText()), file.nameWithoutExtension)
            cacheMetadata(file, meta)
            meta
        } catch (_: Exception) {
            null // One damaged conversation must not hide the rest of the drawer.
        }
    }

    private fun metadataFromJson(o: JSONObject, expectedId: String): ChatMeta {
        val id = o.getString("id")
        require(id == expectedId) { "Chat ID does not match its file" }
        chatFile(id)
        return ChatMeta(id, o.optString("title"), o.optLong("updated"), o.optString("model"))
    }

    private fun cacheMetadata(file: File, meta: ChatMeta) {
        try {
            metadataDir.mkdirs()
            val o = JSONObject().put("version", 1).put("length", file.length()).put("modified", file.lastModified())
                .put("meta", meta.toJson())
            // This cache is reconstructible: only the history needs a durability fsync.
            writeAtomic(File(metadataDir, file.name), o.toString(), sync = false)
        } catch (_: Exception) { /* Saving a disposable cache cannot fail an already committed history. */ }
    }

    private fun ChatMeta.toJson(): JSONObject = JSONObject()
        .put("id", id).put("title", title).put("updated", updated).put("model", model)

    private fun toJson(it: ChatItem): JSONObject = when (it) {
        is ChatItem.User -> JSONObject().put("t", "user").put("text", it.text)
        is ChatItem.ToolResult -> JSONObject().put("t", "tool").put("id", it.callId).put("name", it.name).put("content", it.content)
        is ChatItem.Assistant -> JSONObject().put("t", "assistant").put("content", it.content).put("note", it.note)
            .put("inProgress", it.inProgress)
            .put("answered", JSONArray(it.answered.toList()))
            .put("calls", JSONArray(it.toolCalls.map { c -> JSONObject().put("name", c.name).put("arguments", c.arguments).put("id", c.id) }))
            .put("cost", it.cost?.let { c ->
                JSONObject().put("ttft", c.ttftMs).put("cached", c.promptCached).put("new", c.promptNew)
                    .put("ptps", c.promptTps).put("gen", c.genTokens).put("gtps", c.genTps)
            })
    }

    private fun fromJson(o: JSONObject): ChatItem = when (o.getString("t")) {
        "user" -> ChatItem.User(o.getString("text"))
        "tool" -> ChatItem.ToolResult(o.getString("id"), o.getString("name"), o.getString("content"))
        "assistant" -> ChatItem.Assistant(
            content = o.getString("content"),
            toolCalls = optionalArray(o, "calls")?.let { a ->
                (0 until a.length()).map { i -> a.getJSONObject(i).let { c -> ToolCall(c.getString("name"), c.getString("arguments"), c.getString("id")) } }
            }.orEmpty(),
            cost = (if (!o.has("cost") || o.isNull("cost")) null else o.getJSONObject("cost"))?.let { c ->
                Cost(c.getDouble("ttft"), c.getInt("cached"), c.getInt("new"), c.getDouble("ptps"), c.getInt("gen"), c.getDouble("gtps"))
            },
            note = if (o.optBoolean("inProgress")) "Ответ прерван при закрытии процесса. Можно повторить запрос."
                else o.optString("note").takeIf { it.isNotEmpty() && it != "null" },
            answered = optionalArray(o, "answered")?.let { a -> (0 until a.length()).map { a.getString(it) }.toSet() }.orEmpty(),
        )
        else -> throw JSONException("Unsupported chat item type: ${o.optString("t")}")
    }

    private fun optionalArray(o: JSONObject, key: String): JSONArray? =
        if (!o.has(key) || o.isNull(key)) null else o.getJSONArray(key)
}
