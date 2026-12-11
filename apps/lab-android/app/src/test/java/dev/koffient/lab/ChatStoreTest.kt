package dev.koffient.lab

import android.app.Application
import org.json.JSONArray
import org.json.JSONObject
import org.junit.Assert.*
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.annotation.Config
import java.io.File
import java.io.IOException

@RunWith(RobolectricTestRunner::class)
@Config(sdk = [32], application = Application::class)
class ChatStoreTest {
    @get:Rule val folder = TemporaryFolder()

    private val source get() = File(folder.root, "chats/chat.json")
    private val sidecar get() = File(folder.root, "chats/metadata/chat.json")

    @Test fun `legacy histories receive small metadata sidecars without changing their content`() {
        val original = legacyChat(title = "Legacy", text = "Long answer. ".repeat(10_000))
        source.parentFile!!.mkdirs()
        source.writeText(original)
        val store = ChatStore(folder.root)

        assertEquals("Legacy", store.list().single().title)
        assertEquals(original, source.readText())
        assertTrue(sidecar.isFile)
        assertTrue(sidecar.length() < 1024)
        assertFalse(sidecar.readText().contains("Long answer"))
        assertEquals(store.list(), ChatStore(folder.root).list())
        assertEquals("Long answer. ".repeat(10_000), (store.load("chat").single() as ChatItem.Assistant).content)
    }

    @Test fun `an externally replaced source invalidates stale metadata`() {
        val store = ChatStore(folder.root)
        store.save(ChatMeta("chat", "Old", 1, "model"), listOf(ChatItem.User("old")))
        source.writeText(legacyChat(title = "New longer title", text = "new", updated = 2))

        assertEquals("New longer title", store.list().single().title)
        assertEquals(2L, JSONObject(sidecar.readText()).getJSONObject("meta").getLong("updated"))
        assertEquals("new", (store.load("chat").single() as ChatItem.Assistant).content)
    }

    @Test fun `corrupt metadata is reconstructed from the committed history`() {
        val store = ChatStore(folder.root)
        val meta = ChatMeta("chat", "Saved", 5, "model")
        store.save(meta, listOf(ChatItem.User("question")))
        sidecar.writeText("unfinished index")

        assertEquals(meta, ChatStore(folder.root).list().single())
        assertEquals("Saved", JSONObject(sidecar.readText()).getJSONObject("meta").getString("title"))
    }

    @Test fun `process death between history commit and metadata commit recovers new history`() {
        val store = ChatStore(folder.root)
        store.save(ChatMeta("chat", "Old", 1, "model"), listOf(ChatItem.User("old")))
        assertTrue(sidecar.delete()) // save invalidates this before committing a replacement history.
        source.writeText(legacyChat("Committed", "partial answer", updated = 3, inProgress = true))
        File(sidecar.parentFile, "chat.json.tmp").writeText("incomplete cache")
        File(source.parentFile, "chat.json.tmp").writeText("incomplete next checkpoint")

        val recovered = ChatStore(folder.root)
        assertEquals("Committed", recovered.list().single().title)
        val answer = recovered.load("chat").single() as ChatItem.Assistant
        assertEquals("partial answer", answer.content)
        assertTrue(answer.note!!.contains("прерван"))
        assertFalse(answer.inProgress)
        assertEquals("Committed", JSONObject(sidecar.readText()).getJSONObject("meta").getString("title"))
    }

    @Test fun `unwritable metadata does not fail a successfully committed conversation`() {
        val store = ChatStore(folder.root)
        File(folder.root, "chats/metadata").writeText("a file where the cache directory belongs")
        val meta = ChatMeta("chat", "Saved", 1, "model")

        store.save(meta, listOf(ChatItem.User("question")))

        assertEquals(meta, store.list().single())
        assertEquals(ChatItem.User("question"), store.load("chat").single())
    }

    @Test fun `failed checkpoint preserves the previous history and rebuilds its invalidated metadata`() {
        val store = ChatStore(folder.root)
        val old = ChatMeta("chat", "Previous", 1, "model")
        store.save(old, listOf(ChatItem.User("previous")))
        File(source.parentFile, "chat.json.tmp").mkdir()

        try {
            store.save(old.copy(title = "New", updated = 2), listOf(ChatItem.User("new")))
            fail("Expected checkpoint failure")
        } catch (_: IOException) { }

        assertEquals(old, store.list().single())
        assertEquals(ChatItem.User("previous"), store.load("chat").single())
    }

    @Test fun `delete removes source and cache and orphaned cache cannot resurrect a chat`() {
        val store = ChatStore(folder.root)
        store.save(ChatMeta("chat", "Saved", 1, "model"), listOf(ChatItem.User("question")))
        val cached = sidecar.readText()
        store.delete("chat")
        assertFalse(source.exists())
        assertFalse(sidecar.exists())
        sidecar.writeText(cached)
        assertTrue(store.list().isEmpty())
    }

    @Test fun `one damaged conversation does not hide other chats`() {
        val store = ChatStore(folder.root)
        store.save(ChatMeta("chat", "Saved", 1, "model"), listOf(ChatItem.User("question")))
        File(source.parentFile, "broken.json").writeText("invalid history")
        assertEquals(listOf("chat"), store.list().map { it.id })
    }

    @Test fun `missing file and valid empty history can be loaded as empty`() {
        val store = ChatStore(folder.root)
        assertTrue(store.load("missing").isEmpty())
        store.save(ChatMeta("chat", "Empty", 1, "model"), emptyList())
        assertTrue(store.load("chat").isEmpty())
        assertTrue(source.isFile)
    }

    @Test fun `malformed source is reported instead of restored empty and bytes remain unchanged`() {
        val store = ChatStore(folder.root)
        val damaged = """{"id":"chat","items":[{"t":"user","text":"only surviving text"}"""
        source.writeText(damaged)

        val error = loadFailure(store)

        assertTrue(error.message!!.contains("повреждён"))
        assertNotNull(error.cause)
        assertEquals(damaged, source.readText())
        assertFalse(sidecar.exists())
    }

    @Test fun `existing unreadable path is an error rather than a missing conversation`() {
        val store = ChatStore(folder.root)
        // A directory in place of a file gives a portable read failure, without OS-specific ACL changes.
        assertTrue(source.mkdir())
        val marker = File(source, "recoverable-history.txt").apply { writeText("keep this") }

        val error = loadFailure(store)

        assertTrue(error.message!!.contains("прочитать"))
        assertTrue(source.isDirectory)
        assertEquals("keep this", marker.readText())
    }

    @Test fun `unknown item type rejects the whole restore instead of dropping messages`() {
        val store = ChatStore(folder.root)
        val damaged = JSONObject(legacyChat("Saved", "surviving answer")).apply {
            getJSONArray("items").put(JSONObject().put("t", "future-message").put("text", "must not disappear"))
        }.toString()
        source.writeText(damaged)

        loadFailure(store)

        assertEquals(damaged, source.readText())
    }

    @Test fun `wrong chat identifier and malformed optional data fail without changing source`() {
        val store = ChatStore(folder.root)
        val wrongId = JSONObject(legacyChat("Saved", "answer")).put("id", "another-chat").toString()
        source.writeText(wrongId)
        assertTrue(loadFailure(store).message!!.contains("идентификатор"))
        assertEquals(wrongId, source.readText())

        val brokenCalls = JSONObject(legacyChat("Saved", "answer")).apply {
            getJSONArray("items").getJSONObject(0).put("calls", "invalid array")
        }.toString()
        source.writeText(brokenCalls)
        loadFailure(store)
        assertEquals(brokenCalls, source.readText())
    }

    private fun loadFailure(store: ChatStore): IOException {
        try {
            store.load("chat")
            fail("A damaged or unreadable existing history must not be reported as empty")
        } catch (e: IOException) {
            return e
        }
        throw AssertionError("Expected IOException")
    }

    private fun legacyChat(title: String, text: String, updated: Long = 1, inProgress: Boolean = false): String =
        JSONObject().put("id", "chat").put("title", title).put("updated", updated).put("model", "model")
            .put("items", JSONArray().put(JSONObject().put("t", "assistant").put("content", text)
                .put("inProgress", inProgress))).toString()
}
