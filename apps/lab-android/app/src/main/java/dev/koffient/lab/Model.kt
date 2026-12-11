package dev.koffient.lab

import java.io.File
import java.time.LocalDate
import java.time.format.DateTimeFormatter
import java.util.Locale

data class ModelFile(val file: File) {
    val path: String get() = file.absolutePath
    val sizeMb: Long get() = file.length() / 1_000_000

    /** "Granite-4.0-1B" / "Qwen3-0.6B" for the MVP files, the file name otherwise. */
    val title: String
        get() {
            val n = file.name.lowercase(Locale.ROOT)
            return when {
                n.startsWith("granite-4.0-1b") -> "Granite-4.0-1B"
                n.startsWith("qwen3-0.6b") -> "Qwen3-0.6B"
                else -> file.nameWithoutExtension
            }
        }

    /** Weight type from the recipe in the file name: Q4_0, Q4_K_M, ... */
    val quant: String
        get() = Regex("(?i)(q\\d_k_[sml]|q\\d_k|q\\d_\\d|iq\\d_\\w+|bf16|f16)").find(file.nameWithoutExtension)
            ?.value?.uppercase(Locale.ROOT) ?: ""
}

data class ToolCall(val name: String, val arguments: String, val id: String)

data class Cost(
    val ttftMs: Double,
    val promptCached: Int,
    val promptNew: Int,
    val promptTps: Double,
    val genTokens: Int,
    val genTps: Double,
)

sealed interface ChatItem {
    data class User(val text: String) : ChatItem
    data class Assistant(
        val content: String = "",
        val toolCalls: List<ToolCall> = emptyList(),
        val cost: Cost? = null,
        val note: String? = null,  // "остановлено", errors
        val answered: Set<String> = emptySet(),  // tool call ids that got a manual result
        val inProgress: Boolean = false, // persisted so process death is visible on the next launch
    ) : ChatItem
    data class ToolResult(val callId: String, val name: String, val content: String) : ChatItem
}

sealed interface Status {
    data object Idle : Status
    data object NoModels : Status
    data class Loading(val title: String) : Status
    data object Releasing : Status
    /** Computing the fixed prompt prefix after a load: the user may type, sending waits. */
    data class Warming(val done: Int, val total: Int, val etaSec: Int?) : Status
    data class Reading(val done: Int, val total: Int, val etaSec: Int?) : Status
    data object Generating : Status
}

data class Settings(
    val modelPath: String? = null,
    val kvQ8: Boolean = true,
    val nCtx: Int = 4096,
    val systemPrompt: String = Defaults.SYSTEM_PROMPT,
    val toolsJson: String = "",
)

object Defaults {
    /** Same instruction as the measurement prompt, without the inline function list (tools go to the template). */
    const val SYSTEM_PROMPT =
        "You are an assistant inside a mobile app. Call a function only when it is needed; otherwise answer in plain text."

    fun systemWithDate(prompt: String): String {
        val today = LocalDate.now().format(DateTimeFormatter.ofPattern("EEEE, d MMMM yyyy", Locale.ENGLISH))
        return "$prompt\n\nToday is $today."
    }

    /** Upper bound of one answer; the bridge also caps it by what is left of n_ctx. */
    const val MAX_TOKENS = 2048
}
