package dev.koffient.lab.ui

import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.imePadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.outlined.ArrowBack
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.material3.TopAppBar
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.unit.dp
import dev.koffient.lab.ChatSession
import dev.koffient.lab.Defaults
import org.json.JSONArray

@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun PromptScreen(vm: ChatSession, onBack: () -> Unit) {
    var system by rememberSaveable { mutableStateOf(vm.settings.systemPrompt) }
    var tools by rememberSaveable { mutableStateOf(vm.settings.toolsJson.ifBlank { vm.defaultTools() }) }
    val toolsError = remember(tools) {
        if (tools.isBlank()) null else try { JSONArray(tools); null } catch (e: Exception) { "Не JSON-массив: ${e.message}" }
    }
    Scaffold(
        topBar = {
            TopAppBar(
                title = { Text("Промпт и функции") },
                navigationIcon = { IconButton(onClick = onBack) { Icon(Icons.AutoMirrored.Outlined.ArrowBack, "Назад") } },
                actions = {
                    TextButton(
                        onClick = {
                            vm.applySettings(vm.settings.copy(systemPrompt = system.trim().ifEmpty { Defaults.SYSTEM_PROMPT },
                                toolsJson = when { tools.isBlank() -> "[]"; tools.trim() == vm.defaultTools().trim() -> ""; else -> tools }))
                            onBack()
                        },
                        enabled = toolsError == null && !vm.busy,
                    ) { Text("Сохранить") }
                },
            )
        },
    ) { pad ->
        Column(
            Modifier.fillMaxSize().padding(pad).imePadding().verticalScroll(rememberScrollState()).padding(16.dp),
            verticalArrangement = Arrangement.spacedBy(16.dp),
        ) {
            OutlinedTextField(system, { system = it }, label = { Text("Системный промпт") }, minLines = 3, modifier = Modifier.fillMaxWidth())
            Text("К промпту добавляется сегодняшняя дата. Пустой список функций — модель отвечает только текстом.",
                style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
            OutlinedTextField(
                tools, { tools = it }, label = { Text("Функции (OpenAI tools, JSON)") },
                textStyle = Mono, isError = toolsError != null,
                supportingText = { Text(toolsError ?: "По умолчанию — шесть функций из замеров") },
                modifier = Modifier.fillMaxWidth(),
            )
            TextButton(onClick = { system = Defaults.SYSTEM_PROMPT; tools = vm.defaultTools() }) { Text("Вернуть по умолчанию") }
        }
    }
}
