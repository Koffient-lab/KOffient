package dev.koffient.lab.ui

import androidx.activity.compose.BackHandler
import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.imePadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.layout.widthIn
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.itemsIndexed
import androidx.compose.foundation.lazy.rememberLazyListState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.selection.SelectionContainer
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.outlined.Reply
import androidx.compose.material.icons.outlined.ArrowUpward
import androidx.compose.material.icons.outlined.DeleteOutline
import androidx.compose.material.icons.outlined.EditNote
import androidx.compose.material.icons.outlined.Forum
import androidx.compose.runtime.CompositionLocalProvider
import androidx.compose.ui.platform.LocalLayoutDirection
import androidx.compose.ui.unit.LayoutDirection
import androidx.compose.material3.DrawerValue
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.ModalDrawerSheet
import androidx.compose.material3.ModalNavigationDrawer
import androidx.compose.material3.NavigationDrawerItem
import androidx.compose.material3.rememberDrawerState
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.snapshotFlow
import androidx.compose.foundation.lazy.items
import kotlinx.coroutines.launch
import androidx.compose.material.icons.outlined.Functions
import androidx.compose.material.icons.outlined.Stop
import androidx.compose.material.icons.outlined.Tune
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.CenterAlignedTopAppBar
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.FilledIconButton
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Scaffold
import androidx.compose.material3.SnackbarHost
import androidx.compose.material3.SnackbarHostState
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.material3.TextField
import androidx.compose.material3.TextFieldDefaults
import androidx.compose.material3.TopAppBar
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.saveable.rememberSaveableStateHolder
import androidx.compose.runtime.saveable.listSaver
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import dev.koffient.lab.ChatItem
import dev.koffient.lab.ChatSession
import dev.koffient.lab.Cost
import dev.koffient.lab.Status
import dev.koffient.lab.ToolCall
import java.util.Locale

@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun ChatScreen(vm: ChatSession, onSettings: () -> Unit) {
    val snackbar = remember { SnackbarHostState() }
    val composerStates = rememberSaveableStateHolder()
    var draftKeys by rememberSaveable { mutableStateOf(emptyList<String>()) }
    val draftKey = vm.currentId ?: "new-chat"
    LaunchedEffect(draftKey, vm.chats.size, vm.busy) {
        // Wait for history restoration before pruning. Keep a bounded set across chat switches;
        // a draft must neither appear in another conversation nor be lost on Activity recreation.
        if (!vm.busy) {
            val existing = vm.chats.mapTo(hashSetOf()) { it.id }
            val keep = (draftKeys.filter { it != draftKey && (it == "new-chat" || it in existing) } + draftKey).takeLast(8)
            draftKeys.filterNot { it in keep }.forEach(composerStates::removeState)
            draftKeys = keep
        }
    }
    LaunchedEffect(vm.error) {
        vm.error?.let { snackbar.showSnackbar(it); vm.error = null }
    }
    var replyTo by rememberSaveable(stateSaver = listSaver<ToolCall?, String>(
        save = { call -> call?.let { listOf(it.name, it.arguments, it.id) }.orEmpty() },
        restore = { fields -> if (fields.size == 3) ToolCall(fields[0], fields[1], fields[2]) else null },
    )) { mutableStateOf<ToolCall?>(null) }
    val drawer = rememberDrawerState(DrawerValue.Closed)
    val scope = rememberCoroutineScope()
    BackHandler(enabled = drawer.isOpen) { scope.launch { drawer.close() } }

    // The chat list slides in from the right: the drawer is laid out right-to-left, its content left-to-right.
    CompositionLocalProvider(LocalLayoutDirection provides LayoutDirection.Rtl) {
    ModalNavigationDrawer(
        drawerState = drawer,
        drawerContent = {
            CompositionLocalProvider(LocalLayoutDirection provides LayoutDirection.Ltr) {
                ChatsDrawer(
                    vm,
                    onNew = { if (!vm.busy) { vm.newChat(); scope.launch { drawer.close() } } },
                    onOpen = { if (!vm.busy) { vm.openChat(it); scope.launch { drawer.close() } } },
                )
            }
        },
    ) {
    CompositionLocalProvider(LocalLayoutDirection provides LayoutDirection.Ltr) {
    Scaffold(
        topBar = {
            TopAppBar(
                title = { Text(vm.loaded?.title ?: "Koffient", maxLines = 1, overflow = TextOverflow.Ellipsis,
                    style = MaterialTheme.typography.titleMedium) },
                actions = {
                    IconButton(onClick = vm::newChat, enabled = !vm.busy && vm.items.isNotEmpty()) {
                        Icon(Icons.Outlined.EditNote, contentDescription = "Новый чат")
                    }
                    IconButton(onClick = onSettings) { Icon(Icons.Outlined.Tune, contentDescription = "Настройки") }
                    IconButton(onClick = { scope.launch { drawer.open() } }) {
                        Icon(Icons.Outlined.Forum, contentDescription = "Чаты")
                    }
                },
            )
        },
        snackbarHost = { SnackbarHost(snackbar) },
    ) { pad ->
        Column(Modifier.fillMaxSize().padding(pad).imePadding()) {
            when (val s = vm.status) {
                is Status.Loading -> Column(Modifier.fillMaxWidth().padding(horizontal = 16.dp, vertical = 8.dp)) {
                    Text("Загружаю ${s.title}", style = MaterialTheme.typography.bodySmall)
                    LinearProgressIndicator(Modifier.fillMaxWidth().padding(top = 6.dp))
                }
                is Status.Warming -> Warming(s)
                Status.Releasing -> Column(Modifier.fillMaxWidth().padding(horizontal = 16.dp, vertical = 8.dp)) {
                    Text("Сохраняю состояние и освобождаю память", style = MaterialTheme.typography.bodySmall)
                    LinearProgressIndicator(Modifier.fillMaxWidth().padding(top = 6.dp))
                }
                else -> {}
            }
            if (vm.loaded == null && !vm.busy && vm.models.isNotEmpty()) {
                Row(Modifier.fillMaxWidth().padding(horizontal = 16.dp), verticalAlignment = Alignment.CenterVertically) {
                    Text(if (vm.memoryReleased) "Модель выгружена для освобождения памяти" else "Модель не загружена",
                        style = MaterialTheme.typography.bodySmall, modifier = Modifier.weight(1f))
                    TextButton(onClick = { vm.applySettings(vm.settings) }) { Text("Загрузить") }
                }
            }
            Box(Modifier.weight(1f).fillMaxWidth()) {
                when {
                    vm.status is Status.NoModels -> NoModels(vm.adbPath)
                    vm.items.isEmpty() -> EmptyChat()
                    else -> Messages(vm, onReply = { replyTo = it })
                }
            }
            composerStates.SaveableStateProvider(draftKey) {
                Composer(
                    enabled = vm.models.isNotEmpty(),
                    canSend = !vm.busy && vm.loaded != null,
                    answering = vm.computing,
                    onSend = vm::send,
                    onStop = vm::stop,
                )
            }
        }
    }
    }
    }
    }

    replyTo?.let { call ->
        ToolReplyDialog(call, canSend = !vm.busy && vm.loaded != null && vm.canAnswerTool(call), onDismiss = { replyTo = null },
            onSend = { if (vm.answerTool(call, it)) replyTo = null })
    }
}

@Composable
private fun Messages(vm: ChatSession, onReply: (ToolCall) -> Unit) {
    val state = rememberLazyListState()
    val last = vm.items.lastOrNull()
    // Follow the answer only while the reader is at the bottom; scrolling up to read stops following,
    // scrolling back down (or sending a new message) resumes it.
    var follow by remember { mutableStateOf(true) }
    LaunchedEffect(state) {
        snapshotFlow { state.isScrollInProgress to state.canScrollForward }.collect { (scrolling, canForward) ->
            if (scrolling) follow = !canForward
        }
    }
    LaunchedEffect(vm.items.size) {
        follow = true
        if (vm.items.isNotEmpty()) state.scrollToItem(vm.items.lastIndex + 1)
    }
    LaunchedEffect((last as? ChatItem.Assistant)?.content?.length, vm.status) {
        if (follow && vm.items.isNotEmpty()) state.scrollToItem(vm.items.lastIndex + 1)  // no animation per update
    }
    LazyColumn(
        state = state,
        contentPadding = PaddingValues(start = 16.dp, end = 16.dp, top = 8.dp, bottom = 16.dp),
        verticalArrangement = Arrangement.spacedBy(24.dp),
        modifier = Modifier.fillMaxSize(),
    ) {
        itemsIndexed(vm.items) { i, item ->
            when (item) {
                is ChatItem.User -> UserBubble(item.text)
                is ChatItem.ToolResult -> ToolResultRow(item)
                is ChatItem.Assistant -> AssistantBlock(
                    item,
                    live = i == vm.items.lastIndex && vm.busy,
                    status = vm.status,
                    canReply = !vm.busy && vm.loaded != null && item.toolCalls.any(vm::canAnswerTool),
                    onReply = onReply,
                )
            }
        }
        item { Spacer(Modifier.size(1.dp)) }
    }
}

@Composable
private fun Warming(s: Status.Warming) {
    Column(Modifier.fillMaxWidth().padding(horizontal = 16.dp, vertical = 8.dp), verticalArrangement = Arrangement.spacedBy(6.dp)) {
        val small = MaterialTheme.typography.bodySmall
        val muted = MaterialTheme.colorScheme.onSurfaceVariant
        Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.SpaceBetween) {
            Text(if (s.total > 0) "Готовлю промпт и функции · ${s.done} из ${s.total}" else "Готовлю промпт и функции", style = small, color = muted)
            s.etaSec?.let { Text("≈ $it с", style = small, color = muted) }
        }
        if (s.total > 0) LinearProgressIndicator(progress = { s.done.toFloat() / s.total }, modifier = Modifier.fillMaxWidth())
        else LinearProgressIndicator(Modifier.fillMaxWidth())
    }
}

@Composable
private fun ChatsDrawer(vm: ChatSession, onNew: () -> Unit, onOpen: (String) -> Unit) {
    ModalDrawerSheet {
        Text("Чаты", style = MaterialTheme.typography.titleSmall, color = MaterialTheme.colorScheme.onSurfaceVariant,
            modifier = Modifier.padding(start = 28.dp, top = 20.dp, bottom = 12.dp))
        if (vm.busy) Text("Дождитесь завершения операции или остановите её, чтобы переключить чат.",
            style = MaterialTheme.typography.bodySmall, modifier = Modifier.padding(horizontal = 28.dp, vertical = 8.dp))
        NavigationDrawerItem(
            label = { Text("Новый чат") },
            icon = { Icon(Icons.Outlined.EditNote, null) },
            selected = false,
            onClick = onNew,
            modifier = Modifier.padding(horizontal = 12.dp),
        )
        HorizontalDivider(Modifier.padding(horizontal = 28.dp, vertical = 8.dp))
        LazyColumn(Modifier.fillMaxWidth()) {
            items(vm.chats, key = { it.id }) { c ->
                NavigationDrawerItem(
                    label = {
                        Column {
                            Text(c.title, maxLines = 1, overflow = TextOverflow.Ellipsis)
                            Text(listOf(c.model, whenText(c.updated)).filter { it.isNotEmpty() }.joinToString(" · "),
                                style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
                        }
                    },
                    selected = c.id == vm.currentId,
                    onClick = { onOpen(c.id) },
                    badge = {
                        IconButton(onClick = { vm.deleteChat(c.id) }, enabled = !vm.busy) {
                            Icon(Icons.Outlined.DeleteOutline, contentDescription = "Удалить чат")
                        }
                    },
                    modifier = Modifier.padding(horizontal = 12.dp),
                )
            }
        }
    }
}

private fun whenText(t: Long): String {
    val ru = Locale.forLanguageTag("ru")
    val d = java.time.Instant.ofEpochMilli(t).atZone(java.time.ZoneId.systemDefault())
    val today = java.time.LocalDate.now()
    return if (d.toLocalDate() == today) java.time.format.DateTimeFormatter.ofPattern("HH:mm", ru).format(d)
    else java.time.format.DateTimeFormatter.ofPattern("d MMM", ru).format(d)
}

@Composable
private fun UserBubble(text: String) {
    Box(Modifier.fillMaxWidth(), contentAlignment = Alignment.CenterEnd) {
        Surface(
            color = MaterialTheme.colorScheme.surfaceContainerHigh,
            shape = RoundedCornerShape(20.dp, 20.dp, 4.dp, 20.dp),
            modifier = Modifier.widthIn(max = 300.dp),
        ) {
            SelectionContainer {
                Text(text, style = MaterialTheme.typography.bodyLarge, modifier = Modifier.padding(horizontal = 16.dp, vertical = 10.dp))
            }
        }
    }
}

@Composable
private fun AssistantBlock(a: ChatItem.Assistant, live: Boolean, status: Status, canReply: Boolean, onReply: (ToolCall) -> Unit) {
    Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
        // Short reads (a new question after a cached prefix) take under a second: no progress bar for them.
        if (live && status is Status.Reading && status.total >= 200) Reading(status)
        if (live && status is Status.Reading && status.total < 200 && a.content.isEmpty()) {
            Text("Готовлю ответ…", style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
        }
        if (a.content.isNotEmpty()) {
            SelectionContainer { Text(markdown(a.content, MaterialTheme.colorScheme.surfaceContainerHigh), style = MaterialTheme.typography.bodyLarge) }
        }
        a.toolCalls.forEach { call ->
            ToolCard(call, answered = call.id in a.answered, canReply = canReply && !live, onReply = { onReply(call) })
        }
        a.note?.let {
            val isError = it.startsWith("Ошибка")
            Text(it, style = MaterialTheme.typography.bodySmall,
                color = if (isError) MaterialTheme.colorScheme.error else MaterialTheme.colorScheme.onSurfaceVariant)
        }
        a.cost?.let { Text(costLine(it), style = Mono, color = MaterialTheme.colorScheme.onSurfaceVariant) }
    }
}

@Composable
private fun Reading(s: Status.Reading) {
    Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
        val small = MaterialTheme.typography.bodySmall
        val muted = MaterialTheme.colorScheme.onSurfaceVariant
        Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.SpaceBetween) {
            Text(if (s.total > 0) "Читаю промпт · ${s.done} из ${s.total}" else "Читаю промпт", style = small, color = muted)
            s.etaSec?.let { Text("≈ $it с", style = small, color = muted) }
        }
        if (s.total > 0) {
            LinearProgressIndicator(progress = { s.done.toFloat() / s.total }, modifier = Modifier.fillMaxWidth())
        } else {
            LinearProgressIndicator(Modifier.fillMaxWidth())
        }
        if (s.total > 300) Text("Подготавливаю контекст; время зависит от его длины и нагрузки телефона", style = small, color = muted)
    }
}

@Composable
private fun ToolCard(call: ToolCall, answered: Boolean, canReply: Boolean, onReply: () -> Unit) {
    Surface(
        shape = RoundedCornerShape(16.dp),
        border = BorderStroke(1.dp, MaterialTheme.colorScheme.outlineVariant),
        color = Color.Transparent,
        modifier = Modifier.fillMaxWidth(),
    ) {
        Column(Modifier.padding(start = 14.dp, end = 8.dp, top = 12.dp, bottom = 4.dp)) {
            Row(verticalAlignment = Alignment.CenterVertically) {
                Icon(Icons.Outlined.Functions, null, tint = MaterialTheme.colorScheme.primary, modifier = Modifier.size(20.dp))
                Spacer(Modifier.width(8.dp))
                Text(call.name, style = Mono.copy(fontSize = MaterialTheme.typography.titleSmall.fontSize))
            }
            SelectionContainer {
                Text(prettyArgs(call.arguments), style = Mono.copy(lineHeight = MaterialTheme.typography.bodyMedium.lineHeight),
                    color = MaterialTheme.colorScheme.onSurfaceVariant, modifier = Modifier.padding(start = 28.dp, top = 6.dp))
            }
            Row(Modifier.fillMaxWidth().padding(start = 28.dp), verticalAlignment = Alignment.CenterVertically) {
                Text(if (answered) "ответ передан" else "не выполнено", style = MaterialTheme.typography.labelMedium,
                    color = MaterialTheme.colorScheme.onSurfaceVariant, modifier = Modifier.weight(1f))
                if (!answered) TextButton(onClick = onReply, enabled = canReply) { Text("Ответить за функцию") }
                else Spacer(Modifier.size(40.dp))
            }
        }
    }
}

@Composable
private fun ToolResultRow(r: ChatItem.ToolResult) {
    Row(verticalAlignment = Alignment.Top) {
        Icon(Icons.AutoMirrored.Outlined.Reply, null, tint = MaterialTheme.colorScheme.onSurfaceVariant, modifier = Modifier.size(18.dp))
        Spacer(Modifier.width(8.dp))
        Text("${r.name} → ${r.content}", style = Mono, color = MaterialTheme.colorScheme.onSurfaceVariant)
    }
}

@Composable
private fun Composer(enabled: Boolean, canSend: Boolean, answering: Boolean, onSend: (String) -> Boolean, onStop: () -> Unit) {
    var text by rememberSaveable { mutableStateOf("") }
    Row(Modifier.fillMaxWidth().padding(start = 12.dp, end = 12.dp, top = 8.dp, bottom = 10.dp), verticalAlignment = Alignment.CenterVertically) {
        TextField(
            value = text,
            onValueChange = { text = it },
            placeholder = { Text("Сообщение") },
            enabled = enabled,
            maxLines = 5,
            shape = RoundedCornerShape(28.dp),
            colors = TextFieldDefaults.colors(
                focusedIndicatorColor = Color.Transparent, unfocusedIndicatorColor = Color.Transparent,
                disabledIndicatorColor = Color.Transparent,
                focusedContainerColor = MaterialTheme.colorScheme.surfaceContainerHigh,
                unfocusedContainerColor = MaterialTheme.colorScheme.surfaceContainerHigh,
                disabledContainerColor = MaterialTheme.colorScheme.surfaceContainerHigh,
            ),
            trailingIcon = {
                if (answering) {
                    FilledIconButton(onClick = onStop) { Icon(Icons.Outlined.Stop, contentDescription = "Остановить") }
                } else {
                    FilledIconButton(onClick = { if (onSend(text)) text = "" }, enabled = enabled && canSend && text.isNotBlank()) {
                        Icon(Icons.Outlined.ArrowUpward, contentDescription = "Отправить")
                    }
                }
            },
            modifier = Modifier.fillMaxWidth(),
        )
    }
}

@Composable
private fun EmptyChat() {
    Box(Modifier.fillMaxSize().padding(32.dp), contentAlignment = Alignment.Center) {
        Text("Модель отвечает на этом телефоне, без сети. Задайте вопрос.",
            style = MaterialTheme.typography.bodyLarge, color = MaterialTheme.colorScheme.onSurfaceVariant)
    }
}

@Composable
private fun NoModels(adbPath: String) {
    Column(Modifier.fillMaxSize().padding(24.dp), verticalArrangement = Arrangement.Center) {
        Text("Моделей нет", style = MaterialTheme.typography.titleLarge)
        Spacer(Modifier.size(8.dp))
        Text("Положите модель KOFF или GGUF в папку приложения с компьютера:", style = MaterialTheme.typography.bodyMedium,
            color = MaterialTheme.colorScheme.onSurfaceVariant)
        Spacer(Modifier.size(12.dp))
        SelectionContainer { Text("adb push model.gguf $adbPath/", style = Mono) }
        Spacer(Modifier.size(12.dp))
        Text("Затем откройте настройки — список обновится.", style = MaterialTheme.typography.bodyMedium,
            color = MaterialTheme.colorScheme.onSurfaceVariant)
    }
}

@Composable
private fun ToolReplyDialog(call: ToolCall, canSend: Boolean, onDismiss: () -> Unit, onSend: (String) -> Unit) {
    var text by rememberSaveable(call.id, call.name, call.arguments) { mutableStateOf("") }
    AlertDialog(
        onDismissRequest = onDismiss,
        title = { Text("Результат ${call.name}") },
        text = {
            OutlinedTextField(text, { text = it }, placeholder = { Text("{\"temperature\": 7, \"rain\": true}") },
                textStyle = Mono.copy(fontSize = MaterialTheme.typography.bodyMedium.fontSize), minLines = 3, modifier = Modifier.fillMaxWidth())
        },
        confirmButton = { TextButton(onClick = { onSend(text) }, enabled = canSend && text.isNotBlank()) { Text("Отправить") } },
        dismissButton = { TextButton(onClick = onDismiss) { Text("Отмена") } },
    )
}

private fun prettyArgs(json: String): String = try {
    val o = org.json.JSONObject(json)
    o.keys().asSequence().joinToString(", ") { k -> "$k: ${org.json.JSONObject.wrap(o.get(k)).let { v -> if (v is String) "\"$v\"" else v?.toString() ?: "null" }}" }
} catch (_: Exception) { json }

private fun costLine(c: Cost): String {
    val ru = Locale.forLanguageTag("ru")
    val s = c.ttftMs / 1000
    val ttft = String.format(ru, if (s < 10) "%.2f с" else "%.1f с", s)
    return if (c.genTokens > 1) "$ttft · ${String.format(ru, "%.1f", c.genTps)} ток/с" else ttft
}
