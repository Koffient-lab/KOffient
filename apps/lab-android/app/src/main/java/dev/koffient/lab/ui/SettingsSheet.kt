package dev.koffient.lab.ui

import android.content.Intent
import android.net.Uri
import android.provider.Settings
import androidx.compose.foundation.clickable
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.navigationBarsPadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.selection.selectable
import androidx.compose.foundation.selection.selectableGroup
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.outlined.KeyboardArrowRight
import androidx.compose.material3.Button
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.ModalBottomSheet
import androidx.compose.material3.RadioButton
import androidx.compose.material3.SegmentedButton
import androidx.compose.material3.SegmentedButtonDefaults
import androidx.compose.material3.SingleChoiceSegmentedButtonRow
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.material3.rememberModalBottomSheetState
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.unit.dp
import dev.koffient.lab.ChatSession

@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun SettingsSheet(vm: ChatSession, onDismiss: () -> Unit, onPrompt: () -> Unit) {
    val context = LocalContext.current
    LaunchedEffect(Unit) { vm.refreshModels() }
    var draftModelPath by rememberSaveable { mutableStateOf(vm.settings.modelPath ?: vm.loaded?.path) }
    var draftKvQ8 by rememberSaveable { mutableStateOf(vm.settings.kvQ8) }
    var draftContext by rememberSaveable { mutableStateOf(vm.settings.nCtx) }
    val draft = vm.settings.copy(modelPath = draftModelPath, kvQ8 = draftKvQ8, nCtx = draftContext)
    ModalBottomSheet(onDismissRequest = onDismiss, sheetState = rememberModalBottomSheetState(skipPartiallyExpanded = true)) {
        Column(Modifier.verticalScroll(rememberScrollState()).padding(horizontal = 24.dp).navigationBarsPadding(), verticalArrangement = Arrangement.spacedBy(20.dp)) {
            Column(Modifier.selectableGroup()) {
                Label("Модель")
                if (vm.models.isEmpty()) {
                    Text("Нет файлов в ${vm.adbPath}", style = MaterialTheme.typography.bodyMedium,
                        color = MaterialTheme.colorScheme.onSurfaceVariant)
                }
                vm.models.forEach { m ->
                    Row(
                        Modifier.fillMaxWidth().heightIn(min = 56.dp)
                            .selectable(selected = draft.modelPath == m.path, role = Role.RadioButton) { draftModelPath = m.path },
                        verticalAlignment = Alignment.CenterVertically,
                    ) {
                        RadioButton(selected = draft.modelPath == m.path, onClick = null)
                        Spacer(Modifier.size(16.dp))
                        Column {
                            Text(m.title, style = MaterialTheme.typography.bodyLarge)
                            Text(listOf(m.quant, m.file.extension.uppercase(), "${m.sizeMb} МБ").filter { it.isNotEmpty() }.joinToString(" · "),
                                style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
                        }
                    }
                }
            }
            Column {
                Label("Кэш внимания")
                Segments(listOf("f16", "K q8_0"), if (draft.kvQ8) 1 else 0) { draftKvQ8 = it == 1 }
            }
            Column {
                Label("Контекст")
                val sizes = listOf(2048, 4096, 8192)
                Segments(sizes.map { it.toString() }, sizes.indexOf(draft.nCtx).coerceAtLeast(0)) { draftContext = sizes[it] }
            }
            Row(
                Modifier.fillMaxWidth().heightIn(min = 48.dp).clickable(onClick = onPrompt),
                verticalAlignment = Alignment.CenterVertically,
            ) {
                Text("Системный промпт и функции", style = MaterialTheme.typography.bodyLarge, modifier = Modifier.weight(1f))
                Icon(Icons.AutoMirrored.Outlined.KeyboardArrowRight, null, tint = MaterialTheme.colorScheme.onSurfaceVariant)
            }
            Row(Modifier.fillMaxWidth().padding(bottom = 16.dp), horizontalArrangement = Arrangement.End) {
                Button(onClick = { vm.applySettings(draft); onDismiss() }, enabled = !vm.busy) { Text("Применить") }
            }
            Column(Modifier.padding(bottom = 16.dp), verticalArrangement = Arrangement.spacedBy(4.dp)) {
                Label("Работа при выключенном экране")
                Text("В настройках Android разрешите приложению работу в фоне в разделе «Батарея». На OnePlus это отдельный переключатель: без него система может приостановить ответ.",
                    style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
                TextButton(onClick = {
                    context.startActivity(Intent(Settings.ACTION_APPLICATION_DETAILS_SETTINGS,
                        Uri.parse("package:${context.packageName}")))
                }) { Text("Настройки приложения в Android") }
            }
        }
    }
}

@Composable
private fun Label(text: String) {
    Text(text, style = MaterialTheme.typography.titleSmall, color = MaterialTheme.colorScheme.onSurfaceVariant,
        modifier = Modifier.padding(bottom = 8.dp))
}

@OptIn(ExperimentalMaterial3Api::class)
@Composable
private fun Segments(labels: List<String>, selected: Int, onSelect: (Int) -> Unit) {
    SingleChoiceSegmentedButtonRow(Modifier.fillMaxWidth()) {
        labels.forEachIndexed { i, l ->
            SegmentedButton(selected = i == selected, onClick = { onSelect(i) },
                shape = SegmentedButtonDefaults.itemShape(i, labels.size)) { Text(l) }
        }
    }
}
