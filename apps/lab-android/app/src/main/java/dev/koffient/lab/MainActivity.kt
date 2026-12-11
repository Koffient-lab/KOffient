package dev.koffient.lab

import android.os.Bundle
import android.Manifest
import android.content.pm.PackageManager
import android.os.Build
import androidx.activity.result.contract.ActivityResultContracts
import androidx.activity.ComponentActivity
import androidx.activity.compose.BackHandler
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.saveable.rememberSaveableStateHolder
import androidx.compose.runtime.setValue
import androidx.lifecycle.viewmodel.compose.viewModel
import dev.koffient.lab.ui.ChatScreen
import dev.koffient.lab.ui.LabTheme
import dev.koffient.lab.ui.PromptScreen
import dev.koffient.lab.ui.SettingsSheet

class MainActivity : ComponentActivity() {
    private val notificationPermission = registerForActivityResult(ActivityResultContracts.RequestPermission()) { }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        enableEdgeToEdge()
        val prefs = getSharedPreferences("lab", MODE_PRIVATE)
        if (Build.VERSION.SDK_INT >= 33 && checkSelfPermission(Manifest.permission.POST_NOTIFICATIONS) != PackageManager.PERMISSION_GRANTED
            && !prefs.getBoolean("notificationPermissionAsked", false)) {
            prefs.edit().putBoolean("notificationPermissionAsked", true).apply()
            notificationPermission.launch(Manifest.permission.POST_NOTIFICATIONS)
        }
        setContent {
            LabTheme {
                val vm: ChatViewModel = viewModel()
                val session = vm.session
                var sheet by rememberSaveable { mutableStateOf(false) }
                var prompt by rememberSaveable { mutableStateOf(false) }
                val savedScreens = rememberSaveableStateHolder()
                if (prompt) {
                    BackHandler { prompt = false }
                    PromptScreen(session, onBack = { prompt = false })
                } else {
                    savedScreens.SaveableStateProvider("chat") {
                        ChatScreen(session, onSettings = { sheet = true })
                    }
                    if (sheet) SettingsSheet(session, onDismiss = { sheet = false }, onPrompt = { sheet = false; prompt = true })
                }
            }
        }
    }

    override fun onStart() {
        super.onStart()
        (application as LabApplication).session.setForeground(true)
    }

    override fun onStop() {
        if (!isChangingConfigurations) (application as LabApplication).session.setForeground(false)
        super.onStop()
    }
}
