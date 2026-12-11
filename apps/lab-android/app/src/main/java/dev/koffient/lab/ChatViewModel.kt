package dev.koffient.lab

import android.app.Application
import androidx.lifecycle.AndroidViewModel

class ChatViewModel(app: Application) : AndroidViewModel(app) {
    val session = (app as LabApplication).session
}
