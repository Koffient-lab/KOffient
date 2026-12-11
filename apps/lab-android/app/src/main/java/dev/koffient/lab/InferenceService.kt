package dev.koffient.lab

import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.app.Service
import android.content.Context
import android.content.Intent
import android.content.pm.ServiceInfo
import android.os.Build
import android.os.IBinder
import android.os.PowerManager
import androidx.core.content.ContextCompat

/** Protects a user-requested computation, including model load and prompt warmup, until it finishes. */
class InferenceService : Service() {
    private var wakeLock: PowerManager.WakeLock? = null
    private var operationId = -1L
    private var lastStartId = 0
    private val session get() = (application as LabApplication).session

    override fun onBind(intent: Intent?): IBinder? = null

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        lastStartId = startId
        if (intent?.action == ACTION_STOP) {
            session.stop()
            // Keep the service/lock until JNI has actually returned.
            if (!session.busy) finish()
            return START_NOT_STICKY
        }
        val requestedId = intent?.getLongExtra(EXTRA_ID, -1) ?: -1
        if (!session.acceptsOperation(requestedId)) {
            // A delayed intent may arrive while the session is busy with a different request or fallback unload.
            // Only keep this service alive if it already protects an operation; session.busy is not ownership.
            if (operationId < 0 || !session.busy) finish()
            return START_NOT_STICKY
        }
        operationId = requestedId
        try {
            val manager = getSystemService(NotificationManager::class.java)
            manager.createNotificationChannel(NotificationChannel(CHANNEL, "Ответы модели", NotificationManager.IMPORTANCE_LOW))
            val open = PendingIntent.getActivity(this, 0, Intent(this, MainActivity::class.java)
                .addFlags(Intent.FLAG_ACTIVITY_SINGLE_TOP or Intent.FLAG_ACTIVITY_CLEAR_TOP), PendingIntent.FLAG_IMMUTABLE)
            val stop = PendingIntent.getService(this, 1, Intent(this, InferenceService::class.java).setAction(ACTION_STOP),
                PendingIntent.FLAG_IMMUTABLE)
            val notification = Notification.Builder(this, CHANNEL)
                .setSmallIcon(android.R.drawable.ic_dialog_info)
                .setContentTitle("Koffient · модель работает")
                .setContentText("Локальная обработка. Нажмите, чтобы открыть чат")
                .setContentIntent(open)
                .setOngoing(true)
                .setOnlyAlertOnce(true)
                .addAction(Notification.Action.Builder(null, "Остановить", stop).build())
                .build()
            if (Build.VERSION.SDK_INT >= 34) {
                startForeground(NOTIFICATION_ID, notification, ServiceInfo.FOREGROUND_SERVICE_TYPE_SPECIAL_USE)
            } else {
                startForeground(NOTIFICATION_ID, notification)
            }
            if (wakeLock?.isHeld != true) {
                wakeLock = getSystemService(PowerManager::class.java)
                    .newWakeLock(PowerManager.PARTIAL_WAKE_LOCK, "koffient:inference")
                    .apply { acquire(16 * 60 * 1000L) } // JNI bounds each operation to 15 minutes.
            }
            session.runPending(operationId, ::finish)
        } catch (e: Exception) {
            session.serviceFailed(operationId, "Фоновая обработка: ${e.message}")
            finish()
        }
        // After process death the saved chat is restored by the UI; never replay a request silently.
        return START_NOT_STICKY
    }

    private fun finish() {
        releaseWakeLock()
        stopForeground(STOP_FOREGROUND_REMOVE)
        stopSelf(lastStartId)
        operationId = -1
    }

    private fun releaseWakeLock() {
        wakeLock?.let { if (it.isHeld) it.release() }
        wakeLock = null
    }

    override fun onDestroy() {
        if (operationId >= 0) session.serviceFailed(operationId, "Фоновая обработка прервана системой")
        releaseWakeLock()
        super.onDestroy()
    }

    companion object {
        private const val CHANNEL = "inference"
        private const val NOTIFICATION_ID = 1
        private const val ACTION_STOP = "dev.koffient.lab.STOP"
        private const val EXTRA_ID = "operation"

        fun start(context: Context, operationId: Long) {
            ContextCompat.startForegroundService(context, Intent(context, InferenceService::class.java).putExtra(EXTRA_ID, operationId))
        }
    }
}
