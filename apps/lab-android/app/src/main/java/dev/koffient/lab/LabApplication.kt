package dev.koffient.lab

import android.app.Application
import android.app.ActivityManager
import android.content.ComponentCallbacks2
import android.util.Log

open class LabApplication : Application() {
    // The UI creates this while visible. A service holds the same session until its operation finishes.
    private val sessionDelegate = lazy { createSession() }
    val session by sessionDelegate

    protected open fun createSession(): ChatSession = ChatSession(this)

    override fun onTrimMemory(level: Int) {
        super.onTrimMemory(level)
        if (sessionDelegate.isInitialized() && (level == ComponentCallbacks2.TRIM_MEMORY_RUNNING_LOW ||
                level == ComponentCallbacks2.TRIM_MEMORY_RUNNING_CRITICAL || level >= ComponentCallbacks2.TRIM_MEMORY_MODERATE)) {
            val memory = ActivityManager.MemoryInfo()
            getSystemService(ActivityManager::class.java).getMemoryInfo(memory)
            Log.i("koffient-session", "trim level=$level available=${memory.availMem / 1024} KiB low=${memory.lowMemory}")
            // A vendor can send a stale/high trim level while the Activity is visible. Verify current
            // system pressure before interrupting user-requested work; background idle release is unconditional.
            session.onMemoryPressure(critical = memory.lowMemory &&
                (level == ComponentCallbacks2.TRIM_MEMORY_RUNNING_CRITICAL || level >= ComponentCallbacks2.TRIM_MEMORY_COMPLETE))
        }
    }

    override fun onLowMemory() {
        super.onLowMemory()
        if (sessionDelegate.isInitialized()) session.onMemoryPressure()
    }
}
