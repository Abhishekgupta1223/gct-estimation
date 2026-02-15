package com.gctestimation.accelrecorder

import android.content.Context
import android.content.SharedPreferences

/**
 * RecordingSettings — Persisted recording configuration.
 *
 * Stores per-mode durations, completion feedback toggles,
 * and theme preference in SharedPreferences.
 */
class RecordingSettings(context: Context) {

    private val prefs: SharedPreferences =
        context.getSharedPreferences("gait_logger_settings", Context.MODE_PRIVATE)

    // ═══════════════════════════════════════════════════════════════════
    // Durations (seconds)
    // ═══════════════════════════════════════════════════════════════════

    var durationWalking: Int
        get() = prefs.getInt("duration_walking", DEFAULT_DURATION_WALKING)
        set(value) = prefs.edit().putInt("duration_walking", value).apply()

    var durationRunning: Int
        get() = prefs.getInt("duration_running", DEFAULT_DURATION_RUNNING)
        set(value) = prefs.edit().putInt("duration_running", value).apply()

    var durationFreeWalk: Int
        get() = prefs.getInt("duration_free_walk", DEFAULT_DURATION_FREE_WALK)
        set(value) = prefs.edit().putInt("duration_free_walk", value).apply()

    /** Get duration for a mode key. */
    fun getDuration(mode: String): Int = when (mode) {
        "walking" -> durationWalking
        "running" -> durationRunning
        "free_walk" -> durationFreeWalk
        else -> 60
    }

    // ═══════════════════════════════════════════════════════════════════
    // Completion Feedback
    // ═══════════════════════════════════════════════════════════════════

    var vibrateOnFinish: Boolean
        get() = prefs.getBoolean("vibrate_on_finish", true)
        set(value) = prefs.edit().putBoolean("vibrate_on_finish", value).apply()

    var beepOnFinish: Boolean
        get() = prefs.getBoolean("beep_on_finish", true)
        set(value) = prefs.edit().putBoolean("beep_on_finish", value).apply()

    // ═══════════════════════════════════════════════════════════════════
    // Theme
    // ═══════════════════════════════════════════════════════════════════

    var isDarkTheme: Boolean
        get() = prefs.getBoolean("is_dark_theme", true)
        set(value) = prefs.edit().putBoolean("is_dark_theme", value).apply()

    companion object {
        const val DEFAULT_DURATION_WALKING = 60
        const val DEFAULT_DURATION_RUNNING = 45
        const val DEFAULT_DURATION_FREE_WALK = 90
    }
}
