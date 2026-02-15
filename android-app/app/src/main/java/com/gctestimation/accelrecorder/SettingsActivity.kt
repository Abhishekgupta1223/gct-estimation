package com.gctestimation.accelrecorder

import android.os.Bundle
import android.os.Environment
import android.widget.TextView
import android.widget.Toast
import androidx.appcompat.app.AlertDialog
import androidx.appcompat.app.AppCompatActivity
import com.google.android.material.appbar.MaterialToolbar
import com.google.android.material.button.MaterialButton
import com.google.android.material.materialswitch.MaterialSwitch
import com.google.android.material.textfield.TextInputEditText

/**
 * SettingsActivity — Recording durations, feedback toggles, and app info.
 */
class SettingsActivity : AppCompatActivity() {

    private lateinit var settings: RecordingSettings

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_settings)

        settings = RecordingSettings(this)

        // Toolbar
        val toolbar = findViewById<MaterialToolbar>(R.id.toolbar)
        toolbar.setNavigationOnClickListener { finish() }

        // ── Duration fields ──────────────────────────────────────
        val etWalking = findViewById<TextInputEditText>(R.id.etDurationWalking)
        val etRunning = findViewById<TextInputEditText>(R.id.etDurationRunning)
        val etFreeWalk = findViewById<TextInputEditText>(R.id.etDurationFreeWalk)

        etWalking.setText(settings.durationWalking.toString())
        etRunning.setText(settings.durationRunning.toString())
        etFreeWalk.setText(settings.durationFreeWalk.toString())

        // ── Feedback toggles ─────────────────────────────────────
        val switchVibrate = findViewById<MaterialSwitch>(R.id.switchVibrate)
        val switchBeep = findViewById<MaterialSwitch>(R.id.switchBeep)

        switchVibrate.isChecked = settings.vibrateOnFinish
        switchBeep.isChecked = settings.beepOnFinish

        switchVibrate.setOnCheckedChangeListener { _, isChecked ->
            settings.vibrateOnFinish = isChecked
        }
        switchBeep.setOnCheckedChangeListener { _, isChecked ->
            settings.beepOnFinish = isChecked
        }

        // Storage path
        val storagePath = getExternalFilesDir(Environment.DIRECTORY_DOCUMENTS)?.absolutePath ?: "N/A"
        findViewById<TextView>(R.id.tvStoragePath).text = storagePath

        // Reset sessions
        findViewById<MaterialButton>(R.id.btnResetSessions).setOnClickListener {
            AlertDialog.Builder(this)
                .setTitle(getString(R.string.settings_reset_confirm_title))
                .setMessage(getString(R.string.settings_reset_confirm_message))
                .setPositiveButton(getString(R.string.ok)) { _, _ ->
                    SubjectManager(this).resetAllSessions()
                    Toast.makeText(this, getString(R.string.settings_reset_done), Toast.LENGTH_SHORT).show()
                }
                .setNegativeButton(getString(R.string.cancel), null)
                .show()
        }
    }

    override fun onPause() {
        super.onPause()
        // Save durations on pause
        saveDurations()
    }

    private fun saveDurations() {
        val etWalking = findViewById<TextInputEditText>(R.id.etDurationWalking)
        val etRunning = findViewById<TextInputEditText>(R.id.etDurationRunning)
        val etFreeWalk = findViewById<TextInputEditText>(R.id.etDurationFreeWalk)

        etWalking.text?.toString()?.toIntOrNull()?.let { if (it > 0) settings.durationWalking = it }
        etRunning.text?.toString()?.toIntOrNull()?.let { if (it > 0) settings.durationRunning = it }
        etFreeWalk.text?.toString()?.toIntOrNull()?.let { if (it > 0) settings.durationFreeWalk = it }
    }
}
