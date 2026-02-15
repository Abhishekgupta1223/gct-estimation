package com.gctestimation.accelrecorder

import android.animation.ObjectAnimator
import android.util.Log
import com.gctestimation.accelrecorder.gct.GctModel
import com.gctestimation.accelrecorder.gct.GctPipeline
import android.animation.ValueAnimator
import android.content.Intent
import android.content.res.ColorStateList
import android.graphics.drawable.GradientDrawable
import android.hardware.Sensor
import android.hardware.SensorEvent
import android.hardware.SensorEventListener
import android.hardware.SensorManager
import android.media.AudioManager
import android.media.ToneGenerator
import android.os.Build
import android.os.Bundle
import android.os.Environment
import android.os.Handler
import android.os.Looper
import android.os.VibrationEffect
import android.os.Vibrator
import android.os.VibratorManager
import android.view.Menu
import android.view.MenuItem
import android.view.View
import android.view.WindowManager
import android.widget.FrameLayout
import android.widget.ImageView
import android.widget.TextView
import android.widget.Toast
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.ActionBarDrawerToggle
import androidx.appcompat.app.AppCompatActivity
import androidx.appcompat.app.AppCompatDelegate
import androidx.core.content.ContextCompat
import androidx.drawerlayout.widget.DrawerLayout
import com.google.android.material.appbar.MaterialToolbar
import com.google.android.material.button.MaterialButton
import com.google.android.material.card.MaterialCardView
import com.google.android.material.navigation.NavigationView
import java.io.File
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

/**
 * MainActivity — Gait Logger timer-based recording instrument (Phase 2).
 *
 * State machine:
 *   IDLE → COUNTDOWN (3s) → RECORDING (countdown timer) → COMPLETED
 *   RECORDING → INCOMPLETE (if emergency stop pressed)
 *
 * Phase-2 features:
 *   - Real-time step counter (TYPE_STEP_DETECTOR)
 *   - Light/Dark theme toggle (top-right toolbar icon)
 *   - Separate gait_metadata.csv (one row per session)
 *   - Signal CSV stays clean: timestamp_ms,ax,ay,az ONLY
 *   - New filename format: S01_T03_walking_YYYYMMDD_HHMMSS_60s_125Hz.csv
 *   - Stronger pocket feedback (2s vibration + louder beep)
 *   - Dashboard shows last saved file on startup
 */
class MainActivity : AppCompatActivity(), SensorEventListener {

    // ═══════════════════════════════════════════════════════════════════
    // Recording State Machine
    // ═══════════════════════════════════════════════════════════════════
    private enum class RecState { IDLE, COUNTDOWN, RECORDING, COMPLETED, INCOMPLETE }

    private var recState = RecState.IDLE

    // ═══════════════════════════════════════════════════════════════════
    // Sensors
    // ═══════════════════════════════════════════════════════════════════
    private lateinit var sensorManager: SensorManager
    private var accelerometer: Sensor? = null
    private var stepSensor: Sensor? = null
    private var isStepCounterType = false  // true if TYPE_STEP_COUNTER, false if TYPE_STEP_DETECTOR
    private var hasStepSensor = false

    // ═══════════════════════════════════════════════════════════════════
    // State
    // ═══════════════════════════════════════════════════════════════════
    private var selectedMode = ""
    private var sampleCount = 0
    private var writtenSampleCount = 0
    private var stepCount = 0
    private var stepBaseline = -1
    private var startTimeMs = 0L
    private var recordingDurationSec = 0
    private var csvWriter: CsvWriter? = null
    private var savedFileName = ""
    private var currentSubjectId = ""
    private var currentSessionId = ""
    private var wasEmergencyStopped = false
    private var startTimestampIso = ""

    // Sampling rate estimation
    private var lastSensorTimestamp = 0L
    private var sampleRateAccumulator = 0.0
    private var sampleRateCount = 0

    // Timer handler
    private val handler = Handler(Looper.getMainLooper())

    // Countdown timer runnable
    private var countdownStep = 3

    // Recording countdown timer — ticks every 500ms
    private val recordingTimerRunnable = object : Runnable {
        override fun run() {
            if (recState == RecState.RECORDING) {
                updateCountdownTimer()
                handler.postDelayed(this, 500)
            }
        }
    }

    // Dot pulse animator
    private var dotPulseAnimator: ObjectAnimator? = null

    // GCT Pipeline
    private lateinit var gctPipeline: GctPipeline

    // ═══════════════════════════════════════════════════════════════════
    // Managers / Settings
    // ═══════════════════════════════════════════════════════════════════
    private lateinit var subjectManager: SubjectManager
    private lateinit var recordingSettings: RecordingSettings

    // ═══════════════════════════════════════════════════════════════════
    // UI Elements
    // ═══════════════════════════════════════════════════════════════════

    // Drawer
    private lateinit var drawerLayout: DrawerLayout
    private lateinit var navView: NavigationView
    private lateinit var toolbar: MaterialToolbar

    // Instrument panel
    private lateinit var instrumentCard: MaterialCardView
    private lateinit var tvState: TextView
    private lateinit var statusDot: View
    private lateinit var tvTimer: TextView
    private lateinit var tvSampleCount: TextView
    private lateinit var tvSamplingRate: TextView
    private lateinit var tvStepCount: TextView
    private lateinit var tvActivityLabel: TextView
    private lateinit var ivActivityIcon: ImageView
    private lateinit var tvSubject: TextView
    private lateinit var tvSession: TextView

    // Mode selector
    private lateinit var tvModeHint: TextView
    private lateinit var cardModeWalking: MaterialCardView
    private lateinit var cardModeRunning: MaterialCardView
    private lateinit var cardModeFree: MaterialCardView
    private lateinit var ivModeWalking: ImageView
    private lateinit var ivModeRunning: ImageView
    private lateinit var ivModeFree: ImageView
    private lateinit var tvModeWalking: TextView
    private lateinit var tvModeRunning: TextView
    private lateinit var tvModeFree: TextView
    private lateinit var tvModeWalkingDuration: TextView
    private lateinit var tvModeRunningDuration: TextView
    private lateinit var tvModeFreeDuration: TextView

    // Action buttons
    private lateinit var btnStartRecording: MaterialButton
    private lateinit var btnEmergencyStop: MaterialButton
    private lateinit var btnToggleGct: MaterialButton
    private var isGctPreview = false

    // Countdown overlay
    private lateinit var countdownOverlay: FrameLayout
    private lateinit var tvCountdown: TextView

    // Session summary
    private lateinit var sessionSummaryCard: MaterialCardView
    private lateinit var tvSessionTitle: TextView
    private lateinit var tvSessionSubject: TextView
    private lateinit var tvSessionSession: TextView
    private lateinit var tvSessionFile: TextView
    private lateinit var tvSessionActivity: TextView
    private lateinit var tvSessionDuration: TextView
    private lateinit var tvSessionSamples: TextView
    private lateinit var tvSessionSteps: TextView

    // File info
    private lateinit var tvFileName: TextView
    private lateinit var tvFileLocation: TextView

    // Footer
    private lateinit var tvSensorInfo: TextView

    // GCT estimation views
    private lateinit var gctCard: MaterialCardView
    private lateinit var tvGctSmoothed: TextView
    private lateinit var tvGctRaw: TextView
    private lateinit var tvGctLatency: TextView
    private lateinit var tvGctWindowCount: TextView
    private lateinit var tvGctStatus: TextView
    private lateinit var gctChart: com.gctestimation.accelrecorder.gct.GctChartView

    // Subject picker result
    private val subjectsLauncher = registerForActivityResult(
        ActivityResultContracts.StartActivityForResult()
    ) { _ ->
        refreshSubjectSession()
    }

    // ISO date formatters
    private val isoFormat = SimpleDateFormat("yyyy-MM-dd'T'HH:mm:ss", Locale.US)
    private val fileTimestampFormat = SimpleDateFormat("yyyyMMdd_HHmmss", Locale.US)

    // ═══════════════════════════════════════════════════════════════════
    // Lifecycle
    // ═══════════════════════════════════════════════════════════════════

    override fun onCreate(savedInstanceState: Bundle?) {
        // Apply saved theme BEFORE setContentView
        recordingSettings = RecordingSettings(this)
        applyTheme()

        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_main)

        subjectManager = SubjectManager(this)

        bindViews()
        setupDrawer()
        setupModeSelector()
        setupActionButtons()
        setupSensor()
        checkPermissions()
        setupGctPipeline()


        refreshSubjectSession()
        refreshModeDurations()
        applyIdleState()

        // Show last saved file info on startup (fixes "No recordings yet" bug)
        showLastSavedFileInfo()
    }

    override fun onResume() {
        super.onResume()
        refreshSubjectSession()
        refreshModeDurations()
    }

    override fun onDestroy() {
        super.onDestroy()
        if (recState == RecState.RECORDING) emergencyStopRecording()
        handler.removeCallbacksAndMessages(null)
        if (::gctPipeline.isInitialized) gctPipeline.release()
    }

    // ═══════════════════════════════════════════════════════════════════
    // Toolbar Menu (Theme Toggle)
    // ═══════════════════════════════════════════════════════════════════

    override fun onCreateOptionsMenu(menu: Menu): Boolean {
        menuInflater.inflate(R.menu.toolbar_menu, menu)
        updateThemeIcon(menu.findItem(R.id.action_toggle_theme))
        return true
    }

    override fun onOptionsItemSelected(item: MenuItem): Boolean {
        return when (item.itemId) {
            R.id.action_toggle_theme -> {
                toggleTheme()
                true
            }
            else -> super.onOptionsItemSelected(item)
        }
    }

    // ═══════════════════════════════════════════════════════════════════
    // Theme
    // ═══════════════════════════════════════════════════════════════════

    private fun applyTheme() {
        AppCompatDelegate.setDefaultNightMode(
            if (recordingSettings.isDarkTheme) AppCompatDelegate.MODE_NIGHT_YES
            else AppCompatDelegate.MODE_NIGHT_NO
        )
    }

    private fun toggleTheme() {
        val newDark = !recordingSettings.isDarkTheme
        recordingSettings.isDarkTheme = newDark
        AppCompatDelegate.setDefaultNightMode(
            if (newDark) AppCompatDelegate.MODE_NIGHT_YES
            else AppCompatDelegate.MODE_NIGHT_NO
        )
        // Activity will recreate automatically
    }

    private fun updateThemeIcon(item: MenuItem?) {
        item ?: return
        // Show sun icon when dark (tap to go light), moon when light (tap to go dark)
        item.setIcon(
            if (recordingSettings.isDarkTheme) R.drawable.ic_theme_light
            else R.drawable.ic_theme_dark
        )
    }

    // ═══════════════════════════════════════════════════════════════════
    // View Binding
    // ═══════════════════════════════════════════════════════════════════

    private fun bindViews() {
        // Drawer
        drawerLayout = findViewById(R.id.drawerLayout)
        navView = findViewById(R.id.navView)
        toolbar = findViewById(R.id.toolbar)

        // Instrument panel
        instrumentCard = findViewById(R.id.instrumentCard)
        tvState = findViewById(R.id.tvState)
        statusDot = findViewById(R.id.statusDot)
        tvTimer = findViewById(R.id.tvTimer)
        tvSampleCount = findViewById(R.id.tvSampleCount)
        tvSamplingRate = findViewById(R.id.tvSamplingRate)
        tvStepCount = findViewById(R.id.tvStepCount)
        tvActivityLabel = findViewById(R.id.tvActivityLabel)
        ivActivityIcon = findViewById(R.id.ivActivityIcon)
        tvSubject = findViewById(R.id.tvSubject)
        tvSession = findViewById(R.id.tvSession)

        // Mode selector
        tvModeHint = findViewById(R.id.tvModeHint)
        cardModeWalking = findViewById(R.id.cardModeWalking)
        cardModeRunning = findViewById(R.id.cardModeRunning)
        cardModeFree = findViewById(R.id.cardModeFree)
        ivModeWalking = findViewById(R.id.ivModeWalking)
        ivModeRunning = findViewById(R.id.ivModeRunning)
        ivModeFree = findViewById(R.id.ivModeFree)
        tvModeWalking = findViewById(R.id.tvModeWalking)
        tvModeRunning = findViewById(R.id.tvModeRunning)
        tvModeFree = findViewById(R.id.tvModeFree)
        tvModeWalkingDuration = findViewById(R.id.tvModeWalkingDuration)
        tvModeRunningDuration = findViewById(R.id.tvModeRunningDuration)
        tvModeFreeDuration = findViewById(R.id.tvModeFreeDuration)

        // Action buttons
        btnStartRecording = findViewById(R.id.btnStartRecording)
        btnEmergencyStop = findViewById(R.id.btnEmergencyStop)
        btnToggleGct = findViewById(R.id.btnToggleGct)

        // Countdown overlay
        countdownOverlay = findViewById(R.id.countdownOverlay)
        tvCountdown = findViewById(R.id.tvCountdown)

        // Session summary
        sessionSummaryCard = findViewById(R.id.sessionSummaryCard)
        tvSessionTitle = findViewById(R.id.tvSessionTitle)
        tvSessionSubject = findViewById(R.id.tvSessionSubject)
        tvSessionSession = findViewById(R.id.tvSessionSession)
        tvSessionFile = findViewById(R.id.tvSessionFile)
        tvSessionActivity = findViewById(R.id.tvSessionActivity)
        tvSessionDuration = findViewById(R.id.tvSessionDuration)
        tvSessionSamples = findViewById(R.id.tvSessionSamples)
        tvSessionSteps = findViewById(R.id.tvSessionSteps)

        // File info
        tvFileName = findViewById(R.id.tvFileName)
        tvFileLocation = findViewById(R.id.tvFileLocation)

        // Footer
        tvSensorInfo = findViewById(R.id.tvSensorInfo)

        // GCT estimation
        gctCard = findViewById(R.id.gctCard)
        tvGctSmoothed = findViewById(R.id.tvGctSmoothed)
        tvGctRaw = findViewById(R.id.tvGctRaw)
        tvGctLatency = findViewById(R.id.tvGctLatency)
        tvGctWindowCount = findViewById(R.id.tvGctWindowCount)
        tvGctStatus = findViewById(R.id.tvGctStatus)
        gctChart = findViewById(R.id.gctChart)

        // Status dot shape
        val dotDrawable = GradientDrawable().apply {
            shape = GradientDrawable.OVAL
            setColor(ContextCompat.getColor(this@MainActivity, R.color.state_idle))
        }
        statusDot.background = dotDrawable
    }

    // ═══════════════════════════════════════════════════════════════════
    // Drawer Setup
    // ═══════════════════════════════════════════════════════════════════

    private fun setupDrawer() {
        setSupportActionBar(toolbar)
        supportActionBar?.setDisplayShowTitleEnabled(true)

        val toggle = ActionBarDrawerToggle(
            this, drawerLayout, toolbar,
            R.string.nav_open, R.string.nav_close
        )
        drawerLayout.addDrawerListener(toggle)
        toggle.syncState()
        toggle.drawerArrowDrawable.color = ContextCompat.getColor(this, R.color.text_secondary)

        navView.setNavigationItemSelectedListener { item ->
            drawerLayout.closeDrawers()
            when (item.itemId) {
                R.id.nav_recordings -> startActivity(Intent(this, RecordingsActivity::class.java))
                R.id.nav_subjects -> subjectsLauncher.launch(Intent(this, SubjectsActivity::class.java))
                R.id.nav_replay -> startActivity(Intent(this, CsvReplayActivity::class.java))
                R.id.nav_settings -> startActivity(Intent(this, SettingsActivity::class.java))
                R.id.nav_about -> startActivity(Intent(this, AboutActivity::class.java))
            }
            true
        }
    }

    // ═══════════════════════════════════════════════════════════════════
    // Sensor Setup
    // ═══════════════════════════════════════════════════════════════════

    private fun setupSensor() {
        sensorManager = getSystemService(SENSOR_SERVICE) as SensorManager
        accelerometer = sensorManager.getDefaultSensor(Sensor.TYPE_ACCELEROMETER)

        // Priority: Step Detector (instant events) > Step Counter (latency + baseline math)
        val detector = sensorManager.getDefaultSensor(Sensor.TYPE_STEP_DETECTOR)
        val counter = sensorManager.getDefaultSensor(Sensor.TYPE_STEP_COUNTER)

        if (detector != null) {
            stepSensor = detector
            isStepCounterType = false
            hasStepSensor = true
        } else if (counter != null) {
            stepSensor = counter
            isStepCounterType = true
            hasStepSensor = true
        } else {
            stepSensor = null
            hasStepSensor = false
        }

        accelerometer?.let { sensor ->
            val maxRange = sensor.maximumRange
            val resolution = sensor.resolution
            val maxFreq = 1_000_000f / sensor.minDelay
            tvSensorInfo.text = String.format(
                getString(R.string.sensor_info_format),
                maxRange, resolution, maxFreq
            )
        } ?: run {
            tvSensorInfo.text = "No accelerometer found"
        }

        // Show initial step count
        tvStepCount.text = if (hasStepSensor) getString(R.string.value_steps_zero) else getString(R.string.value_steps_na)
    }

    private fun checkPermissions() {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
            if (ContextCompat.checkSelfPermission(
                    this,
                    android.Manifest.permission.ACTIVITY_RECOGNITION
                ) != android.content.pm.PackageManager.PERMISSION_GRANTED
            ) {
                Toast.makeText(this, "Requesting Step Counter permission...", Toast.LENGTH_SHORT).show()
                requestPermissions(
                    arrayOf(android.Manifest.permission.ACTIVITY_RECOGNITION),
                    1001
                )
            }
        }
    }

    override fun onRequestPermissionsResult(
        requestCode: Int,
        permissions: Array<out String>,
        grantResults: IntArray
    ) {
        super.onRequestPermissionsResult(requestCode, permissions, grantResults)
        if (requestCode == 1001) {
            if (grantResults.isNotEmpty() && grantResults[0] == android.content.pm.PackageManager.PERMISSION_GRANTED) {
                // Permission granted, re-setup sensor
                setupSensor()
            } else {
                Toast.makeText(this, "Step counting disabled (Permission denied)", Toast.LENGTH_LONG).show()
                tvStepCount.text = getString(R.string.value_steps_na)
                hasStepSensor = false
                stepSensor = null
            }
        }
    }

    private fun setupGctPipeline() {
        gctPipeline = GctPipeline(this)
        gctPipeline.setListener(object : GctPipeline.GctListener {
            override fun onGctPrediction(result: GctModel.GctResult, windowIndex: Long) {
                runOnUiThread {
                    tvGctSmoothed.text = String.format("%.0f ms", result.smoothedGctMs)
                    tvGctRaw.text = String.format("%.0f ms", result.rawGctMs)
                    tvGctLatency.text = String.format("%.1f ms", result.latencyMs)
                    tvGctWindowCount.text = "W: $windowIndex"
                    gctChart.addValue(result.smoothedGctMs, result.rawGctMs)
                }
            }

            override fun onStateChanged(state: GctPipeline.PipelineState, message: String) {
                runOnUiThread {
                    when (state) {
                        GctPipeline.PipelineState.CALIBRATING -> {
                            tvGctStatus.text = message
                            tvGctStatus.visibility = View.VISIBLE
                            tvGctSmoothed.text = "—"
                            tvGctRaw.text = "—"
                            tvGctLatency.text = "—"
                        }
                        GctPipeline.PipelineState.READY_NO_GAIT -> {
                            tvGctStatus.text = message
                            tvGctStatus.visibility = View.VISIBLE
                            tvGctSmoothed.text = "—"
                            tvGctRaw.text = "—"
                            tvGctLatency.text = "—"
                            gctChart.clear()
                        }
                        GctPipeline.PipelineState.WALKING_ACTIVE -> {
                            tvGctStatus.visibility = View.GONE
                        }
                        GctPipeline.PipelineState.IDLE -> {
                            tvGctStatus.visibility = View.GONE
                        }
                    }
                }
            }
        })
        
        // Initialize (loads model)
        gctPipeline.init()
        
        // Surface init status visibly
        if (gctPipeline.isReady()) {
            Log.i("GctSetup", "GCT pipeline initialized successfully")
        } else {
            val err = gctPipeline.initError ?: "unknown"
            Log.e("GctSetup", "!!! GCT pipeline FAILED: $err !!!")
            Toast.makeText(this, "GCT init failed: $err", Toast.LENGTH_LONG).show()
        }
    }

    // ═══════════════════════════════════════════════════════════════════
    // Subject / Session
    // ═══════════════════════════════════════════════════════════════════

    private fun refreshSubjectSession() {
        val activeSubject = subjectManager.getActiveSubject()
        if (activeSubject != null) {
            tvSubject.text = activeSubject
            tvSubject.setTextColor(ContextCompat.getColor(this, R.color.badge_subject))
            val nextSession = subjectManager.getNextSessionId(activeSubject)
            tvSession.text = getString(R.string.value_next_session, nextSession)
        } else {
            tvSubject.text = getString(R.string.value_no_subject)
            tvSubject.setTextColor(ContextCompat.getColor(this, R.color.text_tertiary))
            tvSession.text = getString(R.string.value_activity_none)
        }
        updateStartButtonState()
    }

    // ═══════════════════════════════════════════════════════════════════
    // Mode Selector
    // ═══════════════════════════════════════════════════════════════════

    private fun setupModeSelector() {
        cardModeWalking.setOnClickListener { selectMode("walking") }
        cardModeRunning.setOnClickListener { selectMode("running") }
        cardModeFree.setOnClickListener { selectMode("free_walk") }
    }

    private fun refreshModeDurations() {
        tvModeWalkingDuration.text = "${recordingSettings.durationWalking}s"
        tvModeRunningDuration.text = "${recordingSettings.durationRunning}s"
        tvModeFreeDuration.text = "${recordingSettings.durationFreeWalk}s"
    }

    private fun selectMode(mode: String) {
        if (recState != RecState.IDLE && recState != RecState.COMPLETED && recState != RecState.INCOMPLETE) return
        selectedMode = if (selectedMode == mode) "" else mode
        updateModeCardStyles()
        updateStartButtonState()
    }

    private fun updateModeCardStyles() {
        data class ModeCard(
            val card: MaterialCardView,
            val icon: ImageView,
            val label: TextView,
            val mode: String,
            val bgColor: Int,
            val accentColor: Int
        )

        val modes = listOf(
            ModeCard(cardModeWalking, ivModeWalking, tvModeWalking, "walking",
                R.color.mode_card_selected_walking, R.color.accent_walking),
            ModeCard(cardModeRunning, ivModeRunning, tvModeRunning, "running",
                R.color.mode_card_selected_running, R.color.accent_running),
            ModeCard(cardModeFree, ivModeFree, tvModeFree, "free_walk",
                R.color.mode_card_selected_free, R.color.accent_free)
        )

        for (m in modes) {
            if (m.mode == selectedMode) {
                m.card.setCardBackgroundColor(ContextCompat.getColor(this, m.bgColor))
                m.card.strokeColor = ContextCompat.getColor(this, m.accentColor)
                m.card.strokeWidth = resources.getDimensionPixelSize(R.dimen.mode_card_stroke) * 2
                m.icon.imageTintList = ColorStateList.valueOf(ContextCompat.getColor(this, m.accentColor))
                m.label.setTextColor(ContextCompat.getColor(this, R.color.mode_card_text_selected))
            } else {
                m.card.setCardBackgroundColor(ContextCompat.getColor(this, R.color.mode_card_bg))
                m.card.strokeColor = ContextCompat.getColor(this, R.color.mode_card_stroke)
                m.card.strokeWidth = resources.getDimensionPixelSize(R.dimen.mode_card_stroke)
                m.icon.imageTintList = ColorStateList.valueOf(ContextCompat.getColor(this, R.color.mode_card_text))
                m.label.setTextColor(ContextCompat.getColor(this, R.color.mode_card_text))
            }
        }
    }

    private fun setModeCardsEnabled(enabled: Boolean) {
        val alpha = if (enabled) 1.0f else 0.5f
        cardModeWalking.isClickable = enabled
        cardModeWalking.alpha = alpha
        cardModeRunning.isClickable = enabled
        cardModeRunning.alpha = alpha
        cardModeFree.isClickable = enabled
        cardModeFree.alpha = alpha
    }

    // ═══════════════════════════════════════════════════════════════════
    // Action Buttons
    // ═══════════════════════════════════════════════════════════════════


    private fun setupActionButtons() {
        btnStartRecording.setOnClickListener {
            startCountdown()
        }
        btnEmergencyStop.setOnClickListener {
            emergencyStopRecording()
        }
        btnToggleGct.setOnClickListener {
            toggleGctPreview()
        }
    }

    private fun toggleGctPreview() {
        if (recState != RecState.IDLE && recState != RecState.COMPLETED && recState != RecState.INCOMPLETE) return

        if (isGctPreview) {
            // Stop GCT preview
            gctPipeline.stop()
            gctCard.visibility = View.GONE
            gctChart.clear()
            btnToggleGct.text = "Test GCT"
            
            // Unregister sensor if not recording
            sensorManager.unregisterListener(this)
            window.clearFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        } else {
            // Start GCT preview
            gctPipeline.start(null) // No logging
            gctCard.visibility = View.VISIBLE
            btnToggleGct.text = "Stop Test"
            tvGctSmoothed.text = "—"
            tvGctRaw.text = "—"
            tvGctLatency.text = "—"
            tvGctWindowCount.text = "W: 0"
            tvGctStatus.text = "Calibrating… stand still"
            tvGctStatus.visibility = View.VISIBLE
            
            // Register accelerometer sensor
            accelerometer?.let {
                sensorManager.registerListener(this, it, 8000) // ~125Hz
            }
            // Register step sensor for activity gating
            stepSensor?.let {
                sensorManager.registerListener(this, it, SensorManager.SENSOR_DELAY_FASTEST)
            }
            window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        }
        isGctPreview = !isGctPreview
    }

    private fun updateStartButtonState() {
        if (recState == RecState.IDLE || recState == RecState.COMPLETED || recState == RecState.INCOMPLETE) {
            val canStart = selectedMode.isNotEmpty() && subjectManager.getActiveSubject() != null
            btnStartRecording.isEnabled = canStart
        }
    }

    // ═══════════════════════════════════════════════════════════════════
    // Countdown (3-2-1-GO)
    // ═══════════════════════════════════════════════════════════════════

    private fun startCountdown() {
        val subject = subjectManager.getActiveSubject() ?: return
        if (selectedMode.isEmpty()) return

        recState = RecState.COUNTDOWN
        currentSubjectId = subject
        currentSessionId = subjectManager.getNextSessionId(subject)
        recordingDurationSec = recordingSettings.getDuration(selectedMode)
        wasEmergencyStopped = false

        // ── Start GCT pipeline NOW for calibration during countdown ──
        // Stop any preview first
        if (isGctPreview) {
            gctPipeline.stop()
            isGctPreview = false
            btnToggleGct.text = "Test GCT"
        }
        gctPipeline.start(null)  // no log yet — just calibrate
        gctCard.visibility = View.VISIBLE
        tvGctSmoothed.text = "—"
        tvGctRaw.text = "—"
        tvGctLatency.text = "—"
        tvGctWindowCount.text = "W: 0"
        tvGctStatus.text = "Calibrating… stand still"
        tvGctStatus.visibility = View.VISIBLE
        gctChart.clear()
        btnToggleGct.visibility = View.GONE

        // Register accelerometer for calibration data
        accelerometer?.let {
            sensorManager.registerListener(this, it, 8000)  // ~125Hz
        }
        // Register step sensor for activity gating
        stepSensor?.let {
            sensorManager.registerListener(this, it, SensorManager.SENSOR_DELAY_FASTEST)
        }

        // Show countdown overlay
        countdownOverlay.visibility = View.VISIBLE
        countdownStep = 3

        // Disable controls
        btnStartRecording.isEnabled = false
        setModeCardsEnabled(false)

        // Update state display
        tvState.text = getString(R.string.state_countdown)
        tvState.setTextColor(ContextCompat.getColor(this, R.color.state_countdown))
        (statusDot.background as? GradientDrawable)?.setColor(
            ContextCompat.getColor(this, R.color.state_countdown)
        )

        // Hide previous summary
        sessionSummaryCard.visibility = View.GONE

        // Tick the countdown
        tickCountdown()
    }

    private fun tickCountdown() {
        if (countdownStep > 0) {
            tvCountdown.text = countdownStep.toString()
            tvCountdown.alpha = 1f
            tvCountdown.scaleX = 1.2f
            tvCountdown.scaleY = 1.2f
            tvCountdown.animate()
                .scaleX(1f)
                .scaleY(1f)
                .alpha(0.6f)
                .setDuration(800)
                .start()
            countdownStep--
            handler.postDelayed({ tickCountdown() }, 1000)
        } else {
            // Show "GO!" briefly, then start recording
            tvCountdown.text = getString(R.string.countdown_go)
            tvCountdown.alpha = 1f
            tvCountdown.scaleX = 1.5f
            tvCountdown.scaleY = 1.5f
            tvCountdown.animate()
                .scaleX(1f)
                .scaleY(1f)
                .setDuration(400)
                .start()
            handler.postDelayed({
                countdownOverlay.visibility = View.GONE
                startRecording()
            }, 500)
        }
    }

    // ═══════════════════════════════════════════════════════════════════
    // Recording Control
    // ═══════════════════════════════════════════════════════════════════

    private fun startRecording() {
        // Activity label for CSV / filename
        val activityLabel = selectedMode  // "walking", "running", or "free_walk"

        // Create signal CSV with new naming format
        val timestamp = fileTimestampFormat.format(Date())
        savedFileName = "${currentSubjectId}_${currentSessionId}_${activityLabel}_${timestamp}_${recordingDurationSec}s_125Hz.csv"
        
        val dir = getExternalFilesDir(Environment.DIRECTORY_DOCUMENTS) ?: return
        val rawDir = File(dir, "GaitLogger/raw")
        if (!rawDir.exists()) rawDir.mkdirs()
        
        val file = File(rawDir, savedFileName)

        // Init signal-only CsvWriter (NO metadata in signal CSV)
        csvWriter = CsvWriter(file)

        // Reset counters
        sampleCount = 0
        writtenSampleCount = 0
        stepCount = 0
        stepBaseline = -1
        startTimeMs = System.currentTimeMillis()
        startTimestampIso = isoFormat.format(Date(startTimeMs))
        lastSensorTimestamp = 0L
        sampleRateAccumulator = 0.0
        sampleRateCount = 0

        recState = RecState.RECORDING

        // Keep screen on
        window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)

        // Sensors already registered during countdown — no need to re-register
        // (accelerometer + step sensor were started in startCountdown())

        // Start recording countdown timer
        handler.post(recordingTimerRunnable)

        // Attach GCT log file — pipeline already running from countdown calibration
        val gctLogDir = File(
            getExternalFilesDir(Environment.DIRECTORY_DOCUMENTS),
            "GaitLogger/gct_logs"
        )
        if (!gctLogDir.exists()) gctLogDir.mkdirs()
        gctPipeline.startRecordingLog(gctLogDir)


        applyRecordingState()
    }

    private fun autoStopRecording() {
        if (recState != RecState.RECORDING) return

        recState = RecState.COMPLETED
        finishRecording(isComplete = true)
    }

    private fun emergencyStopRecording() {
        if (recState == RecState.COUNTDOWN) {
            // Cancel countdown — also stop the calibrating pipeline
            handler.removeCallbacksAndMessages(null)
            countdownOverlay.visibility = View.GONE
            gctPipeline.stop()
            gctCard.visibility = View.GONE
            gctChart.clear()
            btnToggleGct.visibility = View.VISIBLE
            sensorManager.unregisterListener(this)
            window.clearFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
            recState = RecState.IDLE
            applyIdleState()
            return
        }

        if (recState != RecState.RECORDING) return

        wasEmergencyStopped = true
        recState = RecState.INCOMPLETE
        finishRecording(isComplete = false)
    }

    private fun finishRecording(isComplete: Boolean) {
        val endTimestampIso = isoFormat.format(Date())

        // Unregister ALL sensors
        sensorManager.unregisterListener(this)

        // Stop timer
        handler.removeCallbacks(recordingTimerRunnable)

        // Stop GCT pipeline
        gctPipeline.stop()
        gctCard.visibility = View.GONE
        gctChart.clear()
        btnToggleGct.visibility = View.VISIBLE


        // Remove keep-screen-on
        window.clearFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)

        // Close signal CSV
        csvWriter?.close()
        csvWriter = null

        // Rename file if partial
        val dir = getExternalFilesDir(Environment.DIRECTORY_DOCUMENTS)
        val rawDir = if (dir != null) File(dir, "GaitLogger/raw") else null
        
        if (!isComplete && rawDir != null) {
            val oldFile = File(rawDir, savedFileName)
            val partialName = savedFileName.replace(".csv", "_partial.csv")
            val newFile = File(rawDir, partialName)
            if (oldFile.exists()) {
                oldFile.renameTo(newFile)
            }
            savedFileName = partialName
        }

        // Write session metadata to gait_metadata.csv (separate from signal CSV)
        if (dir != null) {
            val metadataDir = File(dir, "GaitLogger/metadata")
            SessionMetadata.appendRow(
                metadataDir = metadataDir,
                signalFileName = savedFileName,
                subjectId = currentSubjectId,
                sessionId = currentSessionId,
                activity = selectedMode,
                durationSec = recordingDurationSec,
                samplingHz = 125,
                totalSamples = writtenSampleCount,
                totalSteps = stepCount,
                startTimestamp = startTimestampIso,
                isComplete = isComplete
            )
        }

        // Increment session for next recording
        subjectManager.incrementSession(currentSubjectId)

        // Completion feedback — stronger for pocket detection
        if (recordingSettings.vibrateOnFinish) triggerVibration()
        if (recordingSettings.beepOnFinish) triggerBeep()

        // Show summary
        showSessionSummary(isComplete)

        // Update file card
        tvFileName.text = savedFileName
        tvFileLocation.text = dir?.absolutePath ?: ""

        applyFinishedState(isComplete)
        refreshSubjectSession()
    }

    // ═══════════════════════════════════════════════════════════════════
    // Sensor Callback
    // ═══════════════════════════════════════════════════════════════════

    override fun onSensorChanged(event: SensorEvent?) {
        if (event == null) return

        // Handle step sensor events
        if (event.sensor.type == Sensor.TYPE_STEP_DETECTOR || event.sensor.type == Sensor.TYPE_STEP_COUNTER) {
            // Always feed steps to GCT pipeline for activity gating
            // (works in both recording and preview modes)
            if (::gctPipeline.isInitialized && gctPipeline.isActive()) {
                gctPipeline.onStepDetected(System.currentTimeMillis())
            }

            if (recState == RecState.RECORDING) {
                if (isStepCounterType) {
                    // Type: COUNTER (baseline delta)
                    val totalSteps = event.values[0].toInt()
                    if (stepBaseline == -1) {
                        stepBaseline = totalSteps
                        stepCount = 0
                    } else {
                        stepCount = (totalSteps - stepBaseline).coerceAtLeast(0)
                    }
                } else {
                    // Type: DETECTOR (increment by 1)
                    if (event.values[0] == 1.0f) {
                        stepCount++
                    }
                }
                runOnUiThread { tvStepCount.text = stepCount.toString() }
            }
            return
        }

        // Handle accelerometer events
        // Allow during COUNTDOWN (for calibration), RECORDING, and GCT preview
        if (recState != RecState.RECORDING && recState != RecState.COUNTDOWN && !isGctPreview) return

        val ax = event.values[0]
        val ay = event.values[1]
        val az = event.values[2]
        val now = System.currentTimeMillis()

        // Feed GCT pipeline (in both recording and preview modes)
        gctPipeline.onSensorSample(now, ax, ay, az)

        // If not recording, we are done
        if (recState != RecState.RECORDING) return


        // Track sample rate using sensor timestamps
        val sensorTs = event.timestamp
        if (lastSensorTimestamp > 0) {
            val deltaNs = sensorTs - lastSensorTimestamp
            if (deltaNs > 0) {
                val hz = 1_000_000_000.0 / deltaNs
                sampleRateAccumulator += hz
                sampleRateCount++
            }
        }
        lastSensorTimestamp = sensorTs

        sampleCount++

        // Trimming: discard first 1s and last 1s
        val elapsedMs = now - startTimeMs
        val trimStartMs = 1000L
        val trimEndMs = (recordingDurationSec - 1) * 1000L

        if (elapsedMs in trimStartMs..trimEndMs) {
            csvWriter?.writeRow(now, ax, ay, az)
            writtenSampleCount++
        }

        // Feed GCT pipeline (continuous feeding for filter stability)
        // gctPipeline.onSensorSample(now, ax, ay, az) // Already fed above

        // Update UI periodically (every 10 samples)
        if (sampleCount % 10 == 0) {
            runOnUiThread {
                tvSampleCount.text = String.format("%,d", writtenSampleCount)
                if (sampleRateCount > 0) {
                    val avgHz = sampleRateAccumulator / sampleRateCount
                    tvSamplingRate.text = String.format("~%.0f Hz", avgHz)
                }
                // Steps updated in real-time in onSensorChanged, but safe to refresh here too
                if (hasStepSensor) tvStepCount.text = stepCount.toString()
            }
        }
    }

    override fun onAccuracyChanged(sensor: Sensor?, accuracy: Int) {}

    // ═══════════════════════════════════════════════════════════════════
    // Countdown Timer (counts DOWN)
    // ═══════════════════════════════════════════════════════════════════

    private fun updateCountdownTimer() {
        val elapsedMs = System.currentTimeMillis() - startTimeMs
        val elapsedSec = (elapsedMs / 1000).toInt()
        val remainingSec = (recordingDurationSec - elapsedSec).coerceAtLeast(0)

        val min = remainingSec / 60
        val sec = remainingSec % 60
        tvTimer.text = String.format("%02d:%02d", min, sec)

        // Auto-stop when timer reaches 0
        if (remainingSec <= 0) {
            autoStopRecording()
        }
    }

    // ═══════════════════════════════════════════════════════════════════
    // Feedback — Stronger for pocket detection
    // ═══════════════════════════════════════════════════════════════════

    private fun triggerVibration() {
        try {
            // Strong 2-second pattern: buzz-pause-buzz-pause-buzz
            val pattern = longArrayOf(0, 400, 200, 400, 200, 400)
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
                val vibratorManager = getSystemService(VIBRATOR_MANAGER_SERVICE) as VibratorManager
                val vibrator = vibratorManager.defaultVibrator
                vibrator.vibrate(VibrationEffect.createWaveform(pattern, -1))
            } else {
                @Suppress("DEPRECATION")
                val vibrator = getSystemService(VIBRATOR_SERVICE) as Vibrator
                vibrator.vibrate(VibrationEffect.createWaveform(pattern, -1))
            }
        } catch (_: Exception) {}
    }

    private fun triggerBeep() {
        try {
            // Louder double-beep for pocket audibility
            val toneGen = ToneGenerator(AudioManager.STREAM_ALARM, 100)
            toneGen.startTone(ToneGenerator.TONE_PROP_ACK, 500)
            // Second beep after 600ms
            handler.postDelayed({
                try {
                    toneGen.startTone(ToneGenerator.TONE_PROP_ACK, 500)
                    handler.postDelayed({ toneGen.release() }, 700)
                } catch (_: Exception) {
                    toneGen.release()
                }
            }, 600)
        } catch (_: Exception) {}
    }

    // ═══════════════════════════════════════════════════════════════════
    // Dashboard — Last Saved File (fixes "No recordings yet" bug)
    // ═══════════════════════════════════════════════════════════════════

    /**
     * Scan recordings directory and show the most recent session info.
     * Called on app startup and after each recording save.
     *
     * Reads _meta.json if available, otherwise falls back to filename parsing.
     */
    private fun showLastSavedFileInfo() {
        val dir = getExternalFilesDir(Environment.DIRECTORY_DOCUMENTS) ?: return
        val rawDir = File(dir, "GaitLogger/raw")
        val metadataDir = File(dir, "GaitLogger/metadata")
        
        if (!rawDir.exists()) return

        // Find most recent CSV (signal file)
        val csvFiles = rawDir.listFiles { f -> f.extension == "csv" }
            ?.sortedByDescending { it.lastModified() }

        if (csvFiles.isNullOrEmpty()) {
            tvFileName.text = getString(R.string.file_none)
            tvFileLocation.text = ""
            return
        }

        val latestCsv = csvFiles.first()
        tvFileName.text = latestCsv.name
        tvFileLocation.text = rawDir.absolutePath

        // Try to load companion metadata from gait_metadata.csv
        // We scan the last few lines to find the matching filename
        val metaFile = File(metadataDir, "gait_metadata.csv")

        if (metaFile.exists()) {
            try {
                // Read last few lines to find matching filename
                // In production, might want a better CSV parser, but simple string matching works for now
                val lines = metaFile.readLines().takeLast(10).reversed()
                val matchLine = lines.find { it.startsWith(latestCsv.name) }
                
                if (matchLine != null) {
                    val parts = matchLine.split(",")
                    if (parts.size >= 11) {
                        val subject = parts[1]
                        val session = parts[2]
                        val activity = parts[3]
                        val duration = parts[4].toIntOrNull() ?: 0
                        // parts[5] is sampling_hz
                        val samples = parts[6].toIntOrNull() ?: 0
                        val steps = parts[7].toIntOrNull() ?: 0
                        val complete = parts[10].toBoolean()

                        // Show last session summary card
                        tvSessionSubject.text = subject
                        tvSessionSession.text = session
                        tvSessionFile.text = latestCsv.name
                        tvSessionActivity.text = when (activity) {
                            "walking"   -> "Walking"
                            "running"   -> "Running"
                            "free_walk" -> "Free Walk"
                            else        -> activity
                        }
                        val min = duration / 60
                        val sec = duration % 60
                        tvSessionDuration.text = String.format("%02d:%02d", min, sec)
                        tvSessionSamples.text = String.format("%,d", samples)
                        tvSessionSteps.text = if (steps >= 0) steps.toString() else getString(R.string.value_steps_na)
        
                        if (complete) {
                            tvSessionTitle.text = getString(R.string.session_title)
                            tvSessionTitle.setTextColor(ContextCompat.getColor(this, R.color.session_success))
                            val borderColor = when (activity) {
                                "walking"   -> R.color.accent_walking
                                "running"   -> R.color.accent_running
                                "free_walk" -> R.color.accent_free
                                else        -> R.color.session_success
                            }
                            sessionSummaryCard.strokeColor = ContextCompat.getColor(this, borderColor)
                        } else {
                            tvSessionTitle.text = getString(R.string.session_title_incomplete)
                            tvSessionTitle.setTextColor(ContextCompat.getColor(this, R.color.state_incomplete))
                            sessionSummaryCard.strokeColor = ContextCompat.getColor(this, R.color.state_incomplete)
                        }
        
                        sessionSummaryCard.visibility = View.VISIBLE
                    }
                }
            } catch (_: Exception) {
                // Meta file error — just show filename, no summary
            }
        }
    }

    // ═══════════════════════════════════════════════════════════════════
    // State UI
    // ═══════════════════════════════════════════════════════════════════

    private fun applyIdleState() {
        // State badge
        tvState.text = getString(R.string.state_idle)
        tvState.setTextColor(ContextCompat.getColor(this, R.color.state_idle))

        // Status dot — grey, no pulse
        stopDotPulse()
        (statusDot.background as? GradientDrawable)?.setColor(
            ContextCompat.getColor(this, R.color.state_idle)
        )

        // Timer + samples + steps reset
        tvTimer.text = getString(R.string.value_timer_zero)
        tvSampleCount.text = getString(R.string.value_samples_zero)
        tvSamplingRate.text = getString(R.string.value_activity_none)
        tvStepCount.text = if (hasStepSensor) getString(R.string.value_steps_zero) else getString(R.string.value_steps_na)

        // Activity display reset
        tvActivityLabel.text = getString(R.string.value_activity_none)
        tvActivityLabel.setTextColor(ContextCompat.getColor(this, R.color.text_secondary))
        ivActivityIcon.visibility = View.GONE

        // Card border — neutral
        instrumentCard.strokeColor = ContextCompat.getColor(this, R.color.border_default)
        instrumentCard.strokeWidth = resources.getDimensionPixelSize(R.dimen.card_stroke_idle)

        // Start button visible and enabled, emergency stop hidden
        btnStartRecording.visibility = View.VISIBLE
        btnStartRecording.text = getString(R.string.action_start)
        btnStartRecording.backgroundTintList = ColorStateList.valueOf(
            ContextCompat.getColor(this, R.color.btn_start)
        )
        updateStartButtonState()

        btnEmergencyStop.visibility = View.GONE

        // Mode cards — re-enable
        setModeCardsEnabled(true)
    }

    private fun applyRecordingState() {
        // State badge
        val stateText = when (selectedMode) {
            "walking" -> getString(R.string.state_recording_walking)
            "running" -> getString(R.string.state_recording_running)
            "free_walk" -> getString(R.string.state_recording_free)
            else      -> "RECORDING"
        }
        tvState.text = stateText
        tvState.setTextColor(ContextCompat.getColor(this, R.color.state_recording))

        // Status dot — green, pulsing
        (statusDot.background as? GradientDrawable)?.setColor(
            ContextCompat.getColor(this, R.color.state_recording)
        )
        startDotPulse()

        // Timer — show initial duration
        val min = recordingDurationSec / 60
        val sec = recordingDurationSec % 60
        tvTimer.text = String.format("%02d:%02d", min, sec)

        // Steps — show 0
        tvStepCount.text = if (hasStepSensor) getString(R.string.value_steps_zero) else getString(R.string.value_steps_na)

        // Activity display
        val (activityLabel, accentColor, iconRes) = when (selectedMode) {
            "walking"   -> Triple("Walking", R.color.accent_walking, R.drawable.ic_walking)
            "running"   -> Triple("Running", R.color.accent_running, R.drawable.ic_running)
            "free_walk" -> Triple("Free Walk", R.color.accent_free, R.drawable.ic_free_walk)
            else        -> Triple("—", R.color.text_secondary, 0)
        }
        tvActivityLabel.text = activityLabel
        tvActivityLabel.setTextColor(ContextCompat.getColor(this, accentColor))
        if (iconRes != 0) {
            ivActivityIcon.setImageResource(iconRes)
            ivActivityIcon.imageTintList = ColorStateList.valueOf(
                ContextCompat.getColor(this, accentColor)
            )
            ivActivityIcon.visibility = View.VISIBLE
        }

        // Subject & session during recording
        tvSubject.text = currentSubjectId
        tvSession.text = currentSessionId

        // Card border — accent glow
        instrumentCard.strokeColor = ContextCompat.getColor(this, accentColor)
        instrumentCard.strokeWidth = resources.getDimensionPixelSize(R.dimen.card_stroke_recording)

        // Buttons: hide start, show emergency stop
        btnStartRecording.visibility = View.GONE
        btnEmergencyStop.visibility = View.VISIBLE

        // Mode cards — lock down
        setModeCardsEnabled(false)

        // Hide summary from previous session
        sessionSummaryCard.visibility = View.GONE
    }

    private fun applyFinishedState(isComplete: Boolean) {
        // State badge
        if (isComplete) {
            tvState.text = getString(R.string.state_completed)
            tvState.setTextColor(ContextCompat.getColor(this, R.color.state_completed))
            (statusDot.background as? GradientDrawable)?.setColor(
                ContextCompat.getColor(this, R.color.state_completed)
            )
        } else {
            tvState.text = getString(R.string.state_incomplete)
            tvState.setTextColor(ContextCompat.getColor(this, R.color.state_incomplete))
            (statusDot.background as? GradientDrawable)?.setColor(
                ContextCompat.getColor(this, R.color.state_incomplete)
            )
        }

        // Stop pulse
        stopDotPulse()

        // Card border — neutral
        instrumentCard.strokeColor = ContextCompat.getColor(this, R.color.border_default)
        instrumentCard.strokeWidth = resources.getDimensionPixelSize(R.dimen.card_stroke_idle)

        // Show start button again, hide emergency
        btnStartRecording.visibility = View.VISIBLE
        btnStartRecording.text = getString(R.string.action_start)
        btnStartRecording.backgroundTintList = ColorStateList.valueOf(
            ContextCompat.getColor(this, R.color.btn_start)
        )
        updateStartButtonState()

        btnEmergencyStop.visibility = View.GONE

        // Mode cards — re-enable
        setModeCardsEnabled(true)
    }

    // ═══════════════════════════════════════════════════════════════════
    // Session Summary
    // ═══════════════════════════════════════════════════════════════════

    private fun showSessionSummary(isComplete: Boolean) {
        tvSessionSubject.text = currentSubjectId
        tvSessionSession.text = currentSessionId
        tvSessionFile.text = savedFileName
        tvSessionActivity.text = when (selectedMode) {
            "walking"   -> "Walking"
            "running"   -> "Running"
            "free_walk" -> "Free Walk"
            else        -> selectedMode
        }

        val elapsedMs = System.currentTimeMillis() - startTimeMs
        val totalSec = (elapsedMs / 1000).toInt()
        val min = totalSec / 60
        val sec = totalSec % 60
        tvSessionDuration.text = String.format("%02d:%02d", min, sec)
        tvSessionSamples.text = String.format("%,d", writtenSampleCount)
        tvSessionSteps.text = if (hasStepSensor) stepCount.toString() else getString(R.string.value_steps_na)

        if (isComplete) {
            tvSessionTitle.text = getString(R.string.session_title)
            tvSessionTitle.setTextColor(ContextCompat.getColor(this, R.color.session_success))
            val borderColor = when (selectedMode) {
                "walking"   -> R.color.accent_walking
                "running"   -> R.color.accent_running
                "free_walk" -> R.color.accent_free
                else        -> R.color.session_success
            }
            sessionSummaryCard.strokeColor = ContextCompat.getColor(this, borderColor)
        } else {
            tvSessionTitle.text = getString(R.string.session_title_incomplete)
            tvSessionTitle.setTextColor(ContextCompat.getColor(this, R.color.state_incomplete))
            sessionSummaryCard.strokeColor = ContextCompat.getColor(this, R.color.state_incomplete)
        }

        sessionSummaryCard.visibility = View.VISIBLE
    }

    // ═══════════════════════════════════════════════════════════════════
    // Animation
    // ═══════════════════════════════════════════════════════════════════

    private fun startDotPulse() {
        dotPulseAnimator?.cancel()
        dotPulseAnimator = ObjectAnimator.ofFloat(statusDot, "alpha", 1f, 0.3f).apply {
            duration = 800
            repeatMode = ValueAnimator.REVERSE
            repeatCount = ValueAnimator.INFINITE
            start()
        }
    }

    private fun stopDotPulse() {
        dotPulseAnimator?.cancel()
        dotPulseAnimator = null
        statusDot.alpha = 1f
    }
}
