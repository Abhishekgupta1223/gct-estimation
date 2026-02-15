package com.gctestimation.accelrecorder.gct

import android.content.Context
import android.util.Log
import org.json.JSONObject
import java.io.File
import java.io.FileWriter
import java.text.SimpleDateFormat
import java.util.ArrayDeque
import java.util.Date
import java.util.Locale
import kotlin.math.sqrt

/**
 * Activity-gated GCT estimation pipeline.
 *
 * ## Design Philosophy
 * Running CNN inference continuously on raw accelerometer data would produce
 * meaningless predictions when the user is standing still, sitting, or transitioning.
 * This pipeline uses a two-stage design to ensure predictions are only generated
 * when the user is actively walking:
 *
 * ## Stage 1 — Calibration (~3 seconds)
 * During the initial countdown, the pipeline collects ~375 samples of standing-still
 * data to establish a **baseline** magnitude mean and variance. This baseline
 * represents the sensor's noise floor (gravity + micro-tremors + electrical noise).
 * A **trimmed mean** (discarding the top/bottom 10%) is used to reject outlier
 * samples from inadvertent movements during calibration.
 *
 * ## Stage 2 — Activity-Gated Inference
 * For every sliding window, the pipeline checks two independent criteria before
 * running the CNN:
 *   1. **Magnitude variance** > 4× baseline variance — detects rhythmic motion
 *   2. **Step count** ≥ 2 in the last 3 seconds — confirms bipedal gait pattern
 *
 * Both criteria must be true simultaneously (AND gate). This dual-criterion
 * approach prevents false positives from non-gait activities (e.g., waving the
 * phone, riding in a car).
 *
 * ## Hysteresis
 * When walking stops, the pipeline doesn't immediately switch to NO_GAIT.
 * It waits for 3 consecutive no-gait windows to avoid flickering during brief
 * pauses or gait transitions. During this transition period, inference continues.
 *
 * ## Latency Measurement
 * Each inference call is timed using `System.nanoTime()`. The measured latency
 * covers signal processing (detrend + bandpass + normalize) and CNN forward pass.
 * Typical values are < 1 ms on modern smartphones.
 *
 * ## Lifecycles
 *
 * ### Recording Mode
 *   1. `start(null)` — called at COUNTDOWN start, begins calibration
 *   2. `startRecordingLog(dir)` — called when RECORDING actually starts, attaches CSV log
 *   3. `stop()` — called when recording ends
 *
 * ### Preview Mode (Test GCT button)
 *   1. `start(null)` — called on "Test GCT", begins calibration
 *   2. `stop()` — called on "Stop Test"
 */
class GctPipeline(private val context: Context) {

    companion object {
        private const val TAG = "GctPipeline"
        private const val WINDOW_SIZE = 250
        private const val RING_CAPACITY = 500

        // Calibration: ~3 seconds at 125 Hz
        private const val CALIBRATION_SAMPLES = 375
        // Trimmed-mean: discard top/bottom 10% of samples for robust baseline
        private const val TRIM_FRACTION = 0.10f

        // Activity gate thresholds
        private const val VARIANCE_MULTIPLIER = 4.0f
        private const val MIN_STEPS_FOR_GAIT = 2
        private const val STEP_WINDOW_MS = 3000L
        // Absolute floor: even if baseline is extremely quiet, require this much
        // variance to classify as walking (~0.05 = slight hand tremor)
        private const val MIN_ABSOLUTE_VARIANCE = 0.05f

        // Hysteresis: require N consecutive "no-gait" windows before transitioning out
        private const val NO_GAIT_WINDOW_THRESHOLD = 3
    }

    // ─── State machine ───────────────────────────────────────────────
    enum class PipelineState {
        IDLE,
        CALIBRATING,
        READY_NO_GAIT,
        WALKING_ACTIVE
    }

    var state: PipelineState = PipelineState.IDLE
        private set

    // ─── Pipeline components ─────────────────────────────────────────
    private var ringBuffer = RingBuffer(RING_CAPACITY)
    private lateinit var signalProcessor: SignalProcessor
    private lateinit var windowBuffer: WindowBuffer
    private lateinit var model: GctModel

    // ─── Config ──────────────────────────────────────────────────────
    private var gctMin = 200f
    private var gctMax = 600f
    private var stride = 125
    private var smoothingWindow = 5

    // ─── Init state ──────────────────────────────────────────────────
    private var isInitialized = false
    private var listener: GctListener? = null
    var initError: String? = null
        private set

    // ─── Calibration state ───────────────────────────────────────────
    private val calibSamples = ArrayList<Float>(CALIBRATION_SAMPLES + 10)
    private var baselineMagMean = 0f
    private var baselineMagVariance = 0f

    // ─── Activity gate state ─────────────────────────────────────────
    private val recentStepTimestamps = ArrayDeque<Long>()
    private var consecutiveNoGaitWindows = 0

    // ─── Logging ─────────────────────────────────────────────────────
    private var logWriter: FileWriter? = null
    private var sessionStartMs = 0L

    // ─── Listener ────────────────────────────────────────────────────
    interface GctListener {
        fun onGctPrediction(result: GctModel.GctResult, windowIndex: Long)
        fun onStateChanged(state: PipelineState, message: String)
    }

    fun setListener(listener: GctListener) {
        this.listener = listener
    }

    // ═════════════════════════════════════════════════════════════════
    // Init
    // ═════════════════════════════════════════════════════════════════

    fun init() {
        if (isInitialized) return

        try {
            val configJson = context.assets.open("gct_config.json")
                .bufferedReader().use { it.readText() }
            val config = JSONObject(configJson)

            val normConfig = config.getJSONObject("normalization")
            val meansArr = normConfig.getJSONArray("means")
            val stdsArr = normConfig.getJSONArray("stds")
            val means = FloatArray(meansArr.length()) { meansArr.getDouble(it).toFloat() }
            val stds = FloatArray(stdsArr.length()) { stdsArr.getDouble(it).toFloat() }
            val clipStd = normConfig.getDouble("clip_std").toFloat()

            val signalConfig = config.getJSONObject("signal")
            val sosJson = signalConfig.getJSONArray("sos_coefficients")
            val sosSections = Array(sosJson.length()) { i ->
                val section = sosJson.getJSONArray(i)
                DoubleArray(section.length()) { j -> section.getDouble(j) }
            }

            val winConfig = config.getJSONObject("windowing")
            stride = winConfig.getInt("stride")
            val windowSize = winConfig.getInt("window_size")

            val postConfig = config.getJSONObject("postprocessing")
            gctMin = postConfig.getDouble("gct_min_ms").toFloat()
            gctMax = postConfig.getDouble("gct_max_ms").toFloat()
            smoothingWindow = postConfig.getInt("smoothing_window")

            signalProcessor = SignalProcessor(means, stds, sosSections, clipStd)
            windowBuffer = WindowBuffer(windowSize, stride)
            model = GctModel(
                context = context,
                modelFileName = config.getString("model_file"),
                gctMin = gctMin,
                gctMax = gctMax,
                smoothingWindow = smoothingWindow
            )

            isInitialized = true
            Log.i(TAG, "Pipeline initialized: window=$windowSize, stride=$stride")

        } catch (e: Exception) {
            initError = "${e.javaClass.simpleName}: ${e.message}"
            Log.e(TAG, "Failed to initialize: $initError", e)
        }
    }

    // ═════════════════════════════════════════════════════════════════
    // Start / Stop
    // ═════════════════════════════════════════════════════════════════

    /**
     * Start the pipeline (calibration mode).
     * Call this at COUNTDOWN start or when "Test GCT" is pressed.
     * Pass logDir=null; if recording, call startRecordingLog() later.
     */
    fun start(logDir: File? = null) {
        if (!isInitialized) {
            Log.w(TAG, "Not initialized")
            return
        }

        // Reset everything
        ringBuffer.clear()
        windowBuffer.reset()
        model.reset()
        calibSamples.clear()
        baselineMagMean = 0f
        baselineMagVariance = 0f
        recentStepTimestamps.clear()
        consecutiveNoGaitWindows = 0
        sessionStartMs = System.currentTimeMillis()

        // Enter calibration state
        setState(PipelineState.CALIBRATING, "Calibrating… stand still")

        // Open log file immediately if provided (preview mode)
        if (logDir != null) {
            openLogFile(logDir)
        }

        Log.i(TAG, "Pipeline started → CALIBRATING")
    }

    /**
     * Attach a CSV log file to an already-running pipeline.
     * Called when recording actually starts (after countdown/calibration).
     */
    fun startRecordingLog(logDir: File) {
        openLogFile(logDir)
        Log.i(TAG, "Recording log attached")
    }

    fun stop() {
        setState(PipelineState.IDLE, "")
        try {
            logWriter?.close()
            logWriter = null
        } catch (e: Exception) {
            Log.e(TAG, "Error closing log", e)
        }
        Log.i(TAG, "Pipeline stopped. Windows: ${windowBuffer.windowCount}")
    }

    fun isActive(): Boolean = state != PipelineState.IDLE
    fun isReady(): Boolean = isInitialized

    fun release() {
        stop()
        if (isInitialized) {
            model.close()
            isInitialized = false
        }
    }

    fun getWindowCount(): Long = windowBuffer.windowCount

    // ═════════════════════════════════════════════════════════════════
    // Sensor Inputs
    // ═════════════════════════════════════════════════════════════════

    /**
     * Feed a step event from the Android step detector/counter.
     */
    fun onStepDetected(timestampMs: Long) {
        recentStepTimestamps.addLast(timestampMs)
        pruneOldSteps(timestampMs)
    }

    /**
     * Feed an accelerometer sample.
     *   CALIBRATING          → accumulate baseline stats + prime buffers
     *   READY_NO_GAIT/ACTIVE → buffer + window + gate + maybe infer
     */
    fun onSensorSample(timestampMs: Long, ax: Float, ay: Float, az: Float) {
        if (state == PipelineState.IDLE) return

        // Always push to ring buffer — even during calibration, so the
        // buffer is already full (375 samples > 250 window) when calibration
        // ends, eliminating the 2-second fill lag.
        ringBuffer.push(timestampMs, ax, ay, az)
        val windowReady = windowBuffer.onNewSample()

        if (state == PipelineState.CALIBRATING) {
            val mag = sqrt(ax * ax + ay * ay + az * az)
            handleCalibration(mag)
            return  // don't process windows during calibration
        }

        // Post-calibration: process window if ready
        if (windowReady) {
            processWindowGated(timestampMs)
        }
    }

    // ═════════════════════════════════════════════════════════════════
    // Calibration — trimmed-mean for outlier robustness
    // ═════════════════════════════════════════════════════════════════

    private fun handleCalibration(mag: Float) {
        calibSamples.add(mag)

        if (calibSamples.size >= CALIBRATION_SAMPLES) {
            // Sort and trim top/bottom 10% for robust statistics
            val sorted = calibSamples.sorted()
            val trimCount = (sorted.size * TRIM_FRACTION).toInt()
            val trimmed = sorted.subList(trimCount, sorted.size - trimCount)

            if (trimmed.isEmpty()) {
                // Fallback: use all samples
                computeBaselineFromList(calibSamples)
            } else {
                computeBaselineFromList(trimmed)
            }

            // Apply absolute minimum variance floor
            if (baselineMagVariance < MIN_ABSOLUTE_VARIANCE) {
                baselineMagVariance = MIN_ABSOLUTE_VARIANCE
            }

            Log.i(TAG, "Calibration done (trimmed-mean, ${calibSamples.size} samples): " +
                    "mean=%.3f, var=%.5f, threshold=%.5f".format(
                        baselineMagMean, baselineMagVariance,
                        VARIANCE_MULTIPLIER * baselineMagVariance
                    ))

            // Free calibration memory
            calibSamples.clear()
            calibSamples.trimToSize()

            setState(PipelineState.READY_NO_GAIT, "Waiting for walking…")
        }
    }

    private fun computeBaselineFromList(samples: List<Float>) {
        var sum = 0.0
        var sqSum = 0.0
        for (v in samples) {
            sum += v
            sqSum += v * v
        }
        val n = samples.size.toDouble()
        baselineMagMean = (sum / n).toFloat()
        baselineMagVariance = ((sqSum / n) - (baselineMagMean * baselineMagMean).toDouble()).toFloat()
            .coerceAtLeast(0f)
    }

    // ═════════════════════════════════════════════════════════════════
    // Activity-Gated Window Processing
    // ═════════════════════════════════════════════════════════════════

    private fun processWindowGated(timestampMs: Long) {
        try {
            val samples = ringBuffer.readLast(WINDOW_SIZE)
            if (samples.size < WINDOW_SIZE) return

            // Compute magnitude variance for this window
            val windowMagVariance = computeMagVariance(samples)

            // Count recent steps
            pruneOldSteps(timestampMs)
            val recentSteps = recentStepTimestamps.size

            // Activity gate decision
            val varianceThreshold = VARIANCE_MULTIPLIER * baselineMagVariance
            val varianceExceedsThreshold = windowMagVariance > varianceThreshold
            val enoughSteps = recentSteps >= MIN_STEPS_FOR_GAIT
            val isWalking = varianceExceedsThreshold && enoughSteps

            if (isWalking) {
                consecutiveNoGaitWindows = 0

                if (state != PipelineState.WALKING_ACTIVE) {
                    setState(PipelineState.WALKING_ACTIVE, "Walking detected")
                }

                // ── Measure end-to-end inference latency ──
                // Includes: signal processing (detrend + bandpass + normalize) + CNN forward pass
                val t0 = System.nanoTime()
                val processedData = signalProcessor.processWindow(samples)
                val result = model.predict(processedData)
                val latencyNs = System.nanoTime() - t0
                val latencyMs = latencyNs / 1_000_000f

                val windowIndex = windowBuffer.windowCount
                val resultWithLatency = result.copy(latencyMs = latencyMs)

                logPrediction(timestampMs, windowIndex, "WALKING",
                    result.rawGctMs, result.smoothedGctMs, latencyMs)
                listener?.onGctPrediction(resultWithLatency, windowIndex)

            } else {
                if (state == PipelineState.WALKING_ACTIVE) {
                    consecutiveNoGaitWindows++
                    if (consecutiveNoGaitWindows >= NO_GAIT_WINDOW_THRESHOLD) {
                        model.reset()
                        setState(PipelineState.READY_NO_GAIT, "Waiting for walking…")
                    } else {
                        // Hysteresis: still run inference during transition
                        val t0 = System.nanoTime()
                        val processedData = signalProcessor.processWindow(samples)
                        val result = model.predict(processedData)
                        val latencyMs = (System.nanoTime() - t0) / 1_000_000f
                        listener?.onGctPrediction(result.copy(latencyMs = latencyMs), windowBuffer.windowCount)
                    }
                } else {
                    logPrediction(timestampMs, windowBuffer.windowCount, "NO_GAIT", 0f, 0f, 0f)
                }
            }

        } catch (e: Exception) {
            Log.e(TAG, "Error processing window", e)
        }
    }

    // ═════════════════════════════════════════════════════════════════
    // Helpers
    // ═════════════════════════════════════════════════════════════════

    private fun computeMagVariance(samples: List<RingBuffer.Sample>): Float {
        var sum = 0.0
        var sqSum = 0.0
        for (s in samples) {
            val mag = sqrt((s.ax * s.ax + s.ay * s.ay + s.az * s.az).toDouble())
            sum += mag
            sqSum += mag * mag
        }
        val n = samples.size.toDouble()
        val mean = sum / n
        return (sqSum / n - mean * mean).toFloat().coerceAtLeast(0f)
    }

    private fun pruneOldSteps(nowMs: Long) {
        val cutoff = nowMs - STEP_WINDOW_MS
        while (recentStepTimestamps.isNotEmpty() && recentStepTimestamps.peekFirst()!! < cutoff) {
            recentStepTimestamps.pollFirst()
        }
    }

    private fun setState(newState: PipelineState, message: String) {
        if (state != newState) {
            state = newState
            listener?.onStateChanged(newState, message)
        }
    }

    private fun openLogFile(logDir: File) {
        try {
            if (!logDir.exists()) logDir.mkdirs()
            val ts = SimpleDateFormat("yyyyMMdd_HHmmss", Locale.US).format(Date())
            val logFile = File(logDir, "gct_session_${ts}.csv")
            logWriter = FileWriter(logFile)
            logWriter?.write("timestamp_ms,elapsed_ms,window_index,state,raw_gct_ms,smoothed_gct_ms,latency_ms\n")
            Log.i(TAG, "Log: ${logFile.absolutePath}")
        } catch (e: Exception) {
            Log.e(TAG, "Failed to create log", e)
        }
    }

    private fun logPrediction(timestampMs: Long, windowIndex: Long, state: String, raw: Float, smoothed: Float, latencyMs: Float = 0f) {
        logWriter?.let { w ->
            val elapsed = timestampMs - sessionStartMs
            w.write("$timestampMs,$elapsed,$windowIndex,$state,$raw,$smoothed,${String.format("%.2f", latencyMs)}\n")
            w.flush()
        }
    }
}
