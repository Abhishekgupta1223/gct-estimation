package com.gctestimation.accelrecorder

import android.os.Bundle
import android.os.Environment
import android.os.Handler
import android.os.Looper
import android.util.Log
import android.view.View
import android.widget.ProgressBar
import android.widget.TextView
import android.widget.Toast
import androidx.appcompat.app.AlertDialog
import androidx.appcompat.app.AppCompatActivity
import com.gctestimation.accelrecorder.gct.GctModel
import com.gctestimation.accelrecorder.gct.RingBuffer
import com.gctestimation.accelrecorder.gct.SignalProcessor
import com.gctestimation.accelrecorder.gct.WindowBuffer
import com.google.android.material.appbar.MaterialToolbar
import com.google.android.material.button.MaterialButton
import com.google.android.material.card.MaterialCardView
import org.json.JSONObject
import java.io.BufferedReader
import java.io.File
import java.io.FileReader
import java.io.FileWriter
import kotlin.math.sqrt

/**
 * CSV Replay Validation Activity.
 *
 * Replays a previously recorded CSV file through the same GCT estimation pipeline
 * (SignalProcessor + GctModel) used during live recording. Outputs per-window
 * predictions that can be compared with a Python reference script for numerical
 * validation.
 *
 * This is a critical engineering tool — not user-facing in normal operation.
 */
class CsvReplayActivity : AppCompatActivity() {

    companion object {
        private const val TAG = "CsvReplay"
    }

    // UI
    private lateinit var tvSelectedFile: TextView
    private lateinit var btnSelectFile: MaterialButton
    private lateinit var btnRunReplay: MaterialButton
    private lateinit var progressCard: MaterialCardView
    private lateinit var progressBar: ProgressBar
    private lateinit var tvProgress: TextView
    private lateinit var resultsCard: MaterialCardView
    private lateinit var tvResultWindows: TextView
    private lateinit var tvResultMeanGct: TextView
    private lateinit var tvResultStdGct: TextView
    private lateinit var tvResultMinGct: TextView
    private lateinit var tvResultMaxGct: TextView
    private lateinit var tvResultDuration: TextView
    private lateinit var btnExportResults: MaterialButton
    private lateinit var logCard: MaterialCardView
    private lateinit var tvLog: TextView

    // State
    private var selectedFile: File? = null
    private var isRunning = false
    private val handler = Handler(Looper.getMainLooper())

    // Pipeline components (created fresh for replay)
    private var signalProcessor: SignalProcessor? = null
    private var model: GctModel? = null

    // Results
    private val replayResults = mutableListOf<ReplayResult>()

    data class ReplayResult(
        val windowIndex: Int,
        val startSampleIndex: Int,
        val rawGctMs: Float,
        val smoothedGctMs: Float
    )

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_csv_replay)

        val toolbar = findViewById<MaterialToolbar>(R.id.toolbar)
        toolbar.setNavigationOnClickListener { finish() }

        bindViews()
        setupButtons()
    }

    override fun onDestroy() {
        super.onDestroy()
        model?.close()
    }

    private fun bindViews() {
        tvSelectedFile = findViewById(R.id.tvSelectedFile)
        btnSelectFile = findViewById(R.id.btnSelectFile)
        btnRunReplay = findViewById(R.id.btnRunReplay)
        progressCard = findViewById(R.id.progressCard)
        progressBar = findViewById(R.id.progressBar)
        tvProgress = findViewById(R.id.tvProgress)
        resultsCard = findViewById(R.id.resultsCard)
        tvResultWindows = findViewById(R.id.tvResultWindows)
        tvResultMeanGct = findViewById(R.id.tvResultMeanGct)
        tvResultStdGct = findViewById(R.id.tvResultStdGct)
        tvResultMinGct = findViewById(R.id.tvResultMinGct)
        tvResultMaxGct = findViewById(R.id.tvResultMaxGct)
        tvResultDuration = findViewById(R.id.tvResultDuration)
        btnExportResults = findViewById(R.id.btnExportResults)
        logCard = findViewById(R.id.logCard)
        tvLog = findViewById(R.id.tvLog)
    }

    private fun setupButtons() {
        btnSelectFile.setOnClickListener { showFilePicker() }
        btnRunReplay.setOnClickListener { runReplay() }
        btnExportResults.setOnClickListener { exportResults() }
    }

    // ─── File Selection ──────────────────────────────────────────────

    private fun showFilePicker() {
        val dir = getExternalFilesDir(Environment.DIRECTORY_DOCUMENTS) ?: return
        val rawDir = File(dir, "GaitLogger/raw")
        if (!rawDir.exists()) {
            Toast.makeText(this, "No recordings found", Toast.LENGTH_SHORT).show()
            return
        }

        val csvFiles = rawDir.listFiles { f -> f.extension == "csv" }
            ?.sortedByDescending { it.lastModified() }
            ?: emptyList()

        if (csvFiles.isEmpty()) {
            Toast.makeText(this, "No CSV recordings found", Toast.LENGTH_SHORT).show()
            return
        }

        val fileNames = csvFiles.map { it.name }.toTypedArray()
        AlertDialog.Builder(this)
            .setTitle("Select Recording CSV")
            .setItems(fileNames) { _, which ->
                selectedFile = csvFiles[which]
                tvSelectedFile.text = csvFiles[which].name
                tvSelectedFile.setTextColor(getColor(R.color.text_primary))
                btnRunReplay.isEnabled = true

                // Reset previous results
                resultsCard.visibility = View.GONE
                logCard.visibility = View.GONE
                progressCard.visibility = View.GONE
            }
            .setNegativeButton("Cancel", null)
            .show()
    }

    // ─── Replay Engine ───────────────────────────────────────────────

    private fun runReplay() {
        val file = selectedFile ?: return
        if (isRunning) return

        isRunning = true
        btnRunReplay.isEnabled = false
        btnSelectFile.isEnabled = false
        replayResults.clear()

        progressCard.visibility = View.VISIBLE
        resultsCard.visibility = View.GONE
        logCard.visibility = View.GONE
        progressBar.progress = 0

        // Run on background thread
        Thread {
            try {
                doReplay(file)
            } catch (e: Exception) {
                Log.e(TAG, "Replay failed", e)
                handler.post {
                    Toast.makeText(this, "Replay failed: ${e.message}", Toast.LENGTH_LONG).show()
                    isRunning = false
                    btnRunReplay.isEnabled = true
                    btnSelectFile.isEnabled = true
                }
            }
        }.start()
    }

    private fun doReplay(file: File) {
        val startTime = System.currentTimeMillis()

        // 1. Load config and initialize pipeline components
        val configJson = assets.open("gct_config.json").bufferedReader().use { it.readText() }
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
        val stride = winConfig.getInt("stride")
        val windowSize = winConfig.getInt("window_size")

        val postConfig = config.getJSONObject("postprocessing")
        val gctMin = postConfig.getDouble("gct_min_ms").toFloat()
        val gctMax = postConfig.getDouble("gct_max_ms").toFloat()
        val smoothingWindow = postConfig.getInt("smoothing_window")

        val processor = SignalProcessor(means, stds, sosSections, clipStd)

        // Close previous model if exists
        model?.close()
        val mdl = GctModel(this, config.getString("model_file"), gctMin, gctMax, smoothingWindow)
        model = mdl

        // 2. Read CSV data
        val samples = mutableListOf<RingBuffer.Sample>()
        BufferedReader(FileReader(file)).use { reader ->
            val header = reader.readLine() ?: return
            Log.i(TAG, "CSV header: $header")

            var line = reader.readLine()
            while (line != null) {
                val parts = line.split(",")
                if (parts.size >= 4) {
                    try {
                        val ts = parts[0].trim().toLong()
                        val ax = parts[1].trim().toFloat()
                        val ay = parts[2].trim().toFloat()
                        val az = parts[3].trim().toFloat()
                        samples.add(RingBuffer.Sample(ts, ax, ay, az))
                    } catch (e: NumberFormatException) {
                        // Skip malformed lines
                    }
                }
                line = reader.readLine()
            }
        }

        val totalSamples = samples.size
        Log.i(TAG, "Loaded $totalSamples samples from ${file.name}")

        handler.post {
            tvProgress.text = "0 / $totalSamples samples"
            progressBar.max = totalSamples
        }

        // 3. Replay through pipeline
        val ringBuffer = RingBuffer(windowSize + stride) // enough capacity
        val windowBuffer = WindowBuffer(windowSize, stride)
        mdl.reset()

        val logBuilder = StringBuilder()
        logBuilder.append(String.format("%-6s %-10s %-10s\n", "Win#", "Raw(ms)", "Smooth(ms)"))
        logBuilder.append("─".repeat(30)).append("\n")

        var windowIndex = 0

        for (i in samples.indices) {
            val s = samples[i]
            ringBuffer.push(s.timestampMs, s.ax, s.ay, s.az)

            if (windowBuffer.onNewSample()) {
                val windowSamples = ringBuffer.readLast(windowSize)
                if (windowSamples.size == windowSize) {
                    val processedData = processor.processWindow(windowSamples)
                    val result = mdl.predict(processedData)

                    replayResults.add(
                        ReplayResult(
                            windowIndex = windowIndex,
                            startSampleIndex = i - windowSize + 1,
                            rawGctMs = result.rawGctMs,
                            smoothedGctMs = result.smoothedGctMs
                        )
                    )

                    logBuilder.append(
                        String.format(
                            "%-6d %-10.1f %-10.1f\n",
                            windowIndex, result.rawGctMs, result.smoothedGctMs
                        )
                    )

                    windowIndex++
                }
            }

            // Update progress every 500 samples
            if (i % 500 == 0 || i == totalSamples - 1) {
                val progress = i + 1
                handler.post {
                    progressBar.progress = progress
                    tvProgress.text = "$progress / $totalSamples samples"
                }
            }
        }

        val elapsed = System.currentTimeMillis() - startTime

        // 4. Compute summary stats
        val rawValues = replayResults.map { it.rawGctMs }
        val meanGct = if (rawValues.isNotEmpty()) rawValues.average().toFloat() else 0f
        val stdGct = if (rawValues.size > 1) {
            val m = meanGct.toDouble()
            sqrt(rawValues.map { (it - m) * (it - m) }.average()).toFloat()
        } else 0f
        val minGct = rawValues.minOrNull() ?: 0f
        val maxGct = rawValues.maxOrNull() ?: 0f

        Log.i(TAG, "Replay complete: ${replayResults.size} windows, mean=${meanGct}ms, elapsed=${elapsed}ms")

        // 5. Update UI on main thread
        handler.post {
            isRunning = false
            btnRunReplay.isEnabled = true
            btnSelectFile.isEnabled = true

            progressBar.progress = totalSamples
            tvProgress.text = "Complete — $totalSamples samples processed"

            resultsCard.visibility = View.VISIBLE
            tvResultWindows.text = replayResults.size.toString()
            tvResultMeanGct.text = String.format("%.1f ms", meanGct)
            tvResultStdGct.text = String.format("%.1f ms", stdGct)
            tvResultMinGct.text = String.format("%.1f ms", minGct)
            tvResultMaxGct.text = String.format("%.1f ms", maxGct)
            tvResultDuration.text = "${elapsed}ms"

            logCard.visibility = View.VISIBLE
            tvLog.text = logBuilder.toString()
        }
    }

    // ─── Export ───────────────────────────────────────────────────────

    private fun exportResults() {
        if (replayResults.isEmpty()) {
            Toast.makeText(this, "No results to export", Toast.LENGTH_SHORT).show()
            return
        }

        try {
            val dir = getExternalFilesDir(Environment.DIRECTORY_DOCUMENTS)
            val replayDir = File(dir, "GaitLogger/replay_results")
            if (!replayDir.exists()) replayDir.mkdirs()

            val fileName = "replay_${selectedFile?.nameWithoutExtension ?: "unknown"}_${System.currentTimeMillis()}.csv"
            val outputFile = File(replayDir, fileName)

            FileWriter(outputFile).use { writer ->
                writer.write("window_index,start_sample,raw_gct_ms,smoothed_gct_ms\n")
                for (r in replayResults) {
                    writer.write("${r.windowIndex},${r.startSampleIndex},${r.rawGctMs},${r.smoothedGctMs}\n")
                }
            }

            Toast.makeText(this, "Exported: $fileName", Toast.LENGTH_LONG).show()
            Log.i(TAG, "Results exported to: ${outputFile.absolutePath}")
        } catch (e: Exception) {
            Toast.makeText(this, "Export failed: ${e.message}", Toast.LENGTH_SHORT).show()
            Log.e(TAG, "Export failed", e)
        }
    }
}
