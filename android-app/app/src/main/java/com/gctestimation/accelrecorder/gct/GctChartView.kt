package com.gctestimation.accelrecorder.gct

import android.content.Context
import android.graphics.*
import android.util.AttributeSet
import android.view.View

/**
 * Premium real-time GCT sparkline chart — dual-line visualization.
 *
 * ## What This Chart Shows
 * This view renders a rolling time-series of Ground Contact Time (GCT) values
 * as two overlaid lines, providing both the stable clinical metric and the
 * raw per-window detail:
 *
 * ### Smoothed Line (thick, bright green)
 * - Moving average of the last 5 raw CNN predictions
 * - Represents the **clinically meaningful** GCT — this is what a researcher
 *   or clinician would report (e.g., "subject's GCT during walking was ~310 ms")
 * - Smoothing reduces window-to-window jitter caused by slight variations in
 *   foot placement, sensor noise, or CNN prediction variance
 *
 * ### Raw Line (thin, semi-transparent blue)
 * - Direct CNN output from each individual 2-second window
 * - Shows the **per-window variability** — useful for diagnostic purposes,
 *   detecting gait irregularities, or evaluating model confidence
 * - High divergence between raw and smoothed lines suggests noisy conditions
 *
 * ### Gradient Fill
 * A vertical gradient beneath the smoothed line provides visual weight,
 * making trends easier to perceive at a glance.
 *
 * ### Latest Value Dot
 * A pulsing dot marks the most recent smoothed value, drawing attention to
 * the current state during live monitoring.
 *
 * ## Auto-Scaling
 * Y-axis bounds dynamically adapt to the data range with 12% padding,
 * ensuring the chart always uses available vertical space effectively.
 * Grid lines are placed at clean intervals (10, 25, 50, or 100 ms steps).
 */
class GctChartView @JvmOverloads constructor(
    context: Context,
    attrs: AttributeSet? = null,
    defStyleAttr: Int = 0
) : View(context, attrs, defStyleAttr) {

    companion object {
        private const val MAX_POINTS = 40
        private const val Y_MIN_DEFAULT = 180f
        private const val Y_MAX_DEFAULT = 400f
        private const val Y_PADDING_FRAC = 0.12f
    }

    // Data — parallel arrays for raw and smoothed
    private val smoothedValues = ArrayDeque<Float>(MAX_POINTS)
    private val rawValues = ArrayDeque<Float>(MAX_POINTS)

    private var yMin = Y_MIN_DEFAULT
    private var yMax = Y_MAX_DEFAULT

    // ─── Accent color ────────────────────────────────────────────────
    private val accentColor = Color.parseColor("#2EA043")
    private val rawColor = Color.parseColor("#5599BB")

    // ─── Paints ──────────────────────────────────────────────────────

    // Smoothed line — thick, bright accent
    private val smoothedLinePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeWidth = 3.5f
        strokeCap = Paint.Cap.ROUND
        strokeJoin = Paint.Join.ROUND
        color = accentColor
    }

    // Raw line — thin, semi-transparent blue
    private val rawLinePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeWidth = 1.5f
        strokeCap = Paint.Cap.ROUND
        strokeJoin = Paint.Join.ROUND
        color = Color.argb(100, 85, 153, 187)
        pathEffect = null
    }

    // Gradient fill below smoothed line
    private val fillPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.FILL
    }

    // Grid lines
    private val gridPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeWidth = 0.8f
        color = Color.argb(30, 128, 128, 128)
    }

    // Y-axis labels
    private val labelPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        textSize = 18f
        color = Color.argb(90, 160, 160, 160)
        typeface = Typeface.create(Typeface.MONOSPACE, Typeface.NORMAL)
    }

    // Latest value dot (smoothed)
    private val dotPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.FILL
        color = accentColor
    }

    // Outer ring of dot
    private val dotRingPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeWidth = 1.5f
        color = Color.argb(60, 46, 160, 67)
    }

    // "Waiting" text
    private val noDataPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        textSize = 24f
        color = Color.argb(60, 180, 180, 180)
        textAlign = Paint.Align.CENTER
        typeface = Typeface.create(Typeface.DEFAULT, Typeface.ITALIC)
    }

    // Legend text
    private val legendSmoothedPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        textSize = 17f
        color = accentColor
        typeface = Typeface.create(Typeface.DEFAULT, Typeface.NORMAL)
    }
    private val legendRawPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        textSize = 17f
        color = Color.argb(140, 85, 153, 187)
        typeface = Typeface.create(Typeface.DEFAULT, Typeface.NORMAL)
    }

    // Reusable paths
    private val smoothedPath = Path()
    private val rawPath = Path()
    private val fillPath = Path()

    // ═════════════════════════════════════════════════════════════════
    // Public API
    // ═════════════════════════════════════════════════════════════════

    /** Add both raw and smoothed values for the latest window. */
    fun addValue(smoothedGctMs: Float, rawGctMs: Float) {
        if (smoothedValues.size >= MAX_POINTS) smoothedValues.removeFirst()
        if (rawValues.size >= MAX_POINTS) rawValues.removeFirst()
        smoothedValues.addLast(smoothedGctMs)
        rawValues.addLast(rawGctMs)
        recalcBounds()
        invalidate()
    }

    /** Single-value overload for backward compat. */
    fun addValue(gctMs: Float) {
        addValue(gctMs, gctMs)
    }

    fun clear() {
        smoothedValues.clear()
        rawValues.clear()
        yMin = Y_MIN_DEFAULT
        yMax = Y_MAX_DEFAULT
        invalidate()
    }

    // ═════════════════════════════════════════════════════════════════
    // Drawing
    // ═════════════════════════════════════════════════════════════════

    override fun onDraw(canvas: Canvas) {
        super.onDraw(canvas)

        val w = width.toFloat()
        val h = height.toFloat()
        val padLeft = 34f   // space for Y-axis labels
        val padRight = 8f
        val padTop = 14f
        val padBottom = 6f
        val drawW = w - padLeft - padRight
        val drawH = h - padTop - padBottom

        if (drawW <= 0f || drawH <= 0f) return

        // Draw Y-axis grid lines and labels
        drawGrid(canvas, padLeft, padRight, padTop, drawW, drawH)

        // Draw legend in top-right
        drawLegend(canvas, w, padRight, padTop)

        // No data → show hint
        if (smoothedValues.size < 2) {
            canvas.drawText("waiting for gait…", w / 2f, h / 2f + 4f, noDataPaint)
            return
        }

        val n = smoothedValues.size
        val stepX = drawW / (MAX_POINTS - 1).toFloat()
        val startX = padLeft + drawW - (n - 1) * stepX  // right-aligned

        // Build raw path
        buildPath(rawPath, rawValues, n, startX, stepX, padTop, drawH)
        // Build smoothed path + fill
        buildPath(smoothedPath, smoothedValues, n, startX, stepX, padTop, drawH)
        buildFillPath(fillPath, smoothedValues, n, startX, stepX, padTop, drawH)

        // Gradient fill under smoothed line
        fillPaint.shader = LinearGradient(
            0f, padTop, 0f, padTop + drawH,
            Color.argb(55, 46, 160, 67),
            Color.argb(0, 46, 160, 67),
            Shader.TileMode.CLAMP
        )
        canvas.drawPath(fillPath, fillPaint)

        // Draw raw line first (behind)
        canvas.drawPath(rawPath, rawLinePaint)

        // Draw smoothed line on top
        canvas.drawPath(smoothedPath, smoothedLinePaint)

        // Dot on latest smoothed value
        val lastVal = smoothedValues.last()
        val lastFrac = ((lastVal - yMin) / (yMax - yMin)).coerceIn(0f, 1f)
        val lastX = startX + (n - 1) * stepX
        val lastY = padTop + drawH * (1f - lastFrac)
        canvas.drawCircle(lastX, lastY, 6f, dotRingPaint)
        canvas.drawCircle(lastX, lastY, 4f, dotPaint)
    }

    // ─── Drawing helpers ─────────────────────────────────────────────

    private fun buildPath(
        path: Path, values: ArrayDeque<Float>,
        n: Int, startX: Float, stepX: Float, padTop: Float, drawH: Float
    ) {
        path.reset()
        for (i in 0 until n) {
            val x = startX + i * stepX
            val frac = ((values.elementAt(i) - yMin) / (yMax - yMin)).coerceIn(0f, 1f)
            val y = padTop + drawH * (1f - frac)
            if (i == 0) path.moveTo(x, y) else path.lineTo(x, y)
        }
    }

    private fun buildFillPath(
        path: Path, values: ArrayDeque<Float>,
        n: Int, startX: Float, stepX: Float, padTop: Float, drawH: Float
    ) {
        path.reset()
        val bottom = padTop + drawH
        path.moveTo(startX, bottom)
        for (i in 0 until n) {
            val x = startX + i * stepX
            val frac = ((values.elementAt(i) - yMin) / (yMax - yMin)).coerceIn(0f, 1f)
            val y = padTop + drawH * (1f - frac)
            path.lineTo(x, y)
        }
        path.lineTo(startX + (n - 1) * stepX, bottom)
        path.close()
    }

    private fun drawGrid(
        canvas: Canvas,
        padLeft: Float, padRight: Float, padTop: Float,
        drawW: Float, drawH: Float
    ) {
        // Draw 3 horizontal grid lines with labels
        val gridValues = computeGridValues()
        for (gv in gridValues) {
            if (gv < yMin || gv > yMax) continue
            val frac = (gv - yMin) / (yMax - yMin)
            val y = padTop + drawH * (1f - frac)
            canvas.drawLine(padLeft, y, padLeft + drawW, y, gridPaint)
            canvas.drawText("${gv.toInt()}", 2f, y + 5f, labelPaint)
        }
    }

    private fun computeGridValues(): List<Float> {
        val range = yMax - yMin
        // Target ~3 grid lines
        val step = when {
            range > 200 -> 100f
            range > 100 -> 50f
            range > 40 -> 25f
            else -> 10f
        }
        val result = mutableListOf<Float>()
        var v = (yMin / step).toInt() * step + step
        while (v < yMax) {
            result.add(v)
            v += step
        }
        return result
    }

    private fun drawLegend(canvas: Canvas, w: Float, padRight: Float, padTop: Float) {
        if (smoothedValues.size < 2) return
        val x = w - padRight - 4f
        // Small legend: "● smoothed  ● raw"
        val smoothedLabel = "● smoothed"
        val rawLabel = "● raw"
        val rawW = legendRawPaint.measureText(rawLabel)
        val smoothedW = legendSmoothedPaint.measureText(smoothedLabel)
        canvas.drawText(rawLabel, x - rawW, padTop + 2f, legendRawPaint)
        canvas.drawText(smoothedLabel, x - rawW - 10f - smoothedW, padTop + 2f, legendSmoothedPaint)
    }

    // ─── Bounds ──────────────────────────────────────────────────────

    private fun recalcBounds() {
        if (smoothedValues.isEmpty() && rawValues.isEmpty()) {
            yMin = Y_MIN_DEFAULT; yMax = Y_MAX_DEFAULT; return
        }

        var dataMin = Float.MAX_VALUE
        var dataMax = Float.MIN_VALUE
        for (v in smoothedValues) { if (v < dataMin) dataMin = v; if (v > dataMax) dataMax = v }
        for (v in rawValues) { if (v < dataMin) dataMin = v; if (v > dataMax) dataMax = v }

        val range = (dataMax - dataMin).coerceAtLeast(30f)
        val pad = range * Y_PADDING_FRAC
        yMin = (dataMin - pad).coerceAtMost(Y_MIN_DEFAULT)
        yMax = (dataMax + pad).coerceAtLeast(yMin + 40f)
    }
}
