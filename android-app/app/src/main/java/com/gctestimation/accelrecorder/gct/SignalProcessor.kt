package com.gctestimation.accelrecorder.gct

import kotlin.math.sqrt

/**
 * Signal processor matching the Python preprocessing pipeline exactly.
 *
 * ## Pipeline per Window (250 samples, 4 channels → normalized)
 *
 * ### 1. Detrend (remove per-channel mean)
 * Raw accelerometer data contains a DC offset (gravity ≈ 9.81 m/s² on the
 * vertical axis). Removing the mean ensures the bandpass filter starts from
 * a zero-centered signal, which prevents ringing artifacts at filter onset.
 *
 * ### 2. Butterworth Bandpass Filter (0.5–20 Hz, 4th order, SOS form)
 * - **0.5 Hz low cutoff** removes residual drift and very slow body sway
 * - **20 Hz high cutoff** eliminates sensor noise (human gait is < 15 Hz)
 * - **SOS (Second-Order Sections)** form is numerically more stable than
 *   transfer function (b, a) form, especially for higher-order filters
 * - **Forward-only** filtering (not zero-phase) is used because we run in
 *   real-time — we cannot look ahead. This matches Python's `sosfilt`,
 *   NOT `sosfiltfilt` (which would require the full signal upfront)
 * - **CRITICAL**: SOS coefficients are precomputed by scipy in Python and
 *   loaded from gct_config.json. Do NOT recompute them in Kotlin — floating
 *   point differences would break numerical equivalence with the training
 *   pipeline
 *
 * ### 3. Compute Magnitude Channel: √(ax² + ay² + az²)
 * Magnitude is orientation-invariant — it captures the total acceleration
 * regardless of phone placement angle. This is the 4th channel alongside
 * the three filtered axes.
 *
 * ### 4. Z-score Normalization Using Training Statistics
 * The CNN was trained on normalized data. We apply the same per-channel
 * mean/std from the training set to ensure input distribution matches
 * what the model expects. Without this, predictions would be meaningless.
 *
 * ### 5. Clip to ±clip_std (default ±5σ)
 * Extreme outliers (e.g., phone drops, sudden impacts) can produce values
 * far outside the training distribution. Clipping prevents these from
 * propagating through the CNN as saturated activations.
 */
class SignalProcessor(
    private val means: FloatArray,       // [ax_mean, ay_mean, az_mean, mag_mean]
    private val stds: FloatArray,        // [ax_std, ay_std, az_std, mag_std]
    private val sosSections: Array<DoubleArray>,  // each = [b0, b1, b2, a0, a1, a2]
    private val clipStd: Float = 5.0f
) {
    /**
     * Process a raw window of samples into a normalized (250, 4) array.
     *
     * @param samples List of RingBuffer.Sample (raw ax, ay, az in m/s²)
     * @return FloatArray of shape [250 * 4] in row-major order (250 rows × 4 channels)
     *         Channels: [ax, ay, az, mag] after detrend + bandpass + normalize
     */
    fun processWindow(samples: List<RingBuffer.Sample>): FloatArray {
        val n = samples.size
        require(n == 250) { "Window must be exactly 250 samples, got $n" }

        // Extract raw channels as doubles for filter precision
        val ax = DoubleArray(n) { samples[it].ax.toDouble() }
        val ay = DoubleArray(n) { samples[it].ay.toDouble() }
        val az = DoubleArray(n) { samples[it].az.toDouble() }

        // 1. Detrend (remove mean)
        detrend(ax)
        detrend(ay)
        detrend(az)

        // 2. Bandpass filter (forward-only SOS, matching Python's sosfilt)
        val axFilt = sosfilt(ax)
        val ayFilt = sosfilt(ay)
        val azFilt = sosfilt(az)

        // 3. Compute magnitude from filtered signals
        val mag = DoubleArray(n) { i ->
            sqrt(axFilt[i] * axFilt[i] + ayFilt[i] * ayFilt[i] + azFilt[i] * azFilt[i])
        }

        // 4 & 5. Z-score normalize + clip
        val result = FloatArray(n * 4)
        for (i in 0 until n) {
            val offset = i * 4
            result[offset + 0] = clip((axFilt[i].toFloat() - means[0]) / stds[0])
            result[offset + 1] = clip((ayFilt[i].toFloat() - means[1]) / stds[1])
            result[offset + 2] = clip((azFilt[i].toFloat() - means[2]) / stds[2])
            result[offset + 3] = clip((mag[i].toFloat() - means[3]) / stds[3])
        }

        return result
    }

    // ─── Internals ────────────────────────────────────────────────────

    private fun clip(value: Float): Float =
        value.coerceIn(-clipStd, clipStd)

    private fun detrend(data: DoubleArray) {
        var sum = 0.0
        for (v in data) sum += v
        val mean = sum / data.size
        for (i in data.indices) data[i] -= mean
    }

    /**
     * Apply cascaded SOS filter (forward-only).
     * Matches scipy.signal.sosfilt exactly.
     */
    private fun sosfilt(x: DoubleArray): DoubleArray {
        var signal = x.copyOf()
        for (section in sosSections) {
            signal = applySosSection(section, signal)
        }
        return signal
    }

    /**
     * Apply a single second-order section.
     * section = [b0, b1, b2, a0(=1), a1, a2]
     * Uses transposed Direct Form II (same as scipy).
     */
    private fun applySosSection(sec: DoubleArray, x: DoubleArray): DoubleArray {
        val b0 = sec[0]; val b1 = sec[1]; val b2 = sec[2]
        // sec[3] is a0 = 1.0 (always normalized)
        val a1 = sec[4]; val a2 = sec[5]

        val y = DoubleArray(x.size)
        var z1 = 0.0  // delay state 1
        var z2 = 0.0  // delay state 2

        for (i in x.indices) {
            val xi = x[i]
            val yi = b0 * xi + z1
            z1 = b1 * xi - a1 * yi + z2
            z2 = b2 * xi - a2 * yi
            y[i] = yi
        }
        return y
    }
}
