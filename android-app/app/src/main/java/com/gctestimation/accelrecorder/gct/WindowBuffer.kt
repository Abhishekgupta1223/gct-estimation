package com.gctestimation.accelrecorder.gct

/**
 * Sliding window controller for overlapping accelerometer windows.
 *
 * ## Windowing Strategy
 * The GCT estimation CNN expects fixed-length input vectors of [windowSize]
 * samples (default 250 = 2 seconds at 125 Hz). Rather than waiting for
 * entirely new data each time, we use **overlapping** windows: after the
 * first full window, we only wait for [stride] new samples before forming
 * the next window. The older samples are reused from the ring buffer.
 *
 * ## Why 50% Overlap?
 * With windowSize=250 and stride=125, we get 50% overlap. This means:
 *   - **Higher temporal resolution** — a new prediction every 1 second
 *     instead of every 2 seconds
 *   - **Smoother output** — consecutive windows share half their data,
 *     reducing prediction jitter between successive estimates
 *   - **Moderate compute** — only 2 predictions per second; increasing
 *     overlap further (e.g. 75%) would quadruple the rate with diminishing
 *     accuracy gains
 *
 * ## First-Window Behavior
 * The very first window requires [windowSize] samples to fill completely.
 * All subsequent windows only need [stride] new samples, because the
 * ring buffer already holds the remaining overlap data.
 */
class WindowBuffer(
    private val windowSize: Int = 250,
    private val stride: Int = 125
) {
    private var samplesSinceLastEmit = 0
    private var totalSamples = 0L

    /** Number of windows emitted so far. */
    var windowCount = 0L
        private set

    /**
     * Called after each new sample is pushed to the ring buffer.
     * Returns true when enough new samples have accumulated to emit a window.
     */
    fun onNewSample(): Boolean {
        totalSamples++
        samplesSinceLastEmit++

        // First window needs windowSize samples, subsequent need stride
        val threshold = if (windowCount == 0L) windowSize else stride

        if (samplesSinceLastEmit >= threshold && totalSamples >= windowSize) {
            samplesSinceLastEmit = 0
            windowCount++
            return true
        }
        return false
    }

    fun reset() {
        samplesSinceLastEmit = 0
        totalSamples = 0
        windowCount = 0
    }
}
