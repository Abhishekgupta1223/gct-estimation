package com.gctestimation.accelrecorder.gct

/**
 * Fixed-capacity circular (ring) buffer for accelerometer samples.
 *
 * ## Why a Ring Buffer?
 * Accelerometer data arrives continuously at ~125 Hz. We need to look back
 * at the most recent 250 samples (2 seconds) to form a prediction window,
 * but we don't need to keep all historical data. A ring buffer provides:
 *   - **O(1) push** — new samples overwrite the oldest without allocation
 *   - **Bounded memory** — exactly [capacity] samples are stored at most
 *   - **O(n) readback** — readLast(n) copies the most recent n samples
 *
 * ## Capacity Choice
 * Default capacity = 500 samples = 4 seconds at 125 Hz. This is **double**
 * the 250-sample window size, ensuring we always have enough data even if
 * the consumer falls slightly behind the producer.
 *
 * ## Threading Model
 * All public methods are @Synchronized for safe single-producer (sensor
 * callback on SENSOR_THREAD) / single-consumer (pipeline processing) access.
 * This avoids a full ConcurrentLinkedQueue overhead while remaining safe.
 */
class RingBuffer(private val capacity: Int = 500) {

    data class Sample(
        val timestampMs: Long,
        val ax: Float,
        val ay: Float,
        val az: Float
    )

    private val buffer = arrayOfNulls<Sample>(capacity)
    private var head = 0       // next write position
    private var count = 0      // total samples written (for tracking new samples)
    private var totalPushed = 0L

    @Synchronized
    fun push(timestampMs: Long, ax: Float, ay: Float, az: Float) {
        buffer[head] = Sample(timestampMs, ax, ay, az)
        head = (head + 1) % capacity
        if (count < capacity) count++
        totalPushed++
    }

    /** How many samples are currently stored. */
    @Synchronized
    fun size(): Int = count

    /** Total number of samples ever pushed. */
    @Synchronized
    fun totalCount(): Long = totalPushed

    /**
     * Read the last [n] samples in chronological order.
     * Returns empty list if fewer than [n] samples are available.
     */
    @Synchronized
    fun readLast(n: Int): List<Sample> {
        if (n > count) return emptyList()
        val result = ArrayList<Sample>(n)
        val start = (head - n + capacity) % capacity
        for (i in 0 until n) {
            result.add(buffer[(start + i) % capacity]!!)
        }
        return result
    }

    @Synchronized
    fun clear() {
        head = 0
        count = 0
        totalPushed = 0
    }
}
