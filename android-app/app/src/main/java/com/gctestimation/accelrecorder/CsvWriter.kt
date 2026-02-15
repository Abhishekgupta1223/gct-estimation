package com.gctestimation.accelrecorder

import java.io.BufferedWriter
import java.io.File
import java.io.FileWriter
import java.io.IOException

/**
 * CsvWriter — Thread-safe CSV file writer for research-grade accelerometer data.
 *
 * Signal-only CSV schema (4 columns, NO metadata):
 *   timestamp_ms, ax, ay, az
 *
 * Example row:
 *   1707812345123,0.12,-9.71,0.45
 *
 * Design:
 *   - BufferedWriter for batched disk I/O
 *   - Synchronized write prevents interleaving from sensor thread
 *   - close() is idempotent
 *   - NO metadata in signal CSV — metadata goes to separate gait_metadata.csv
 */
class CsvWriter(file: File) {

    private var writer: BufferedWriter? = null
    private val lock = Any()

    init {
        try {
            writer = BufferedWriter(FileWriter(file, false))
            writer?.write("timestamp_ms,ax,ay,az")
            writer?.newLine()
            writer?.flush()
        } catch (e: IOException) {
            e.printStackTrace()
            writer = null
        }
    }

    /**
     * Append one accelerometer sample.
     *
     * @param timestampMs  System time in milliseconds
     * @param ax           X-axis acceleration (m/s²)
     * @param ay           Y-axis acceleration (m/s²)
     * @param az           Z-axis acceleration (m/s²)
     */
    fun writeRow(timestampMs: Long, ax: Float, ay: Float, az: Float): Boolean {
        synchronized(lock) {
            return try {
                writer?.let { w ->
                    w.write("$timestampMs,$ax,$ay,$az")
                    w.newLine()
                    true
                } ?: false
            } catch (e: IOException) {
                e.printStackTrace()
                false
            }
        }
    }

    /** Flush and close. Safe to call multiple times. */
    fun close() {
        synchronized(lock) {
            try {
                writer?.flush()
                writer?.close()
            } catch (e: IOException) {
                e.printStackTrace()
            } finally {
                writer = null
            }
        }
    }
}
