package com.gctestimation.accelrecorder

import android.os.Build
import java.io.File
import java.io.FileWriter
import java.io.IOException

/**
 * SessionMetadata — Appends one row per recording to a single gait_metadata.csv file.
 *
 * CSV columns:
 *   filename, subject, trial, activity, duration_s, sampling_hz, samples, steps,
 *   timestamp, device_model, valid
 *
 * Example row:
 *   S01_T03_walking_20260213_091530_60s_125Hz.csv,S01,T03,walking,60,125,7250,94,
 *   2026-02-13T09:15:30,Samsung SM-A526B,true
 *
 * Design:
 *   - Single metadata file in GaitLogger/metadata/
 *   - Auto-creates header row on first write
 *   - Append mode — never overwrites previous data
 *   - Steps value comes from hardware step counter sensor
 */
object SessionMetadata {

    private const val HEADER =
        "filename,subject,trial,activity,duration_s,sampling_hz,samples,steps,timestamp,device_model,valid"

    /**
     * Append one session metadata row to gait_metadata.csv.
     *
     * @param metadataDir     The GaitLogger/metadata/ directory
     * @param signalFileName  Name of the signal CSV file (e.g., "S01_T03_walking_...csv")
     * @param subjectId       Subject identifier (e.g., "S01")
     * @param sessionId       Session/trial identifier (e.g., "T03")
     * @param activity        Activity label (e.g., "walking")
     * @param durationSec     Configured recording duration in seconds
     * @param samplingHz      Sampling rate in Hz
     * @param totalSamples    Total written (trimmed) samples
     * @param totalSteps      Total steps detected during recording
     * @param startTimestamp  ISO 8601 start time
     * @param isComplete      true if recording completed normally, false if emergency stopped
     */
    fun appendRow(
        metadataDir: File,
        signalFileName: String,
        subjectId: String,
        sessionId: String,
        activity: String,
        durationSec: Int,
        samplingHz: Int,
        totalSamples: Int,
        totalSteps: Int,
        startTimestamp: String,
        isComplete: Boolean
    ) {
        try {
            if (!metadataDir.exists()) metadataDir.mkdirs()

            val metaFile = File(metadataDir, "gait_metadata.csv")
            val needsHeader = !metaFile.exists() || metaFile.length() == 0L

            val deviceModel = "${Build.MANUFACTURER} ${Build.MODEL}"

            FileWriter(metaFile, true).use { writer ->
                if (needsHeader) {
                    writer.write(HEADER)
                    writer.write("\n")
                }
                // Escape device model in case it contains commas
                val escapedDevice = if (deviceModel.contains(",")) "\"$deviceModel\"" else deviceModel
                val row = listOf(
                    signalFileName,
                    subjectId,
                    sessionId,
                    activity,
                    durationSec.toString(),
                    samplingHz.toString(),
                    totalSamples.toString(),
                    totalSteps.toString(),
                    startTimestamp,
                    escapedDevice,
                    isComplete.toString()
                ).joinToString(",")
                writer.write(row)
                writer.write("\n")
            }
        } catch (e: IOException) {
            e.printStackTrace()
        } catch (e: Exception) {
            e.printStackTrace()
        }
    }
}
