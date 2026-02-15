package com.gctestimation.accelrecorder

import android.content.res.ColorStateList
import android.view.LayoutInflater
import android.view.View
import android.view.ViewGroup
import android.widget.ImageView
import android.widget.TextView
import androidx.core.content.ContextCompat
import androidx.recyclerview.widget.RecyclerView
import java.io.File
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

/**
 * RecordingAdapter — RecyclerView adapter for CSV recording files.
 *
 * Parses filenames in the Phase-2 format:
 *   S01_T03_walking_20260213_130100_60s_125Hz.csv
 *   S01_T03_running_20260213_130100_45s_125Hz_partial.csv
 *
 * Also handles the Phase-1 format (legacy):
 *   gait_walking_20260213_130100_60s.csv
 *
 * Extracts: subject, trial, activity, date/time, duration, partial status.
 */
class RecordingAdapter(
    private var files: List<File>,
    private val onShareClick: (File) -> Unit,
    private val onDeleteClick: (File) -> Unit
) : RecyclerView.Adapter<RecordingAdapter.VH>() {

    private val displayDateFormat = SimpleDateFormat("yyyy-MM-dd HH:mm", Locale.US)
    private val parseDateFormat = SimpleDateFormat("yyyyMMdd_HHmmss", Locale.US)

    inner class VH(view: View) : RecyclerView.ViewHolder(view) {
        val tvFileName: TextView = view.findViewById(R.id.tvFileName)
        val tvMeta: TextView = view.findViewById(R.id.tvMeta)
        val tvDate: TextView = view.findViewById(R.id.tvDate)
        val ivActivityIcon: ImageView = view.findViewById(R.id.ivActivityIcon)
        val btnShare: ImageView = view.findViewById(R.id.btnShare)
        val btnDelete: ImageView = view.findViewById(R.id.btnDelete)
    }

    override fun onCreateViewHolder(parent: ViewGroup, viewType: Int): VH {
        val view = LayoutInflater.from(parent.context)
            .inflate(R.layout.item_recording, parent, false)
        return VH(view)
    }

    override fun onBindViewHolder(holder: VH, position: Int) {
        val file = files[position]
        val ctx = holder.itemView.context
        val name = file.nameWithoutExtension

        holder.tvFileName.text = file.name

        // Parse filename
        val parsed = parseFilename(name)

        // Meta line: subject · trial · activity · duration · [PARTIAL]
        val metaParts = mutableListOf<String>()
        if (parsed.subject.isNotEmpty()) metaParts.add(parsed.subject)
        if (parsed.trial.isNotEmpty()) metaParts.add(parsed.trial)
        metaParts.add(parsed.activityDisplay)
        if (parsed.duration.isNotEmpty()) metaParts.add(parsed.duration)
        if (parsed.isPartial) metaParts.add("PARTIAL")
        holder.tvMeta.text = metaParts.joinToString(" · ")

        if (parsed.isPartial) {
            holder.tvMeta.setTextColor(ContextCompat.getColor(ctx, R.color.state_incomplete))
        } else {
            holder.tvMeta.setTextColor(ContextCompat.getColor(ctx, R.color.text_secondary))
        }

        // Activity icon + color
        val (iconRes, tintRes) = when (parsed.activity) {
            "walking"   -> R.drawable.ic_walking to R.color.accent_walking
            "running"   -> R.drawable.ic_running to R.color.accent_running
            "free_walk" -> R.drawable.ic_free_walk to R.color.accent_free
            else        -> R.drawable.ic_free_walk to R.color.text_tertiary
        }
        holder.ivActivityIcon.setImageResource(iconRes)
        holder.ivActivityIcon.imageTintList =
            ColorStateList.valueOf(ContextCompat.getColor(ctx, tintRes))

        // Date — try to parse from filename, fall back to file modification time
        val dateText = if (parsed.dateStr.isNotEmpty()) {
            try {
                val date = parseDateFormat.parse(parsed.dateStr)
                if (date != null) displayDateFormat.format(date) else displayDateFormat.format(Date(file.lastModified()))
            } catch (_: Exception) {
                displayDateFormat.format(Date(file.lastModified()))
            }
        } else {
            displayDateFormat.format(Date(file.lastModified()))
        }
        holder.tvDate.text = dateText

        // Actions
        holder.btnShare.setOnClickListener { onShareClick(file) }
        holder.btnDelete.setOnClickListener { onDeleteClick(file) }
    }

    override fun getItemCount() = files.size

    fun updateData(newFiles: List<File>) {
        files = newFiles
        notifyDataSetChanged()
    }

    // ── Filename Parser ──────────────────────────────────────────────

    private data class ParsedFilename(
        val subject: String,         // "S01"
        val trial: String,           // "T03"
        val activity: String,        // "walking", "running", "free_walk"
        val activityDisplay: String, // "Walking", "Running", "Free Walk"
        val dateStr: String,         // "20260213_130100"
        val duration: String,        // "60s"
        val isPartial: Boolean       // true if _partial suffix
    )

    /**
     * Parse Phase-2 format: S01_T03_walking_20260213_130100_60s_125Hz[_partial]
     * Also handles: S01_T03_free_walk_20260213_130100_90s_125Hz[_partial]
     * Legacy Phase-1: gait_walking_20260213_130100_60s[_partial]
     */
    private fun parseFilename(name: String): ParsedFilename {
        val isPartial = name.endsWith("_partial")
        val cleanName = if (isPartial) name.removeSuffix("_partial") else name

        // Try Phase-2 format: S01_T03_{activity}_{date}_{time}_{dur}s_125Hz
        val phase2Activities = listOf("free_walk", "walking", "running")
        for (activityKey in phase2Activities) {
            // Pattern: {subject}_{trial}_{activity}_...
            val regex = Regex("^([A-Za-z0-9]+)_([A-Za-z0-9]+)_${Regex.escape(activityKey)}_(.+)$")
            val match = regex.find(cleanName)
            if (match != null) {
                val subject = match.groupValues[1]
                val trial = match.groupValues[2]
                val remainder = match.groupValues[3]  // "20260213_130100_60s_125Hz"
                val parts = remainder.split("_")
                val dateStr = if (parts.size >= 2) "${parts[0]}_${parts[1]}" else ""
                val duration = if (parts.size >= 3) parts[2] else ""

                return ParsedFilename(
                    subject, trial, activityKey,
                    activityDisplayName(activityKey),
                    dateStr, duration, isPartial
                )
            }
        }

        // Try Legacy Phase-1 format: gait_{activity}_{date}_{time}_{dur}s
        for (activityKey in phase2Activities) {
            val prefix = "gait_${activityKey}_"
            if (cleanName.startsWith(prefix)) {
                val remainder = cleanName.removePrefix(prefix)
                val parts = remainder.split("_")
                val dateStr = if (parts.size >= 2) "${parts[0]}_${parts[1]}" else ""
                val duration = if (parts.size >= 3) parts[2] else ""

                return ParsedFilename(
                    "", "", activityKey,
                    activityDisplayName(activityKey),
                    dateStr, duration, isPartial
                )
            }
        }

        // Fallback for unrecognized formats
        return ParsedFilename("", "", "unknown", name, "", "", isPartial)
    }

    private fun activityDisplayName(key: String): String = when (key) {
        "walking"   -> "Walking"
        "running"   -> "Running"
        "free_walk" -> "Free Walk"
        else        -> key
    }
}
