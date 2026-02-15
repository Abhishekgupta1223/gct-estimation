package com.gctestimation.accelrecorder

import android.content.Context
import android.content.SharedPreferences
import org.json.JSONArray

/**
 * SubjectManager — Manages research subjects and per-subject session counters.
 *
 * Storage: SharedPreferences (lightweight, no Room needed)
 *   - "subjects"       → JSON array of subject IDs ["S01", "S02", ...]
 *   - "active_subject"  → currently selected subject ID
 *   - "session_{id}"    → next session number for subject {id}
 *
 * Subject IDs: S01, S02, ... (zero-padded, 2 digits)
 * Session IDs: T01, T02, ... (zero-padded, 2 digits, per-subject)
 */
class SubjectManager(context: Context) {

    private val prefs: SharedPreferences =
        context.getSharedPreferences("gait_logger_subjects", Context.MODE_PRIVATE)

    // ═══════════════════════════════════════════════════════════════════
    // Subjects
    // ═══════════════════════════════════════════════════════════════════

    /** Returns all subject IDs in order. */
    fun getSubjects(): List<String> {
        val json = prefs.getString("subjects", "[]") ?: "[]"
        val arr = JSONArray(json)
        return (0 until arr.length()).map { arr.getString(it) }
    }

    /** Add a new subject. No-op if already exists. */
    fun addSubject(id: String) {
        val subjects = getSubjects().toMutableList()
        if (id !in subjects) {
            subjects.add(id)
            saveSubjects(subjects)
        }
    }

    /** Delete a subject and its session counter. */
    fun deleteSubject(id: String) {
        val subjects = getSubjects().toMutableList()
        subjects.remove(id)
        saveSubjects(subjects)
        // Clear session counter
        prefs.edit().remove("session_$id").apply()
        // If this was the active subject, clear it
        if (getActiveSubject() == id) {
            prefs.edit().remove("active_subject").apply()
        }
    }

    /** Suggest the next available subject ID (e.g., S03 if S01, S02 exist). */
    fun getNextSubjectId(): String {
        val subjects = getSubjects()
        val maxNum = subjects.mapNotNull {
            it.removePrefix("S").toIntOrNull()
        }.maxOrNull() ?: 0
        return "S%02d".format(maxNum + 1)
    }

    private fun saveSubjects(subjects: List<String>) {
        val arr = JSONArray()
        subjects.forEach { arr.put(it) }
        prefs.edit().putString("subjects", arr.toString()).apply()
    }

    // ═══════════════════════════════════════════════════════════════════
    // Active Subject
    // ═══════════════════════════════════════════════════════════════════

    /** Get the currently active subject, or null if none selected. */
    fun getActiveSubject(): String? {
        return prefs.getString("active_subject", null)
    }

    /** Set the active subject. */
    fun setActiveSubject(id: String) {
        prefs.edit().putString("active_subject", id).apply()
    }

    // ═══════════════════════════════════════════════════════════════════
    // Sessions (per-subject)
    // ═══════════════════════════════════════════════════════════════════

    /** Get the next session ID for a subject (e.g., T01, T04). */
    fun getNextSessionId(subjectId: String): String {
        val next = prefs.getInt("session_$subjectId", 1)
        return "T%02d".format(next)
    }

    /** Increment the session counter after a successful recording. */
    fun incrementSession(subjectId: String) {
        val current = prefs.getInt("session_$subjectId", 1)
        prefs.edit().putInt("session_$subjectId", current + 1).apply()
    }

    /** Get the total number of completed sessions for a subject. */
    fun getSessionCount(subjectId: String): Int {
        return prefs.getInt("session_$subjectId", 1) - 1
    }

    /** Reset session counter to T01 for a subject. */
    fun resetSessions(subjectId: String) {
        prefs.edit().putInt("session_$subjectId", 1).apply()
    }

    /** Reset all session counters for all subjects. */
    fun resetAllSessions() {
        val editor = prefs.edit()
        getSubjects().forEach { id ->
            editor.putInt("session_$id", 1)
        }
        editor.apply()
    }
}
