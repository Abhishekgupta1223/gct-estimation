package com.gctestimation.accelrecorder

import android.os.Bundle
import android.view.View
import android.widget.EditText
import android.widget.TextView
import androidx.appcompat.app.AlertDialog
import androidx.appcompat.app.AppCompatActivity
import androidx.recyclerview.widget.LinearLayoutManager
import androidx.recyclerview.widget.RecyclerView
import com.google.android.material.appbar.MaterialToolbar
import com.google.android.material.floatingactionbutton.FloatingActionButton

/**
 * SubjectsActivity — Subject management screen.
 *
 * Features:
 *   - List all subjects with session counts
 *   - Tap to select as active subject
 *   - FAB to add new subject (auto-suggests next ID)
 *   - Delete with confirmation
 */
class SubjectsActivity : AppCompatActivity() {

    private lateinit var subjectManager: SubjectManager
    private lateinit var recyclerView: RecyclerView
    private lateinit var tvEmpty: TextView
    private lateinit var adapter: SubjectAdapter

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_subjects)

        subjectManager = SubjectManager(this)

        // Toolbar
        val toolbar = findViewById<MaterialToolbar>(R.id.toolbar)
        toolbar.setNavigationOnClickListener { finish() }

        // Views
        recyclerView = findViewById(R.id.recyclerView)
        tvEmpty = findViewById(R.id.tvEmpty)

        // RecyclerView
        recyclerView.layoutManager = LinearLayoutManager(this)
        adapter = SubjectAdapter(
            subjects = subjectManager.getSubjects(),
            activeSubject = subjectManager.getActiveSubject(),
            subjectManager = subjectManager,
            onSubjectClick = { subject -> selectSubject(subject) },
            onDeleteClick = { subject -> confirmDelete(subject) }
        )
        recyclerView.adapter = adapter

        // FAB
        findViewById<FloatingActionButton>(R.id.fabAdd).setOnClickListener { showAddDialog() }

        refreshList()
    }

    private fun selectSubject(subject: String) {
        subjectManager.setActiveSubject(subject)
        setResult(RESULT_OK)
        finish()
    }

    private fun showAddDialog() {
        val nextId = subjectManager.getNextSubjectId()
        val editText = EditText(this).apply {
            setText(nextId)
            setSelection(text.length)
            hint = getString(R.string.subjects_add_hint)
            setPadding(48, 32, 48, 16)
            setTextColor(resources.getColor(R.color.text_primary, theme))
            setHintTextColor(resources.getColor(R.color.text_secondary, theme))
        }

        AlertDialog.Builder(this)
            .setTitle(getString(R.string.subjects_add_title))
            .setView(editText)
            .setPositiveButton(getString(R.string.add)) { _, _ ->
                val id = editText.text.toString().trim().uppercase()
                if (id.isNotEmpty()) {
                    subjectManager.addSubject(id)
                    refreshList()
                }
            }
            .setNegativeButton(getString(R.string.cancel), null)
            .show()
    }

    private fun confirmDelete(subject: String) {
        AlertDialog.Builder(this)
            .setTitle(getString(R.string.subjects_delete_title))
            .setMessage(getString(R.string.subjects_delete_message, subject))
            .setPositiveButton(getString(R.string.delete)) { _, _ ->
                subjectManager.deleteSubject(subject)
                refreshList()
            }
            .setNegativeButton(getString(R.string.cancel), null)
            .show()
    }

    private fun refreshList() {
        val subjects = subjectManager.getSubjects()
        adapter = SubjectAdapter(
            subjects = subjects,
            activeSubject = subjectManager.getActiveSubject(),
            subjectManager = subjectManager,
            onSubjectClick = { selectSubject(it) },
            onDeleteClick = { confirmDelete(it) }
        )
        recyclerView.adapter = adapter

        tvEmpty.visibility = if (subjects.isEmpty()) View.VISIBLE else View.GONE
        recyclerView.visibility = if (subjects.isEmpty()) View.GONE else View.VISIBLE
    }
}
