package com.gctestimation.accelrecorder

import android.content.Intent
import android.os.Bundle
import android.view.View
import android.widget.TextView
import android.widget.Toast
import androidx.appcompat.app.AlertDialog
import androidx.appcompat.app.AppCompatActivity
import androidx.core.content.FileProvider
import androidx.recyclerview.widget.LinearLayoutManager
import androidx.recyclerview.widget.RecyclerView
import com.google.android.material.appbar.MaterialToolbar
import java.io.File

/**
 * RecordingsActivity — Browse all recorded CSV files.
 *
 * Features:
 *   - List all CSV files sorted by date (newest first)
 *   - Share via FileProvider
 *   - Delete with confirmation
 */
class RecordingsActivity : AppCompatActivity() {

    private lateinit var recyclerView: RecyclerView
    private lateinit var tvEmpty: TextView
    private lateinit var adapter: RecordingAdapter

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_recordings)

        // Toolbar
        val toolbar = findViewById<MaterialToolbar>(R.id.toolbar)
        toolbar.setNavigationOnClickListener { finish() }

        // Views
        recyclerView = findViewById(R.id.recyclerView)
        tvEmpty = findViewById(R.id.tvEmpty)

        recyclerView.layoutManager = LinearLayoutManager(this)
        adapter = RecordingAdapter(
            files = getRecordingFiles(),
            onShareClick = { shareFile(it) },
            onDeleteClick = { confirmDelete(it) }
        )
        recyclerView.adapter = adapter

        refreshList()
    }

    private fun getRecordingFiles(): List<File> {
        val dir = getExternalFilesDir(android.os.Environment.DIRECTORY_DOCUMENTS) ?: return emptyList()
        val rawDir = File(dir, "GaitLogger/raw")
        if (!rawDir.exists()) return emptyList()
        return rawDir.listFiles { f -> f.extension == "csv" }
            ?.sortedByDescending { it.lastModified() }
            ?: emptyList()
    }

    private fun shareFile(file: File) {
        try {
            val uri = FileProvider.getUriForFile(
                this,
                "$packageName.fileprovider",
                file
            )
            val intent = Intent(Intent.ACTION_SEND).apply {
                type = "text/csv"
                putExtra(Intent.EXTRA_STREAM, uri)
                addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
            }
            startActivity(Intent.createChooser(intent, "Share recording"))
        } catch (e: Exception) {
            Toast.makeText(this, "Could not share file", Toast.LENGTH_SHORT).show()
        }
    }

    private fun confirmDelete(file: File) {
        AlertDialog.Builder(this)
            .setTitle(getString(R.string.recordings_delete_title))
            .setMessage(getString(R.string.recordings_delete_message, file.name))
            .setPositiveButton(getString(R.string.delete)) { _, _ ->
                file.delete()
                refreshList()
            }
            .setNegativeButton(getString(R.string.cancel), null)
            .show()
    }

    private fun refreshList() {
        val files = getRecordingFiles()
        adapter.updateData(files)
        tvEmpty.visibility = if (files.isEmpty()) View.VISIBLE else View.GONE
        recyclerView.visibility = if (files.isEmpty()) View.GONE else View.VISIBLE
    }
}
