package com.gctestimation.accelrecorder

import android.view.LayoutInflater
import android.view.View
import android.view.ViewGroup
import android.widget.ImageView
import android.widget.TextView
import androidx.recyclerview.widget.RecyclerView

/**
 * SubjectAdapter — RecyclerView adapter for the Subjects list.
 */
class SubjectAdapter(
    private var subjects: List<String>,
    private val activeSubject: String?,
    private val subjectManager: SubjectManager,
    private val onSubjectClick: (String) -> Unit,
    private val onDeleteClick: (String) -> Unit
) : RecyclerView.Adapter<SubjectAdapter.VH>() {

    inner class VH(view: View) : RecyclerView.ViewHolder(view) {
        val tvSubjectId: TextView = view.findViewById(R.id.tvSubjectId)
        val tvSessionCount: TextView = view.findViewById(R.id.tvSessionCount)
        val tvActive: TextView = view.findViewById(R.id.tvActive)
        val btnDelete: ImageView = view.findViewById(R.id.btnDelete)
    }

    override fun onCreateViewHolder(parent: ViewGroup, viewType: Int): VH {
        val view = LayoutInflater.from(parent.context)
            .inflate(R.layout.item_subject, parent, false)
        return VH(view)
    }

    override fun onBindViewHolder(holder: VH, position: Int) {
        val subject = subjects[position]
        holder.tvSubjectId.text = subject

        val sessionCount = subjectManager.getSessionCount(subject)
        holder.tvSessionCount.text = holder.itemView.context.getString(
            R.string.subjects_sessions_format, sessionCount
        )

        holder.tvActive.visibility = if (subject == activeSubject) View.VISIBLE else View.GONE

        holder.itemView.setOnClickListener { onSubjectClick(subject) }
        holder.btnDelete.setOnClickListener { onDeleteClick(subject) }
    }

    override fun getItemCount() = subjects.size

    fun updateData(newSubjects: List<String>) {
        subjects = newSubjects
        notifyDataSetChanged()
    }
}
