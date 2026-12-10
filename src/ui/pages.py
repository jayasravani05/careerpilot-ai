from __future__ import annotations

import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd
import streamlit as st

from src.agents.workflow import run_careerpilot_workflow
from src.config import AVAILABLE_GROQ_MODELS, get_config, get_groq_api_key
from src.evaluation import load_eval_dataset, run_rag_benchmark
from src.file_utils import (
    compute_text_hash,
    read_uploaded_file,
    sanitize_user_id,
    validate_document_text,
)
from src.interview_engine import build_final_interview_report
from src.models import (
    DifficultyLevel,
    GapAnalysisReport,
    InterviewMode,
    InterviewQuestion,
    InterviewReport,
    InterviewTurn,
    JDProfile,
    PipelineBenchmark,
    ProgressStatus,
    ResumeProfile,
    RoadmapItem,
    ScoreBreakdown,
    SkillMatchResult,
)
from src.persistence import PersistenceStore
from src.rag_engine import (
    build_vectorstore,
    clear_user_vectorstore,
    create_documents,
    create_structured_documents,
    run_career_coach,
    run_upgraded_rag,
    split_documents,
)
from src.roadmap_engine import recommend_next_actions
from src.ui.components import (
    plot_donut_gauge,
    plot_interview_dimensions,
    plot_mini_score_ring,
    plot_rag_benchmark_comparison,
    plot_role_vs_you_bars,
    plot_score_breakdown,
    plot_skill_radar,
    render_empty_state,
    render_skill_matrix_html,
    skill_matches_to_dataframe,
)
from src.ui.styles import esc, render_html, render_kpi_card, render_top_header, status_badge_html

SAMPLE_RESUME_PATH = Path("data/sample_resume.txt")
SAMPLE_JD_PATH = Path("data/sample_job_description.txt")


def _get_store() -> PersistenceStore:
    return PersistenceStore()


def _load_sample_texts() -> tuple[str, str]:
    res = SAMPLE_RESUME_PATH.read_text(encoding="utf-8") if SAMPLE_RESUME_PATH.exists() else ""
    jd = SAMPLE_JD_PATH.read_text(encoding="utf-8") if SAMPLE_JD_PATH.exists() else ""
    return res, jd


def _active_analysis() -> Optional[Dict[str, Any]]:
    return st.session_state.get("current_analysis")


def _llm_enabled() -> bool:
    return bool(st.session_state.get("use_llm", True)) and (
        get_groq_api_key(st.session_state.get("session_api_key")) is not None
    )


def _navigate_to(page_name: str) -> None:
    st.session_state["nav_page"] = page_name
    st.rerun()


def _persist_analysis_from_state(
    store: PersistenceStore,
    user_id: str,
    result_state: Dict[str, Any],
) -> Dict[str, Any]:
    resume_profile = ResumeProfile.model_validate(result_state["resume_profile"])
    jd_profile = JDProfile.model_validate(result_state["jd_profile"])
    skill_matches = [
        SkillMatchResult.model_validate(m) for m in result_state.get("skill_matches", [])
    ]
    score_breakdown = ScoreBreakdown.model_validate(result_state["score_breakdown"])
    gap_report = GapAnalysisReport.model_validate(result_state["gap_report"])
    roadmap_items = [
        RoadmapItem.model_validate(r) for r in result_state.get("roadmap_items", [])
    ]
    w_hash = result_state["workspace_hash"]

    store.save_analysis(
        user_id=user_id,
        workspace_hash=w_hash,
        resume_profile=resume_profile,
        jd_profile=jd_profile,
        skill_matches=skill_matches,
        score_breakdown=score_breakdown,
        gap_report=gap_report,
    )
    bundle = {
        "user_id": sanitize_user_id(user_id),
        "workspace_hash": w_hash,
        "role_title": jd_profile.role_title,
        "overall_score": score_breakdown.overall_score,
        "resume_profile": resume_profile,
        "jd_profile": jd_profile,
        "skill_matches": skill_matches,
        "score_breakdown": score_breakdown,
        "gap_report": gap_report,
        "roadmap_items": roadmap_items,
        "node_trace": result_state.get("node_trace", []),
        "tool_trace": result_state.get("tool_trace", []),
        "extraction_mode": result_state.get("extraction_mode", "deterministic"),
    }
    st.session_state["current_analysis"] = bundle
    return bundle


# ======================================================================
# 1. Dashboard (Inspired by Screenshot 1)
# ======================================================================
def render_dashboard_page() -> None:
    agentic_active = _llm_enabled()
    render_top_header(
        "Welcome to CareerPilot AI 👋",
        "Your Agentic AI Career Copilot for Skill Analysis, Learning and Interview Preparation.",
        accent_word="CareerPilot AI",
        right_badge_text="Agentic Mode: Active" if agentic_active else "Offline Deterministic Mode",
        right_badge_active=agentic_active,
    )

    store = _get_store()
    user_id = st.session_state["user_id"]
    analysis = _active_analysis()

    if not analysis:
        render_html("""
            <div class="cp-glass-purple">
                <div class="cp-card-title">🚀 Get Started with CareerPilot AI</div>
                <p style="color:#cbd5e1; margin:0 0 0.5rem 0;">
                    Upload your Resume and Job Description on <strong>Resume Analysis</strong>, or launch an instant
                    7-node LangGraph walkthrough using the included sample Generative AI Engineer dataset.
                </p>
            </div>
            """)
        b1, b2 = st.columns([1.4, 1])
        with b1:
            if st.button("Load Sample Resume & Run Agentic Analysis", type="primary", use_container_width=True):
                sample_res, sample_jd = _load_sample_texts()
                if not sample_res or not sample_jd:
                    st.error("Sample files not found in data/.")
                    return
                st.session_state["resume_text_area"] = sample_res
                st.session_state["jd_text_area"] = sample_jd
                st.session_state["active_resume_text"] = sample_res
                st.session_state["active_jd_text"] = sample_jd
                with st.spinner("Running LangGraph CareerPilot workflow (Resume → JD → Evidence → Gap → Roadmap)..."):
                    state = run_careerpilot_workflow(
                        sample_res,
                        sample_jd,
                        user_id=user_id,
                        task="full_analysis",
                        use_llm=agentic_active,
                        model_name=st.session_state["model_name"],
                        api_key=st.session_state.get("session_api_key"),
                        include_roadmap=True,
                    )
                    _persist_analysis_from_state(store, user_id, state)
                st.rerun()
        with b2:
            if st.button("Go to Resume Upload", use_container_width=True):
                _navigate_to("Resume Analysis")
        return

    score: ScoreBreakdown = analysis["score_breakdown"]
    matches: List[SkillMatchResult] = analysis["skill_matches"]
    gap: GapAnalysisReport = analysis["gap_report"]
    jd_profile: JDProfile = analysis["jd_profile"]
    res_profile: ResumeProfile = analysis["resume_profile"]
    w_hash: str = analysis["workspace_hash"]

    roadmap_items = store.load_roadmap_items(user_id, w_hash)
    rm_summary = recommend_next_actions(roadmap_items, jd_profile)
    sessions = store.list_interview_sessions(user_id, w_hash)

    verified_items = [m for m in matches if m.status == "Verified"]
    partial_items = [m for m in matches if m.status == "Partial"]
    missing_items = [m for m in matches if m.status == "Missing"]

    # Top Workspace Status Strip (3 Cards)
    s1, s2, s3 = st.columns(3)
    with s1:
        render_html(f"""
            <div class="cp-strip-card">
                <div>
                    <div class="cp-strip-label">🎯 Target Role</div>
                    <div class="cp-strip-val">{esc(jd_profile.role_title)}</div>
                </div>
                <span class="cp-badge badge-required">{esc(jd_profile.seniority)}</span>
            </div>
            """)
    with s2:
        render_html(f"""
            <div class="cp-strip-card">
                <div>
                    <div class="cp-strip-label">📄 Resume</div>
                    <div class="cp-strip-val">{len(res_profile.projects)} Projects • {len(res_profile.listed_skills)} Listed Skills</div>
                </div>
                <span class="cp-badge badge-verified">✓ Analyzed</span>
            </div>
            """)
    with s3:
        render_html(f"""
            <div class="cp-strip-card">
                <div>
                    <div class="cp-strip-label">💼 Job Description</div>
                    <div class="cp-strip-val">{len(jd_profile.requirements)} Extracted Requirements</div>
                </div>
                <span class="cp-badge badge-verified">✓ Indexed</span>
            </div>
            """)

    # Row 1: Explainable Match Score + Skill Summary (full main width — zero clipping)
    r1_l, r1_r = st.columns([1.35, 1.0])
    with r1_l:
        with st.container(border=True):
            render_html(
                '<div class="cp-card-title"><span>Explainable Match Score</span>'
                '<span style="font-size:0.74rem; color:#94a3b8;">Not an official ATS score</span></div>'
            )
            g_col, b_col = st.columns([0.95, 1.25])
            with g_col:
                st.plotly_chart(
                    plot_donut_gauge(score.overall_score, "Match", "#10b981", height=195),
                    use_container_width=True,
                )
            with b_col:
                render_html(
                    f"""
                    <div style="font-size:0.86rem; font-weight:700; color:#e2e8f0; margin-bottom:0.55rem;">
                        How this score is calculated
                    </div>
                    <div style="display:flex; justify-content:space-between; margin-bottom:0.42rem; font-size:0.84rem; gap:0.5rem;">
                        <span style="color:#34d399; white-space:nowrap;">● Skill Coverage (65%)</span>
                        <strong>{score.skill_coverage_score:.1f}%</strong>
                    </div>
                    <div style="display:flex; justify-content:space-between; margin-bottom:0.42rem; font-size:0.84rem; gap:0.5rem;">
                        <span style="color:#38bdf8; white-space:nowrap;">● Evidence Depth (20%)</span>
                        <strong>{score.evidence_depth_score:.1f}%</strong>
                    </div>
                    <div style="display:flex; justify-content:space-between; margin-bottom:0.55rem; font-size:0.84rem; gap:0.5rem;">
                        <span style="color:#a78bfa; white-space:nowrap;">● Role Alignment (15%)</span>
                        <strong>{score.role_alignment_score:.1f}%</strong>
                    </div>
                    <div style="border-top:1px solid rgba(148,163,184,0.2); padding-top:0.5rem; display:flex; justify-content:space-between; font-size:0.94rem;">
                        <strong>Total Match Score</strong>
                        <strong style="color:#34d399;">{score.overall_score:.1f}%</strong>
                    </div>
                    """
                )

    with r1_r:
        with st.container(border=True):
            render_html('<div class="cp-card-title"><span>Skill Summary</span></div>')
            v_examples = ", ".join(m.skill for m in verified_items[:3]) or "None yet"
            p_examples = ", ".join(m.skill for m in partial_items[:3]) or "None"
            m_examples = ", ".join(m.skill for m in missing_items[:3]) or "None"
            render_html(
                f"""
                <div class="cp-skill-row">
                    <div>
                        <div style="font-weight:700; color:#f8fafc;">✓ Verified Skills</div>
                        <div style="font-size:0.76rem; color:#94a3b8;">e.g., {esc(v_examples)}</div>
                    </div>
                    <span class="cp-count-pill count-verified">{len(verified_items)}</span>
                </div>
                <div class="cp-skill-row">
                    <div>
                        <div style="font-weight:700; color:#f8fafc;">◐ Partial Skills</div>
                        <div style="font-size:0.76rem; color:#94a3b8;">e.g., {esc(p_examples)}</div>
                    </div>
                    <span class="cp-count-pill count-partial">{len(partial_items)}</span>
                </div>
                <div class="cp-skill-row" style="margin-bottom:0.15rem;">
                    <div>
                        <div style="font-weight:700; color:#f8fafc;">✕ Missing Skills</div>
                        <div style="font-size:0.76rem; color:#94a3b8;">e.g., {esc(m_examples)}</div>
                    </div>
                    <span class="cp-count-pill count-missing">{len(missing_items)}</span>
                </div>
                """
            )

    # Row 2: Career Readiness Progress + Skill Coverage (Role vs You)
    r2_l, r2_r = st.columns([1.0, 1.35])
    with r2_l:
        with st.container(border=True):
            render_html('<div class="cp-card-title"><span>Career Readiness Progress</span></div>')
            total_i = rm_summary["total_items"]
            st.plotly_chart(
                plot_donut_gauge(float(rm_summary["completion_pct"]), "Completed", "#38bdf8", height=175),
                use_container_width=True,
            )
            render_html(
                f"""
                <div style="display:grid; grid-template-columns:repeat(3, 1fr); gap:0.45rem; text-align:center; margin-top:0.25rem;">
                    <div style="background:rgba(16,185,129,0.12); border:1px solid rgba(52,211,153,0.3); border-radius:8px; padding:0.4rem;">
                        <div style="font-size:0.72rem; color:#34d399; font-weight:700;">Completed</div>
                        <div style="font-size:0.95rem; font-weight:800; color:#f8fafc;">{rm_summary['completed_count']} / {total_i}</div>
                    </div>
                    <div style="background:rgba(56,189,248,0.12); border:1px solid rgba(56,189,248,0.3); border-radius:8px; padding:0.4rem;">
                        <div style="font-size:0.72rem; color:#38bdf8; font-weight:700;">In Progress</div>
                        <div style="font-size:0.95rem; font-weight:800; color:#f8fafc;">{rm_summary['in_progress_count']} / {total_i}</div>
                    </div>
                    <div style="background:rgba(148,163,184,0.12); border:1px solid rgba(148,163,184,0.28); border-radius:8px; padding:0.4rem;">
                        <div style="font-size:0.72rem; color:#cbd5e1; font-weight:700;">Not Started</div>
                        <div style="font-size:0.95rem; font-weight:800; color:#f8fafc;">{rm_summary['not_started_count']} / {total_i}</div>
                    </div>
                </div>
                <div style="font-size:0.78rem; color:#94a3b8; text-align:center; margin-top:0.45rem;">
                    ⏱ {rm_summary['remaining_hours']} hrs remaining across incomplete milestones
                </div>
                """
            )

    with r2_r:
        with st.container(border=True):
            render_html('<div class="cp-card-title"><span>Skill Coverage (Role vs You)</span></div>')
            st.plotly_chart(plot_role_vs_you_bars(matches), use_container_width=True)

    # Row 3: Agentic Copilot Pipeline (4-stage horizontal workflow)
    with st.container(border=True):
        render_html(
            """
            <div style="display:flex; align-items:center; justify-content:space-between; margin-bottom:0.55rem;">
                <div style="font-size:1.04rem; font-weight:800; color:#f8fafc;">🤖 Agentic Copilot Workflow</div>
                <span class="cp-badge badge-required">LangGraph Multi-Agent Pipeline</span>
            </div>
            """
        )
        plan_status = "Completed" if rm_summary["total_items"] > 0 and rm_summary["completed_count"] == rm_summary["total_items"] else "In Progress"
        int_status = f"{len(sessions)} Run(s)" if sessions else "Ready"
        steps = [
            ("1. Analyze", "Understand your resume & JD requirements.", "Done", "cp-agent-step-done", "badge-verified"),
            ("2. Match", f"Verify skill evidence ({score.overall_score:.0f}% score).", "Done", "cp-agent-step-done", "badge-verified"),
            ("3. Plan", "Build a JD-linked roadmap with mini-projects.", plan_status, "cp-agent-step-active", "badge-partial"),
            ("4. Interview", "Adaptive mock interview & rubric grading.", int_status, "", "badge-preferred"),
        ]
        scols = st.columns(4)
        for col, (st_title, st_desc, st_badge, step_cls, badge_cls) in zip(scols, steps):
            with col:
                render_html(
                    f"""
                    <div class="cp-agent-step {step_cls}" style="min-height:92px;">
                        <div style="display:flex; justify-content:space-between; align-items:center; gap:0.35rem;">
                            <strong style="font-size:0.88rem; color:#f8fafc;">{esc(st_title)}</strong>
                            <span class="cp-badge {badge_cls}">{esc(st_badge)}</span>
                        </div>
                        <div style="font-size:0.77rem; color:#94a3b8; margin-top:0.32rem;">
                            {esc(st_desc)}
                        </div>
                    </div>
                    """
                )

    # Row 4: Recent Agent Activity + Next Best Actions
    r3_l, r3_r = st.columns([1.15, 1.0])
    with r3_l:
        with st.container(border=True):
            render_html('<div class="cp-card-title"><span>Recent Agent Activity</span></div>')
            trace_nodes = analysis.get("node_trace", []) or [
                "Resume Analyzer Agent",
                "Job Description Analyzer Agent",
                "Skill Evidence Matching Agent",
                "Career Gap Analysis Agent",
                "Learning Roadmap Agent",
            ]
            activity_details = {
                "Resume Analyzer Agent": f"Extracted {len(res_profile.projects)} projects & {len(res_profile.listed_skills)} listed skills.",
                "Job Description Analyzer Agent": f"Identified {len(jd_profile.requirements)} requirements for {jd_profile.role_title}.",
                "Skill Evidence Matching Agent": f"Computed {score.overall_score:.1f}% match with section-level proof.",
                "Career Gap Analysis Agent": f"Flagged {len(missing_items)} missing & {len(partial_items)} partial skills.",
                "Learning Roadmap Agent": f"Prepared {rm_summary['total_items']} JD-linked learning milestones.",
            }
            for node in trace_nodes[:5]:
                detail = activity_details.get(node, "Executed via LangGraph state pipeline.")
                render_html(
                    f"""
                    <div style="display:flex; gap:0.55rem; align-items:flex-start; margin-bottom:0.5rem;">
                        <span style="color:#34d399; font-weight:800;">✓</span>
                        <div>
                            <div style="font-size:0.84rem; font-weight:700; color:#f8fafc;">{esc(node)}</div>
                            <div style="font-size:0.76rem; color:#94a3b8;">{esc(detail)}</div>
                        </div>
                    </div>
                    """
                )

    with r3_r:
        with st.container(border=True):
            render_html('<div class="cp-card-title"><span>Next Best Actions</span></div>')
            if st.button("🗺️ Continue Learning Roadmap  ›", use_container_width=True):
                _navigate_to("Career Roadmap")
            if st.button(f"🎙️ Take Mock Interview ({len(sessions)} done)  ›", use_container_width=True):
                _navigate_to("AI Mock Interview")
            if st.button("📊 View Detailed Skill Intelligence  ›", use_container_width=True):
                _navigate_to("Skill Intelligence")
            if st.button("🧪 Run RAGAS Benchmark  ›", use_container_width=True):
                _navigate_to("RAG Evaluation")

    render_html(
        f'<div class="cp-disclaimer"><strong>Executive Insight:</strong> {esc(gap.executive_summary)}</div>'
    )


# ======================================================================
# 2. Resume Analysis
# ======================================================================
def render_resume_analysis_page() -> None:
    analysis = _active_analysis()
    role_title = analysis["jd_profile"].role_title if analysis else ""
    render_top_header(
        "Resume & Job Description Analysis",
        "Run the 7-node LangGraph multi-agent workflow or compare with the preserved Traditional RAG baseline.",
        accent_word="Analysis",
        role_badge=role_title,
    )

    store = _get_store()
    user_id = st.session_state["user_id"]

    if st.button("Load Sample Resume & JD"):
        s_res, s_jd = _load_sample_texts()
        st.session_state["resume_text_area"] = s_res
        st.session_state["jd_text_area"] = s_jd
        st.rerun()

    col1, col2 = st.columns(2)
    with col1:
        with st.container(border=True):
            render_html("#### 📄 Candidate Resume")
            res_file = st.file_uploader(
                "Upload resume (.txt, .pdf, .docx)",
                type=["txt", "pdf", "docx"],
                key="cp_resume_upload",
            )
            if res_file is not None:
                res_sig = f"{res_file.name}:{getattr(res_file, 'size', 0)}"
                if st.session_state.get("last_res_file_sig") != res_sig:
                    try:
                        extracted = read_uploaded_file(res_file)
                        st.session_state["resume_text_area"] = extracted
                        st.session_state["last_res_file_sig"] = res_sig
                    except ValueError as exc:
                        st.error(str(exc))

            resume_text = st.text_area(
                "Resume Text",
                height=240,
                key="resume_text_area",
                placeholder="Paste resume text or upload a file above...",
            )

    with col2:
        with st.container(border=True):
            st.markdown("#### 💼 Target Job Description")
            jd_file = st.file_uploader(
                "Upload job description (.txt, .pdf, .docx)",
                type=["txt", "pdf", "docx"],
                key="cp_jd_upload",
            )
            if jd_file is not None:
                jd_sig = f"{jd_file.name}:{getattr(jd_file, 'size', 0)}"
                if st.session_state.get("last_jd_file_sig") != jd_sig:
                    try:
                        extracted_jd = read_uploaded_file(jd_file)
                        st.session_state["jd_text_area"] = extracted_jd
                        st.session_state["last_jd_file_sig"] = jd_sig
                    except ValueError as exc:
                        st.error(str(exc))

            jd_text = st.text_area(
                "Job Description Text",
                height=240,
                key="jd_text_area",
                placeholder="Paste job description text or upload a file above...",
            )

    b1, b2 = st.columns(2)
    with b1:
        run_agentic = st.button("🚀 Run Agentic CareerPilot Workflow", type="primary", use_container_width=True)
    with b2:
        build_rag_only = st.button("Build Vector Index Only (Traditional + Upgraded RAG)", use_container_width=True)

    if run_agentic or build_rag_only:
        try:
            clean_res = validate_document_text(resume_text, "Resume")
            clean_jd = validate_document_text(jd_text, "Job Description")
        except ValueError as exc:
            st.error(str(exc))
            return

        w_hash = compute_text_hash(f"{clean_res}\n---\n{clean_jd}")[:16]
        chunk_size = st.session_state.get("chunk_size", 800)
        chunk_overlap = st.session_state.get("chunk_overlap", 150)

        with st.status("Running CareerPilot AI Pipeline...", expanded=True) as status_box:
            if run_agentic:
                st.write("1/2 Orchestrating LangGraph agents (Resume → JD → Evidence → Gap → Roadmap)...")
                state = run_careerpilot_workflow(
                    clean_res,
                    clean_jd,
                    user_id=user_id,
                    task="full_analysis",
                    use_llm=_llm_enabled(),
                    model_name=st.session_state["model_name"],
                    api_key=st.session_state.get("session_api_key"),
                    include_roadmap=True,
                )
                _persist_analysis_from_state(store, user_id, state)

            if st.session_state.get("indexed_hash") != w_hash or build_rag_only:
                st.write("2/2 Building isolated ChromaDB indices (baseline + section-aware)...")
                base_docs = create_documents(clean_res, clean_jd, user_id=user_id, workspace_hash=w_hash)
                base_chunks = split_documents(base_docs, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
                base_vs = build_vectorstore(base_chunks, user_id=user_id, workspace_hash=w_hash, mode="baseline")

                up_docs = create_structured_documents(clean_res, clean_jd, user_id=user_id, workspace_hash=w_hash)
                up_chunks = split_documents(up_docs, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
                up_vs = build_vectorstore(up_chunks, user_id=user_id, workspace_hash=w_hash, mode="upgraded")

                st.session_state["baseline_vs"] = base_vs
                st.session_state["upgraded_vs"] = up_vs
                st.session_state["indexed_hash"] = w_hash
            else:
                st.write("2/2 Reusing cached ChromaDB indices for current documents.")

            st.session_state["active_resume_text"] = clean_res
            st.session_state["active_jd_text"] = clean_jd
            status_box.update(label="Pipeline complete!", state="complete", expanded=False)

        if run_agentic:
            st.success("Agentic workflow & isolated RAG indices completed!")
            st.rerun()
        else:
            st.success("Isolated vector indices built and ready for Traditional & Upgraded RAG Q&A.")

    analysis = _active_analysis()
    if analysis:
        res_prof: ResumeProfile = analysis["resume_profile"]
        jd_prof: JDProfile = analysis["jd_profile"]

        p1, p2 = st.columns(2)
        with p1:
            with st.container(border=True):
                st.markdown("#### Parsed Resume Profile")
                st.caption(f"Level: {res_prof.candidate_level} | Extraction: {analysis.get('extraction_mode', 'N/A')}")
                st.write("**Listed Skills:**", ", ".join(res_prof.listed_skills) or "None detected")
                st.write("**Demonstrated Skills (Projects/Exp):**", ", ".join(res_prof.demonstrated_skills) or "None proven")
                with st.expander("Parsed Resume Sections"):
                    for sec, txt in res_prof.sections.items():
                        st.markdown(f"**{sec}**")
                        st.text(txt)

        with p2:
            with st.container(border=True):
                st.markdown("#### Parsed Job Description")
                st.caption(f"Target Role: {jd_prof.role_title} | Seniority: {jd_prof.seniority}")
                st.write(f"**Extracted Requirements:** {len(jd_prof.requirements)}")
                for r in jd_prof.responsibilities[:5]:
                    st.markdown(f"- {r}")

        with st.expander("LangGraph Execution & Tool-Calling Trace"):
            trace_nodes = analysis.get("node_trace", [])
            if trace_nodes:
                st.write("**Executed Nodes:** " + " → ".join(trace_nodes))
            for tc in analysis.get("tool_trace", []):
                st.markdown(f"- `{tc['agent']}` invoked `{tc['tool']}` — {tc['summary']}")

    if st.session_state.get("baseline_vs") or st.session_state.get("upgraded_vs"):
        with st.container(border=True):
            st.markdown("#### Ask Career Questions (Traditional RAG vs Upgraded Section-Aware RAG)")
            rag_mode = st.radio(
                "Pipeline Mode",
                ["Upgraded Section-Aware RAG", "Traditional RAG (Baseline)"],
                horizontal=True,
            )
            quick_qs = [
                "How well does this resume match the job description?",
                "What are the missing skills for this role?",
                "Which skills are only listed vs practically demonstrated?",
                "Suggest 3 projects to bridge the skill gaps.",
            ]
            selected_q = st.selectbox("Quick Questions", quick_qs)
            custom_q = st.text_input("Or ask a custom question")
            final_q = custom_q.strip() if custom_q.strip() else selected_q

            if st.button("Ask RAG Assistant", type="primary"):
                if not get_groq_api_key(st.session_state.get("session_api_key")):
                    st.error("GROQ_API_KEY is required for live RAG generation. Configure it in Settings or .env.")
                else:
                    with st.spinner(f"Running {rag_mode}..."):
                        try:
                            if rag_mode == "Traditional RAG (Baseline)":
                                ans, sources = run_career_coach(
                                    st.session_state["baseline_vs"],
                                    st.session_state.get("active_resume_text", ""),
                                    st.session_state.get("active_jd_text", ""),
                                    final_q,
                                    model=st.session_state["model_name"],
                                    api_key=st.session_state.get("session_api_key"),
                                )
                            else:
                                ans, sources = run_upgraded_rag(
                                    st.session_state["upgraded_vs"],
                                    final_q,
                                    user_id=user_id,
                                    model=st.session_state["model_name"],
                                    api_key=st.session_state.get("session_api_key"),
                                    k_per_type=st.session_state.get("k_per_type", 3),
                                )
                            st.markdown("##### Response")
                            st.write(ans)
                            with st.expander(f"Retrieved Context ({len(sources)} chunks)"):
                                for idx, d in enumerate(sources, 1):
                                    st.caption(f"Chunk {idx}: {d.metadata}")
                                    st.text(d.page_content[:900])
                        except Exception as exc:
                            st.error(f"RAG generation error: {exc}")


# ======================================================================
# 3. Skill Intelligence (Inspired by Screenshot 2)
# ======================================================================
def render_skill_intelligence_page() -> None:
    analysis = _active_analysis()
    role_title = analysis["jd_profile"].role_title if analysis else ""
    render_top_header(
        "Skill Intelligence",
        "Explainable skill matching with resume evidence, confidence levels, and actionable recommendations.",
        accent_word="Intelligence",
        role_badge=role_title,
    )

    if not analysis:
        render_empty_state("Run an analysis in Dashboard or Resume Analysis first.")
        return

    matches: List[SkillMatchResult] = analysis["skill_matches"]
    score: ScoreBreakdown = analysis["score_breakdown"]

    # Filter Bar
    f1, f2, f3 = st.columns([1.4, 1.0, 1.0])
    with f1:
        search_q = st.text_input("Search skill", placeholder="Search skill (e.g., Python, RAG, LangChain)...")
    with f2:
        status_filter = st.multiselect(
            "Status Filter",
            ["Verified", "Partial", "Missing"],
            default=["Verified", "Partial", "Missing"],
        )
    with f3:
        prio_filter = st.multiselect(
            "Priority Filter",
            ["Required", "Preferred"],
            default=["Required", "Preferred"],
        )

    filtered = [
        m
        for m in matches
        if m.status in status_filter
        and m.priority in prio_filter
        and (not search_q.strip() or search_q.strip().lower() in m.skill.lower())
    ]

    # Top Row: Match Score Donut + Breakdown Bars (Left) & How Score Is Calculated (Right)
    top_l, top_r = st.columns([1.45, 1.0])
    with top_l:
        with st.container(border=True):
            render_html('<div class="cp-card-title"><span>Scoring Breakdown</span></div>')
            g_col, b_col = st.columns([0.85, 1.3])
            with g_col:
                st.plotly_chart(
                    plot_donut_gauge(score.overall_score, "Match Score", "#10b981", height=205),
                    use_container_width=True,
                )
            with b_col:
                st.plotly_chart(plot_score_breakdown(score), use_container_width=True)

    with top_r:
        with st.container(border=True):
            render_html('<div class="cp-card-title"><span>🧮 How the Score is Calculated</span></div>')
            render_html(f"""
                <div style="font-size:0.84rem; color:#cbd5e1; line-height:1.5;">
                    <div style="margin-bottom:0.4rem;">✓ <strong>Required vs Preferred:</strong> Required skills carry weight <code>1.0</code>; Preferred skills carry weight <code>0.5</code>.</div>
                    <div style="margin-bottom:0.4rem;">✓ <strong>Evidence Points:</strong> Verified = <code>1.0</code>, Partial = <code>0.5</code>, Missing = <code>0.0</code>.</div>
                    <div style="margin-bottom:0.4rem;">✓ <strong>Earned Weight:</strong> <code>{score.earned_weight} / {score.total_weight}</code> ({score.skill_coverage_score:.1f}% coverage).</div>
                    <div style="margin-bottom:0.4rem;">✓ <strong>Weighted Formula:</strong> <code>0.65×Coverage + 0.20×EvidenceDepth + 0.15×RoleAlignment</code> = <strong style="color:#34d399;">{score.overall_score:.1f}%</strong></div>
                </div>
                <div class="cp-disclaimer" style="margin-top:0.55rem;">{esc(score.disclaimer)}</div>
                """)

    # Middle Row: Skill Radar + AI Insight side-by-side
    mid_l, mid_r = st.columns([1.15, 1.0])
    with mid_l:
        with st.container(border=True):
            render_html('<div class="cp-card-title"><span>Skill Radar: You vs. Job Requirement</span></div>')
            st.plotly_chart(plot_skill_radar(matches), use_container_width=True)
    with mid_r:
        render_html("""
            <div class="cp-glass-purple">
                <div style="font-weight:800; color:#e9d5ff; margin-bottom:0.4rem;">✨ AI Insight</div>
                <div class="cp-insight">
                    <strong>A skill listed in the resume is not automatically considered proven.</strong>
                </div>
                <div style="font-size:0.84rem; color:#cbd5e1; line-height:1.5; margin-top:0.5rem;">
                    CareerPilot verifies every requirement against concrete evidence in <em>Projects</em> and
                    <em>Experience</em>. Skills appearing only in a passive Skills list or basic prototypes are marked
                    <strong>Partial</strong> until backed by applied implementation.
                </div>
            </div>
            """)

    # Full-width Explainable Skill Match Matrix (zero horizontal clipping)
    render_skill_matrix_html(filtered)
    with st.expander("Export / Tabular Data"):
        st.dataframe(skill_matches_to_dataframe(filtered), use_container_width=True, hide_index=True)


# ======================================================================
# 4. Career Roadmap (Inspired by Screenshot 3)
# ======================================================================
def _render_roadmap_card(
    item: RoadmapItem,
    user_id: str,
    w_hash: str,
    store: PersistenceStore,
) -> None:
    progress_options: List[ProgressStatus] = ["Not Started", "In Progress", "Completed"]
    pct = 100 if item.progress_status == "Completed" else (50 if item.progress_status == "In Progress" else 0)

    with st.container(border=True):
        h1, h2 = st.columns([2.2, 1.0])
        with h1:
            render_html(f"**#{item.priority_rank} {item.skill}** &nbsp; {status_badge_html(item.current_status)}")
        with h2:
            st.caption(f"⏱ {item.estimated_hours}h")

        render_html(f'<div style="font-size:0.82rem; color:#cbd5e1; margin-bottom:0.4rem;">'
            f'<strong>Why it matters:</strong> {esc(item.why_required)}</div>')
        if item.practical_assignments:
            render_html(f'<div style="font-size:0.81rem; color:#94a3b8;"><strong>Assignment:</strong> {esc(item.practical_assignments[0])}</div>')
        render_html(f'<div style="font-size:0.81rem; color:#a5b4fc; margin-top:0.25rem;"><strong>Mini-Project:</strong> {esc(item.mini_project)}</div>')
        render_html(f'<div style="font-size:0.79rem; color:#34d399; margin-top:0.25rem;"><strong>Completion Criteria:</strong> {esc(item.completion_criteria)}</div>')

        st.progress(pct / 100.0)
        new_status = st.selectbox(
            "Progress Status",
            progress_options,
            index=progress_options.index(item.progress_status),
            key=f"rm_status_{w_hash}_{item.item_id}",
        )
        with st.expander("Objectives & Notes"):
            for obj in item.learning_objectives:
                render_html(f"- {obj}")
            new_notes = st.text_input(
                "Notes / Repo Link",
                value=item.notes,
                key=f"rm_notes_{w_hash}_{item.item_id}",
            )

        if new_status != item.progress_status or new_notes != item.notes:
            store.update_roadmap_progress(
                user_id, w_hash, item.item_id, new_status, notes=new_notes
            )
            st.toast(f"Saved progress for {item.skill}: {new_status}")
            st.rerun()


def render_career_roadmap_page() -> None:
    analysis = _active_analysis()
    role_title = analysis["jd_profile"].role_title if analysis else ""
    render_top_header(
        "Career Roadmap",
        "A personalized, JD-linked hands-on learning plan to close your verified skill gaps.",
        accent_word="Roadmap",
        role_badge=role_title,
    )

    if not analysis:
        render_empty_state("Run an analysis first to generate your personalized roadmap.")
        return

    store = _get_store()
    user_id = st.session_state["user_id"]
    w_hash = analysis["workspace_hash"]
    jd_profile: JDProfile = analysis["jd_profile"]
    resume_profile: ResumeProfile = analysis["resume_profile"]
    skill_matches: List[SkillMatchResult] = analysis["skill_matches"]

    items = store.load_roadmap_items(user_id, w_hash)
    if not items and analysis.get("roadmap_items"):
        items = analysis["roadmap_items"]
        store.save_roadmap_items(user_id, w_hash, items, preserve_existing_progress=True)

    if not items:
        st.success("All extracted JD skills are already Verified! No skill-gap roadmap items required.")
        return

    summary = recommend_next_actions(items, jd_profile)
    next_focus_list: List[RoadmapItem] = summary["next_focus_items"]  # type: ignore[assignment]
    top_next = next_focus_list[0] if next_focus_list else None

    # Top 4 KPI + AI Next Action Row
    k1, k2, k3, k4 = st.columns([1.0, 0.85, 1.0, 1.65])
    with k1:
        render_kpi_card("Target Role", jd_profile.role_title, jd_profile.seniority)
    with k2:
        render_kpi_card("Skill Gaps", f"{summary['total_items']}", "From Resume vs JD")
    with k3:
        render_kpi_card(
            "Roadmap Progress",
            f"{summary['completion_pct']}%",
            f"{summary['completed_count']}/{summary['total_items']} completed • {summary['remaining_hours']}h left",
        )
    with k4:
        next_msg = (
            f"Prioritize <strong>{esc(top_next.skill)}</strong> ({esc(top_next.progress_status)}, ~{top_next.estimated_hours}h): {esc(top_next.mini_project[:115])}..."
            if top_next
            else "All milestones completed! Run a mock interview to test your readiness."
        )
        render_html(
            f"""
            <div class="cp-glass-purple" style="padding:0.85rem 1rem;">
                <div style="font-size:0.84rem; font-weight:800; color:#e9d5ff; margin-bottom:0.25rem;">
                    ✨ AI Next Action (Recommended)
                </div>
                <div style="font-size:0.82rem; color:#e2e8f0; line-height:1.4;">
                    {next_msg}
                </div>
            </div>
            """)

    # Controls Bar
    v_col, r_col = st.columns([2.2, 1.0])
    with v_col:
        view_mode = st.radio(
            "Roadmap View",
            ["Kanban View", "Timeline / List View"],
            horizontal=True,
            label_visibility="collapsed",
        )
    with r_col:
        if st.button("🔄 Refresh Roadmap from Incomplete Skills", use_container_width=True):
            with st.spinner("Running Learning Roadmap Agent..."):
                state = run_careerpilot_workflow(
                    st.session_state.get("active_resume_text", ""),
                    st.session_state.get("active_jd_text", ""),
                    user_id=user_id,
                    task="roadmap_refresh",
                    use_llm=_llm_enabled(),
                    model_name=st.session_state["model_name"],
                    api_key=st.session_state.get("session_api_key"),
                    extra_state={
                        "workspace_hash": w_hash,
                        "resume_profile": resume_profile.model_dump(),
                        "jd_profile": jd_profile.model_dump(),
                        "skill_matches": [m.model_dump() for m in skill_matches],
                    },
                )
            st.success("Roadmap refreshed while preserving your completed progress!")
            st.rerun()

    if view_mode == "Kanban View":
        not_started = [i for i in items if i.progress_status == "Not Started"]
        in_progress = [i for i in items if i.progress_status == "In Progress"]
        completed = [i for i in items if i.progress_status == "Completed"]

        col_ns, col_ip, col_done = st.columns(3)
        with col_ns:
            render_html(f'<div class="cp-kanban-head kh-not"><span>○ Not Started</span><span>{len(not_started)}</span></div>')
            for item in not_started:
                _render_roadmap_card(item, user_id, w_hash, store)
            if not not_started:
                st.caption("No items waiting to start.")

        with col_ip:
            render_html(f'<div class="cp-kanban-head kh-prog"><span>◐ In Progress</span><span>{len(in_progress)}</span></div>')
            for item in in_progress:
                _render_roadmap_card(item, user_id, w_hash, store)
            if not in_progress:
                st.caption("Move a skill to 'In Progress' to track active study.")

        with col_done:
            render_html(f'<div class="cp-kanban-head kh-done"><span>✓ Completed</span><span>{len(completed)}</span></div>')
            for item in completed:
                _render_roadmap_card(item, user_id, w_hash, store)
            if completed:
                st.success(f"🏆 {len(completed)} milestone(s) completed! Keep closing remaining skill gaps.")
            else:
                st.caption("Completed skills will appear here.")
    else:
        status_filter = st.selectbox("Filter Milestones", ["All", "Not Started", "In Progress", "Completed"])
        for item in items:
            if status_filter == "All" or item.progress_status == status_filter:
                _render_roadmap_card(item, user_id, w_hash, store)

    # Bottom Plan Overview Stepper
    with st.container(border=True):
        render_html('<div class="cp-card-title"><span>📅 Plan Overview</span></div>')
        step_cols = st.columns(min(6, len(items)))
        for idx, item in enumerate(items[:6]):
            with step_cols[idx]:
                badge = "badge-verified" if item.progress_status == "Completed" else ("badge-partial" if item.progress_status == "In Progress" else "badge-preferred")
                render_html(f"""
                    <div style="border:1px solid rgba(99,102,241,0.28); border-radius:10px; padding:0.55rem; text-align:center;">
                        <div style="font-size:0.75rem; font-weight:700; color:#f8fafc;">Step {item.priority_rank}</div>
                        <div style="font-size:0.78rem; color:#cbd5e1; margin:0.18rem 0;">{esc(item.skill[:18])}</div>
                        <span class="cp-badge {badge}">{esc(item.progress_status)}</span>
                    </div>
                    """)


# ======================================================================
# 5. Adaptive AI Mock Interview (Inspired by Screenshot 4)
# ======================================================================
def render_mock_interview_page() -> None:
    analysis = _active_analysis()
    role_title = analysis["jd_profile"].role_title if analysis else ""
    render_top_header(
        "AI Mock Interview",
        "Role-specific, adaptive interview with semantic AI feedback and performance analytics.",
        accent_word="Interview",
        role_badge=role_title,
        right_badge_text="Adaptive Mode: ON",
        right_badge_active=True,
    )

    if not analysis:
        render_empty_state("Run a Resume Analysis first so interview questions match your resume and target JD.")
        return

    store = _get_store()
    user_id = st.session_state["user_id"]
    w_hash = analysis["workspace_hash"]
    resume_profile: ResumeProfile = analysis["resume_profile"]
    jd_profile: JDProfile = analysis["jd_profile"]
    skill_matches: List[SkillMatchResult] = analysis["skill_matches"]

    # Controls Row
    c1, c2, c3, c4 = st.columns([1.15, 1.0, 1.35, 1.2])
    with c1:
        mode: InterviewMode = st.selectbox(  # type: ignore[assignment]
            "Interview Mode", ["Technical", "Project-Based", "HR"]
        )
    with c2:
        start_diff: DifficultyLevel = st.selectbox(  # type: ignore[assignment]
            "Initial Difficulty", ["medium", "easy", "hard"]
        )
    with c3:
        skill_choices = ["Auto (Target Gaps)"] + [m.skill for m in skill_matches]
        selected_focus = st.selectbox("Focus Skill", skill_choices)
        focus_arg = None if selected_focus == "Auto (Target Gaps)" else selected_focus
    with c4:
        st.write("")
        st.write("")
        if st.button("🚀 Start New Interview", type="primary", use_container_width=True):
            with st.spinner("Interview Prep Agent crafting first adaptive question..."):
                state = run_careerpilot_workflow(
                    "",
                    "",
                    user_id=user_id,
                    task="interview_question",
                    use_llm=_llm_enabled(),
                    model_name=st.session_state["model_name"],
                    api_key=st.session_state.get("session_api_key"),
                    interview_mode=mode,
                    current_difficulty=start_diff,
                    extra_state={
                        "workspace_hash": w_hash,
                        "resume_profile": resume_profile.model_dump(),
                        "jd_profile": jd_profile.model_dump(),
                        "skill_matches": [m.model_dump() for m in skill_matches],
                        "interview_history": [],
                        "focus_skill": focus_arg,
                    },
                )
                first_q = InterviewQuestion.model_validate(state["active_question"])
                sess_id = f"int_{uuid.uuid4().hex[:10]}"
                store.create_interview_session(
                    session_id=sess_id,
                    user_id=user_id,
                    workspace_hash=w_hash,
                    mode=mode,
                    difficulty=start_diff,
                    first_question=first_q,
                )
                st.session_state["active_interview_id"] = sess_id
            st.rerun()

    sessions = store.list_interview_sessions(user_id, w_hash)
    if not sessions:
        st.info("Click **Start New Interview** above to launch an adaptive mock interview.")
        return

    session_labels = {
        s["session_id"]: f"{s['mode']} ({s['turns_count']} Qs | diff={s['current_difficulty']} | {s['updated_at'][:16]})"
        for s in sessions
    }
    current_id = st.session_state.get("active_interview_id")
    if current_id not in session_labels:
        current_id = sessions[0]["session_id"]
    chosen_id = st.selectbox(
        "Interview Session History",
        list(session_labels.keys()),
        index=list(session_labels.keys()).index(current_id),
        format_func=lambda sid: session_labels[sid],
    )
    st.session_state["active_interview_id"] = chosen_id

    sess = store.load_interview_session(chosen_id)
    if not sess:
        return

    active_q: Optional[InterviewQuestion] = sess["active_question"]
    turns: List[InterviewTurn] = sess["turns"]
    final_report: Optional[InterviewReport] = sess["final_report"]

    # Main 2-Column Layout matching Screenshot 4
    left_col, right_col = st.columns([1.45, 1.0])

    with left_col:
        if active_q:
            with st.container(border=True):
                render_html(f"""
                    <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:0.6rem;">
                        <div>
                            <strong style="font-size:1rem; color:#f8fafc;">🤖 Adaptive Interview Agent</strong>
                            <span class="cp-badge badge-verified" style="margin-left:0.4rem;">● Active</span>
                        </div>
                        <span class="cp-badge badge-required">Question #{len(turns) + 1}</span>
                    </div>
                    <div style="background:rgba(30,41,59,0.55); border:1px solid rgba(99,102,241,0.28); border-radius:12px; padding:0.95rem; margin-bottom:0.75rem;">
                        <div style="margin-bottom:0.5rem;">
                            <span class="cp-badge badge-required">Q{len(turns) + 1}</span>
                            {status_badge_html(active_q.difficulty)}
                            {status_badge_html(active_q.mode)}
                            <span class="badge-source">{esc(active_q.target_skill)}</span>
                        </div>
                        <div style="font-size:1.05rem; font-weight:650; color:#f8fafc; line-height:1.45;">
                            {esc(active_q.question_text)}
                        </div>
                        <div style="font-size:0.8rem; color:#94a3b8; margin-top:0.55rem;">
                            <strong>Focus:</strong> {esc(', '.join(active_q.expected_focus))}
                        </div>
                    </div>
                    """)

                ans_text = st.text_area(
                    "Type your answer here...",
                    height=165,
                    key=f"ans_{sess['session_id']}_{len(turns)}",
                    placeholder="Explain your architecture, reasoning, trade-offs, and concrete examples...",
                    label_visibility="collapsed",
                )

                b_sub, b_rep = st.columns([1.6, 1.0])
                with b_sub:
                    if st.button("➤ Submit Answer & Adapt Next Question", type="primary", use_container_width=True):
                        if not ans_text.strip():
                            st.error("Please enter an answer before submitting.")
                        else:
                            with st.spinner("Performance Evaluator grading answer & adapting difficulty..."):
                                state = run_careerpilot_workflow(
                                    "",
                                    "",
                                    user_id=user_id,
                                    task="interview_evaluate",
                                    use_llm=_llm_enabled(),
                                    model_name=st.session_state["model_name"],
                                    api_key=st.session_state.get("session_api_key"),
                                    continue_interview=True,
                                    interview_mode=sess["mode"],
                                    current_difficulty=sess["current_difficulty"],
                                    extra_state={
                                        "workspace_hash": w_hash,
                                        "resume_profile": resume_profile.model_dump(),
                                        "jd_profile": jd_profile.model_dump(),
                                        "skill_matches": [m.model_dump() for m in skill_matches],
                                        "interview_history": [t.model_dump() for t in turns],
                                        "active_question": active_q.model_dump(),
                                        "user_answer": ans_text,
                                    },
                                )
                                new_turn = InterviewTurn.model_validate(state["interview_history"][-1])
                                next_q = (
                                    InterviewQuestion.model_validate(state["active_question"])
                                    if state.get("active_question")
                                    else None
                                )
                                store.save_interview_turn(
                                    sess["session_id"],
                                    new_turn,
                                    state.get("current_difficulty", sess["current_difficulty"]),
                                    next_q,
                                )
                            st.rerun()
                with b_rep:
                    if st.button("📋 Generate Final Report", use_container_width=True):
                        if not turns:
                            st.warning("Answer at least one question first.")
                        else:
                            with st.spinner("Compiling Final Performance Report..."):
                                rep = build_final_interview_report(
                                    sess["session_id"],
                                    sess["mode"],
                                    turns,
                                    use_llm=_llm_enabled(),
                                    model=st.session_state["model_name"],
                                    api_key=st.session_state.get("session_api_key"),
                                )
                                store.save_interview_report(sess["session_id"], rep)
                            st.rerun()

        # Bottom Workflow Card matching Screenshot 4
        with st.container(border=True):
            render_html('<div class="cp-card-title"><span>🔗 LangGraph Interview Agent Workflow</span>'
                '<span class="cp-badge badge-required">LangGraph Powered</span></div>')
            w1, w2, w3, w4 = st.columns(4)
            wf_steps = [
                ("1. Analyze", "Read resume, JD & past answers.", "#38bdf8"),
                ("2. Ask", "Generate role-grounded question.", "#a78bfa"),
                ("3. Evaluate", "Grade depth, clarity & correctness.", "#34d399"),
                ("4. Adapt", "Adjust difficulty & target gaps.", "#818cf8"),
            ]
            for col, (t, d, clr) in zip((w1, w2, w3, w4), wf_steps):
                with col:
                    render_html(f"""
                        <div style="border:1px solid {clr}55; background:rgba(15,23,42,0.75); border-radius:10px; padding:0.65rem; text-align:center;">
                            <div style="font-weight:750; color:{clr}; font-size:0.86rem;">{t}</div>
                            <div style="font-size:0.74rem; color:#94a3b8; margin-top:0.2rem;">{d}</div>
                        </div>
                        """)

    with right_col:
        # Interview Progress & Question History
        with st.container(border=True):
            target_qs = max(5, len(turns) + 1)
            render_html(f'<div class="cp-card-title"><span>Interview Progress</span>'
                f'<span style="font-size:0.8rem; color:#94a3b8;">{len(turns)} Answered</span></div>')
            st.progress(min(1.0, len(turns) / target_qs))

            render_html("**Question History**")
            for t in turns[-4:]:
                render_html(
                    f"""
                    <div class="cp-skill-row" style="padding:0.45rem 0.65rem;">
                        <div style="font-size:0.8rem; color:#e2e8f0;">
                            <span style="color:#34d399;">✓</span> <strong>Q{t.turn_index}</strong> {esc(t.question.target_skill)}
                        </div>
                        <span class="cp-badge badge-verified">{t.evaluation.overall_score:.1f}/10</span>
                    </div>
                    """)
            if active_q:
                render_html(f"""
                    <div class="cp-skill-row" style="padding:0.45rem 0.65rem; border-color:rgba(139,92,246,0.5);">
                        <div style="font-size:0.8rem; color:#e2e8f0;">
                            <span style="color:#a78bfa;">●</span> <strong>Q{len(turns) + 1}</strong> {esc(active_q.target_skill)}
                        </div>
                        <span class="cp-badge badge-required">Current</span>
                    </div>
                    """)

        # Performance Analytics (4 Circular Rings)
        with st.container(border=True):
            render_html('<div class="cp-card-title"><span>Performance Analytics (So Far)</span></div>')
            if turns:
                n = len(turns)
                depth_avg = sum(t.evaluation.technical_depth for t in turns) / n
                clarity_avg = sum(t.evaluation.clarity for t in turns) / n
                rel_avg = sum(t.evaluation.relevance for t in turns) / n
                corr_avg = sum(t.evaluation.correctness for t in turns) / n
                rc1, rc2 = st.columns(2)
                with rc1:
                    st.plotly_chart(plot_mini_score_ring(depth_avg, "Depth", "#10b981"), use_container_width=True)
                with rc2:
                    st.plotly_chart(plot_mini_score_ring(clarity_avg, "Clarity", "#38bdf8"), use_container_width=True)
                rc3, rc4 = st.columns(2)
                with rc3:
                    st.plotly_chart(plot_mini_score_ring(rel_avg, "Relevance", "#a78bfa"), use_container_width=True)
                with rc4:
                    st.plotly_chart(plot_mini_score_ring(corr_avg, "Correctness", "#34d399"), use_container_width=True)
            else:
                st.caption("Submit your first answer to view live 4-dimension performance rings.")

        # Latest Evaluation / Final Summary Card
        if final_report or turns:
            with st.container(border=True):
                render_html('<div class="cp-card-title"><span>Interview Summary</span></div>')
                if final_report:
                    st.success(final_report.summary)
                    strengths = final_report.strengths[:3]
                    weaknesses = (final_report.weaknesses + final_report.knowledge_gaps)[:3]
                    revisions = final_report.revision_topics[:3]
                else:
                    last_ev = turns[-1].evaluation
                    st.info(f"**Latest Feedback ({last_ev.overall_score}/10):** {last_ev.feedback}")
                    strengths = last_ev.strengths[:3]
                    weaknesses = last_ev.knowledge_gaps[:3]
                    revisions = [last_ev.recommended_focus] if last_ev.recommended_focus else []

                if strengths:
                    render_html('<span class="cp-badge badge-verified">Strengths</span>')
                    for s in strengths:
                        render_html(f"- {s}")
                if weaknesses:
                    render_html('<span class="cp-badge badge-missing">Knowledge Gaps</span>')
                    for w in weaknesses:
                        render_html(f"- {w}")
                if revisions:
                    render_html('<span class="cp-badge badge-required">Revision Topics</span>')
                    for r in revisions:
                        render_html(f"- {r}")


# ======================================================================
# 6. RAG Evaluation & Benchmarking
# ======================================================================
def render_rag_evaluation_page() -> None:
    render_top_header(
        "RAG Evaluation & Benchmarking",
        "Live RAGAS comparison between Traditional RAG and Upgraded Section-Aware RAG. Unavailable metrics are never plotted as zero.",
        accent_word="Benchmarking",
    )

    store = _get_store()
    user_id = st.session_state["user_id"]

    try:
        dataset = load_eval_dataset()
    except Exception as exc:
        st.error(f"Could not load evaluation dataset: {exc}")
        return

    with st.expander(f"Curated Evaluation Dataset ({len(dataset)} test cases)"):
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "ID": row["id"],
                        "Question": row["question"],
                        "Expected Reference Answer": row["ground_truth"],
                    }
                    for row in dataset
                ]
            ),
            use_container_width=True,
            hide_index=True,
        )

    c_num, c_btn = st.columns([1, 2])
    with c_num:
        sample_count = st.slider("Test questions to evaluate", 2, len(dataset), min(4, len(dataset)))
    with c_btn:
        st.write("")
        run_eval = st.button("🧪 Run Live RAG Benchmark (Traditional vs Upgraded)", type="primary", use_container_width=True)

    if run_eval:
        s_res, s_jd = _load_sample_texts()
        resume_input = st.session_state.get("active_resume_text") or s_res
        jd_input = st.session_state.get("active_jd_text") or s_jd
        with st.spinner("Executing live retrieval, generation, and RAGAS evaluation..."):
            run_id, trad, upg = run_rag_benchmark(
                resume_input,
                jd_input,
                user_id=user_id,
                max_samples=sample_count,
                chunk_size=st.session_state.get("chunk_size", 800),
                chunk_overlap=st.session_state.get("chunk_overlap", 150),
                model=st.session_state["model_name"],
                api_key=st.session_state.get("session_api_key"),
            )
            store.save_eval_run(run_id, user_id, trad, upg)
            st.session_state["latest_eval"] = {
                "run_id": run_id,
                "traditional": trad,
                "upgraded": upg,
            }

    eval_bundle = st.session_state.get("latest_eval") or store.load_latest_eval_run(user_id)
    if not eval_bundle:
        render_empty_state(
            "No benchmark has been executed yet. Click **Run Live RAG Benchmark** above to measure actual results."
        )
        return

    trad: PipelineBenchmark = eval_bundle["traditional"]
    upg: PipelineBenchmark = eval_bundle["upgraded"]

    with st.container(border=True):
        render_html('<div class="cp-card-title"><span>Measured Benchmark Summary</span></div>')
        rows = []
        trad_map = {m.metric_name: m for m in trad.metrics}
        upg_map = {m.metric_name: m for m in upg.metrics}
        for m_name in trad_map:
            tm = trad_map[m_name]
            um = upg_map.get(m_name)
            rows.append(
                {
                    "Metric": m_name,
                    "Traditional RAG": f"{tm.score:.4f}" if (tm.available and tm.score is not None) else "Unavailable",
                    "Upgraded RAG": f"{um.score:.4f}" if (um and um.available and um.score is not None) else "Unavailable",
                    "Status / Notes": um.note if um else tm.note,
                }
            )
        rows.append(
            {
                "Metric": "Avg Latency (sec)",
                "Traditional RAG": f"{trad.avg_latency_sec:.3f}s",
                "Upgraded RAG": f"{upg.avg_latency_sec:.3f}s",
                "Status / Notes": f"Measured across {trad.samples_count} samples.",
            }
        )
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

        fig = plot_rag_benchmark_comparison(trad, upg)
        if fig is not None:
            st.plotly_chart(fig, use_container_width=True)

    st.subheader("Per-Question Retrieved Context & Response Inspector")
    for t_row, u_row in zip(trad.per_sample, upg.per_sample):
        with st.expander(f"{t_row['id']}: {t_row['question']}"):
            st.write("**Expected Ground Truth:**", t_row["ground_truth"])
            col_t, col_u = st.columns(2)
            with col_t:
                st.markdown(f"**Traditional RAG** (Coverage: {t_row['cross_doc_coverage']}, {t_row['latency_sec']}s)")
                st.caption("Retrieved: " + ", ".join(t_row["retrieved_sources"]))
                st.write(t_row["response"] or "_No LLM response (GROQ_API_KEY not configured)_")
            with col_u:
                st.markdown(f"**Upgraded Section-Aware RAG** (Coverage: {u_row['cross_doc_coverage']}, {u_row['latency_sec']}s)")
                st.caption("Retrieved: " + ", ".join(u_row["retrieved_sources"]))
                st.write(u_row["response"] or "_No LLM response (GROQ_API_KEY not configured)_")


# ======================================================================
# 7. Settings
# ======================================================================
def render_settings_page() -> None:
    render_top_header(
        "Platform Settings & Isolation",
        "Configure workspace isolation, Groq API credentials, LLM model selection, and RAG chunking.",
        accent_word="Settings",
    )

    cfg = get_config()
    store = _get_store()

    c1, c2 = st.columns(2)
    with c1:
        with st.container(border=True):
            st.markdown("#### Workspace & Multi-User Isolation")
            user_input = st.text_input(
                "Active User / Workspace ID",
                value=st.session_state["user_id"],
                help="Each user ID gets an isolated ChromaDB collection directory and SQLite records.",
            )
            if st.button("Switch Workspace", type="primary"):
                clean_uid = sanitize_user_id(user_input)
                st.session_state["user_id"] = clean_uid
                st.session_state["current_analysis"] = store.load_latest_analysis(clean_uid)
                st.session_state.pop("baseline_vs", None)
                st.session_state.pop("upgraded_vs", None)
                st.session_state.pop("active_interview_id", None)
                st.session_state.pop("latest_eval", None)
                st.success(f"Switched to isolated workspace: `{clean_uid}`")
                st.rerun()

            st.divider()
            st.markdown("#### Groq API Configuration")
            has_env = get_groq_api_key() is not None
            st.write("`.env` GROQ_API_KEY:", "Configured ✓" if has_env else "Not configured")
            session_key = st.text_input(
                "Optional Session GROQ_API_KEY Override",
                value=st.session_state.get("session_api_key", ""),
                type="password",
                help="Stored only in memory for this browser session; never logged or saved to disk.",
            )
            st.session_state["session_api_key"] = session_key

    with c2:
        with st.container(border=True):
            st.markdown("#### Model & RAG Parameters")
            model_idx = (
                AVAILABLE_GROQ_MODELS.index(st.session_state["model_name"])
                if st.session_state["model_name"] in AVAILABLE_GROQ_MODELS
                else 0
            )
            st.session_state["model_name"] = st.selectbox(
                "Groq Model",
                list(AVAILABLE_GROQ_MODELS),
                index=model_idx,
            )
            st.session_state["use_llm"] = st.toggle(
                "Enable LLM-Assisted Agents (disable for offline deterministic mode)",
                value=st.session_state.get("use_llm", True),
            )
            st.session_state["chunk_size"] = st.slider(
                "Chunk Size", 300, 1500, st.session_state.get("chunk_size", 800), 100
            )
            st.session_state["chunk_overlap"] = st.slider(
                "Chunk Overlap", 0, 400, st.session_state.get("chunk_overlap", 150), 50
            )
            st.session_state["k_per_type"] = st.slider(
                "Upgraded RAG Top-k per Document Type", 1, 6, st.session_state.get("k_per_type", 3), 1
            )
            st.caption(f"Embedding Model: `{cfg.embedding_model}` | Persistence: `{cfg.db_path}`")

    with st.container(border=True):
        st.markdown("#### Workspace Data Management")
        if st.button("Clear Current User Workspace Data", type="secondary"):
            uid = st.session_state["user_id"]
            store.clear_user_data(uid)
            clear_user_vectorstore(uid)
            st.session_state["current_analysis"] = None
            st.session_state.pop("baseline_vs", None)
            st.session_state.pop("upgraded_vs", None)
            st.session_state.pop("active_interview_id", None)
            st.session_state.pop("latest_eval", None)
            st.success(f"Cleared persisted analyses, roadmaps, interviews, and Chroma indices for `{uid}`.")
            st.rerun()
