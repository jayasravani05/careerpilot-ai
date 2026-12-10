from __future__ import annotations

import streamlit as st

from src.config import get_config, get_groq_api_key
from src.persistence import PersistenceStore
from src.ui.pages import (
    render_career_roadmap_page,
    render_dashboard_page,
    render_mock_interview_page,
    render_rag_evaluation_page,
    render_resume_analysis_page,
    render_settings_page,
    render_skill_intelligence_page,
)
from src.ui.styles import inject_saas_styles, render_html

st.set_page_config(
    page_title="CareerPilot AI — Agentic Career Intelligence",
    page_icon="🚀",
    layout="wide",
    initial_sidebar_state="expanded",
)

NAV_ITEMS = [
    ("Dashboard", "🏠 Dashboard"),
    ("Resume Analysis", "📄 Resume Analysis"),
    ("Skill Intelligence", "📊 Skill Intelligence"),
    ("Career Roadmap", "🗺️ Career Roadmap"),
    ("AI Mock Interview", "🎙️ AI Mock Interview"),
    ("RAG Evaluation", "🧪 RAG Evaluation"),
    ("Settings", "⚙️ Settings"),
]


def _init_session_state() -> None:
    cfg = get_config()
    if "user_id" not in st.session_state:
        st.session_state["user_id"] = "default_user"
    if "nav_page" not in st.session_state:
        st.session_state["nav_page"] = "Dashboard"
    if "model_name" not in st.session_state:
        st.session_state["model_name"] = cfg.default_model
    if "use_llm" not in st.session_state:
        st.session_state["use_llm"] = True
    if "chunk_size" not in st.session_state:
        st.session_state["chunk_size"] = 800
    if "chunk_overlap" not in st.session_state:
        st.session_state["chunk_overlap"] = 150
    if "k_per_type" not in st.session_state:
        st.session_state["k_per_type"] = 3
    if "current_analysis" not in st.session_state:
        store = PersistenceStore()
        st.session_state["current_analysis"] = store.load_latest_analysis(
            st.session_state["user_id"]
        )


def main() -> None:
    inject_saas_styles()
    _init_session_state()

    pages = {
        "Dashboard": render_dashboard_page,
        "Resume Analysis": render_resume_analysis_page,
        "Skill Intelligence": render_skill_intelligence_page,
        "Career Roadmap": render_career_roadmap_page,
        "AI Mock Interview": render_mock_interview_page,
        "RAG Evaluation": render_rag_evaluation_page,
        "Settings": render_settings_page,
    }

    with st.sidebar:
        render_html(
            """
            <div class="cp-brand">
                <div class="cp-brand-icon">🚀</div>
                <div>
                    <div class="cp-brand-title">CareerPilot AI</div>
                    <div class="cp-brand-sub">AI Career Intelligence Platform</div>
                </div>
            </div>
            """
        )

        active_page = st.session_state["nav_page"]
        for page_key, label in NAV_ITEMS:
            btn_type = "primary" if active_page == page_key else "secondary"
            if st.button(label, key=f"nav_{page_key}", type=btn_type, use_container_width=True):
                st.session_state["nav_page"] = page_key
                st.rerun()

        key_ready = get_groq_api_key(st.session_state.get("session_api_key")) is not None
        llm_status = (
            f"Active · {st.session_state['model_name']}"
            if (key_ready and st.session_state.get("use_llm", True))
            else "Offline Deterministic Mode"
        )
        render_html(
            f"""
            <div class="cp-sidebar-card">
                <div class="cp-sidebar-card-title">✨ Agentic Career Copilot</div>
                <div class="cp-sidebar-card-desc">
                    Your personalized AI mentor for job readiness, skill growth & interview success.<br/><br/>
                    <strong>Workspace:</strong> <code>{st.session_state['user_id']}</code><br/>
                    <strong>Engine:</strong> {llm_status}
                </div>
            </div>
            """
        )

    pages[st.session_state["nav_page"]]()


if __name__ == "__main__":
    main()
