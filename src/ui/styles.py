from __future__ import annotations

import html
import streamlit as st

SAAS_CSS = """
<style>
    /* Global Midnight Glassmorphism Theme */
    .stApp {
        background: radial-gradient(circle at 15% 10%, rgba(99, 102, 241, 0.14) 0%, transparent 40%),
                    radial-gradient(circle at 85% 15%, rgba(16, 185, 129, 0.09) 0%, transparent 35%),
                    linear-gradient(180deg, #070b19 0%, #0b1124 100%);
        color: #e2e8f0;
    }
    .block-container {
        padding-top: 1.15rem;
        padding-bottom: 2.25rem;
        padding-left: 1.6rem;
        padding-right: 1.6rem;
        max-width: 1400px;
    }
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #090d1e 0%, #0d1229 100%);
        border-right: 1px solid rgba(99, 102, 241, 0.22);
        min-width: 225px !important;
        max-width: 250px !important;
    }

    /* Sidebar Brand & Navigation */
    .cp-brand {
        display: flex;
        align-items: center;
        gap: 0.7rem;
        padding: 0.35rem 0.2rem 0.85rem 0.2rem;
        border-bottom: 1px solid rgba(148, 163, 184, 0.15);
        margin-bottom: 0.75rem;
    }
    .cp-brand-icon {
        width: 38px;
        height: 38px;
        border-radius: 10px;
        background: linear-gradient(135deg, #8b5cf6 0%, #4f46e5 100%);
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 1.2rem;
        box-shadow: 0 0 18px rgba(124, 58, 237, 0.45);
    }
    .cp-brand-title {
        font-size: 1.08rem;
        font-weight: 800;
        color: #ffffff;
        line-height: 1.1;
    }
    .cp-brand-sub {
        font-size: 0.72rem;
        color: #94a3b8;
        margin-top: 0.12rem;
    }
    .cp-sidebar-card {
        background: linear-gradient(145deg, rgba(88, 28, 135, 0.25), rgba(30, 41, 59, 0.75));
        border: 1px solid rgba(139, 92, 246, 0.35);
        border-radius: 12px;
        padding: 0.85rem 0.9rem;
        margin-top: 0.75rem;
    }
    .cp-sidebar-card-title {
        font-size: 0.86rem;
        font-weight: 700;
        color: #e9d5ff;
        margin-bottom: 0.25rem;
    }
    .cp-sidebar-card-desc {
        font-size: 0.76rem;
        color: #cbd5e1;
        line-height: 1.38;
    }

    /* Sidebar Buttons styled as SaaS Nav Items */
    section[data-testid="stSidebar"] .stButton > button {
        justify-content: flex-start;
        text-align: left;
        border-radius: 10px;
        padding: 0.55rem 0.85rem;
        font-weight: 600;
        font-size: 0.9rem;
        border: 1px solid transparent;
        transition: all 0.15s ease;
    }
    section[data-testid="stSidebar"] .stButton > button[kind="secondary"] {
        background: transparent;
        color: #cbd5e1;
    }
    section[data-testid="stSidebar"] .stButton > button[kind="secondary"]:hover {
        background: rgba(99, 102, 241, 0.14);
        border-color: rgba(99, 102, 241, 0.3);
        color: #ffffff;
    }
    section[data-testid="stSidebar"] .stButton > button[kind="primary"] {
        background: linear-gradient(90deg, #7c3aed 0%, #4f46e5 100%);
        color: #ffffff;
        border: 1px solid rgba(167, 139, 250, 0.55);
        box-shadow: 0 4px 18px rgba(124, 58, 237, 0.35);
    }

    /* Main Content Buttons */
    div[data-testid="stMainBlockContainer"] .stButton > button[kind="primary"] {
        background: linear-gradient(90deg, #7c3aed 0%, #4f46e5 100%);
        border: 1px solid rgba(167, 139, 250, 0.5);
        color: #ffffff;
        font-weight: 650;
        border-radius: 10px;
        box-shadow: 0 4px 16px rgba(99, 102, 241, 0.32);
    }
    div[data-testid="stMainBlockContainer"] .stButton > button[kind="secondary"] {
        background: rgba(15, 23, 42, 0.8);
        border: 1px solid rgba(99, 102, 241, 0.28);
        color: #e2e8f0;
        border-radius: 10px;
    }

    /* Top Page Banner */
    .cp-top-bar {
        display: flex;
        justify-content: space-between;
        align-items: center;
        flex-wrap: wrap;
        gap: 0.75rem;
        margin-bottom: 1rem;
    }
    .cp-title {
        font-size: 1.78rem;
        font-weight: 800;
        letter-spacing: -0.02em;
        color: #f8fafc;
        margin: 0;
        line-height: 1.2;
    }
    .cp-title-accent {
        background: linear-gradient(90deg, #a78bfa 0%, #60a5fa 60%, #34d399 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    .cp-subtitle {
        font-size: 0.92rem;
        color: #94a3b8;
        margin: 0.25rem 0 0 0;
    }
    .cp-status-pill {
        display: inline-flex;
        align-items: center;
        gap: 0.4rem;
        padding: 0.4rem 0.9rem;
        border-radius: 999px;
        font-size: 0.8rem;
        font-weight: 650;
    }
    .pill-active {
        background: rgba(16, 185, 129, 0.14);
        color: #34d399;
        border: 1px solid rgba(52, 211, 153, 0.45);
        box-shadow: 0 0 14px rgba(16, 185, 129, 0.18);
    }
    .pill-offline {
        background: rgba(245, 158, 11, 0.14);
        color: #fbbf24;
        border: 1px solid rgba(251, 191, 36, 0.4);
    }
    .pill-role {
        background: rgba(30, 41, 59, 0.85);
        color: #e2e8f0;
        border: 1px solid rgba(99, 102, 241, 0.35);
    }

    /* Glassmorphism Cards */
    .cp-glass {
        background: linear-gradient(160deg, rgba(15, 23, 42, 0.92) 0%, rgba(17, 24, 39, 0.84) 100%);
        border: 1px solid rgba(99, 102, 241, 0.25);
        border-radius: 14px;
        padding: 1rem 1.15rem;
        margin-bottom: 0.9rem;
        box-shadow: 0 8px 24px rgba(2, 6, 23, 0.45);
    }
    .cp-glass-purple {
        background: linear-gradient(135deg, rgba(76, 29, 149, 0.35) 0%, rgba(15, 23, 42, 0.92) 100%);
        border: 1px solid rgba(167, 139, 250, 0.45);
        border-radius: 14px;
        padding: 1rem 1.15rem;
        margin-bottom: 0.9rem;
        box-shadow: 0 0 24px rgba(124, 58, 237, 0.18);
    }
    .cp-card-title {
        font-size: 0.98rem;
        font-weight: 700;
        color: #f8fafc;
        margin-bottom: 0.65rem;
        display: flex;
        align-items: center;
        justify-content: space-between;
    }

    /* Top Workspace Strip Cards */
    .cp-strip-card {
        background: rgba(15, 23, 42, 0.88);
        border: 1px solid rgba(99, 102, 241, 0.25);
        border-radius: 12px;
        padding: 0.72rem 1rem;
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 0.75rem;
        margin-bottom: 0.85rem;
    }
    .cp-strip-label {
        font-size: 0.72rem;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: #94a3b8;
    }
    .cp-strip-val {
        font-size: 0.94rem;
        font-weight: 700;
        color: #f8fafc;
    }

    /* Skill Summary Rows */
    .cp-skill-row {
        display: flex;
        align-items: center;
        justify-content: space-between;
        padding: 0.62rem 0.8rem;
        border-radius: 10px;
        background: rgba(30, 41, 59, 0.55);
        border: 1px solid rgba(148, 163, 184, 0.14);
        margin-bottom: 0.5rem;
    }
    .cp-count-pill {
        min-width: 34px;
        text-align: center;
        padding: 0.18rem 0.6rem;
        border-radius: 8px;
        font-weight: 750;
        font-size: 0.85rem;
        white-space: nowrap;
        flex-shrink: 0;
    }
    .count-verified { background: rgba(16, 185, 129, 0.2); color: #34d399; border: 1px solid rgba(52, 211, 153, 0.4); }
    .count-partial { background: rgba(245, 158, 11, 0.2); color: #fbbf24; border: 1px solid rgba(251, 191, 36, 0.4); }
    .count-missing { background: rgba(239, 68, 68, 0.2); color: #f87171; border: 1px solid rgba(248, 113, 113, 0.4); }

    /* Agentic Copilot Stepper */
    .cp-agent-step {
        background: rgba(15, 23, 42, 0.8);
        border: 1px solid rgba(99, 102, 241, 0.24);
        border-radius: 12px;
        padding: 0.75rem 0.9rem;
        margin-bottom: 0.6rem;
    }
    .cp-agent-step-done {
        border-color: rgba(16, 185, 129, 0.42);
        background: linear-gradient(90deg, rgba(16, 185, 129, 0.1) 0%, rgba(15, 23, 42, 0.88) 65%);
    }
    .cp-agent-step-active {
        border-color: rgba(139, 92, 246, 0.6);
        background: linear-gradient(90deg, rgba(124, 58, 237, 0.18) 0%, rgba(15, 23, 42, 0.92) 70%);
    }

    /* Badges */
    .cp-badge {
        display: inline-block;
        padding: 0.18rem 0.58rem;
        border-radius: 999px;
        font-size: 0.74rem;
        font-weight: 700;
        letter-spacing: 0.01em;
        white-space: nowrap;
    }
    .badge-verified { background: rgba(16, 185, 129, 0.18); color: #34d399; border: 1px solid rgba(52, 211, 153, 0.45); }
    .badge-partial { background: rgba(245, 158, 11, 0.18); color: #fbbf24; border: 1px solid rgba(251, 191, 36, 0.45); }
    .badge-missing { background: rgba(239, 68, 68, 0.18); color: #f87171; border: 1px solid rgba(248, 113, 113, 0.45); }
    .badge-required { background: rgba(99, 102, 241, 0.22); color: #a5b4fc; border: 1px solid rgba(129, 140, 248, 0.45); }
    .badge-preferred { background: rgba(148, 163, 184, 0.16); color: #cbd5e1; border: 1px solid rgba(148, 163, 184, 0.35); }
    .badge-easy { background: rgba(16, 185, 129, 0.18); color: #34d399; border: 1px solid rgba(52, 211, 153, 0.4); }
    .badge-medium { background: rgba(245, 158, 11, 0.18); color: #fbbf24; border: 1px solid rgba(251, 191, 36, 0.4); }
    .badge-hard { background: rgba(239, 68, 68, 0.18); color: #f87171; border: 1px solid rgba(248, 113, 113, 0.4); }
    .badge-source { background: rgba(56, 189, 248, 0.14); color: #7dd3fc; border: 1px solid rgba(56, 189, 248, 0.35); border-radius: 6px; padding: 0.15rem 0.5rem; font-size: 0.72rem; }

    /* Skill Matrix Table */
    .cp-matrix {
        width: 100%;
        border-collapse: collapse;
        font-size: 0.85rem;
    }
    .cp-matrix th {
        text-align: left;
        padding: 0.65rem 0.6rem;
        color: #94a3b8;
        font-weight: 650;
        border-bottom: 1px solid rgba(148, 163, 184, 0.2);
        font-size: 0.78rem;
        text-transform: uppercase;
        letter-spacing: 0.04em;
    }
    .cp-matrix td {
        padding: 0.75rem 0.6rem;
        border-bottom: 1px solid rgba(148, 163, 184, 0.1);
        vertical-align: top;
        color: #e2e8f0;
        overflow-wrap: break-word;
        word-wrap: break-word;
    }
    .cp-matrix tr:hover td {
        background: rgba(99, 102, 241, 0.06);
    }

    /* Kanban Columns */
    .cp-kanban-head {
        padding: 0.55rem 0.85rem;
        border-radius: 10px;
        font-weight: 750;
        font-size: 0.92rem;
        margin-bottom: 0.75rem;
        display: flex;
        align-items: center;
        justify-content: space-between;
    }
    .kh-not { background: rgba(99, 102, 241, 0.16); border: 1px solid rgba(129, 140, 248, 0.35); color: #c7d2fe; }
    .kh-prog { background: rgba(14, 165, 233, 0.16); border: 1px solid rgba(56, 189, 248, 0.35); color: #bae6fd; }
    .kh-done { background: rgba(16, 185, 129, 0.16); border: 1px solid rgba(52, 211, 153, 0.4); color: #a7f3d0; }

    /* Disclaimer / AI Insight */
    .cp-insight {
        background: rgba(30, 41, 59, 0.6);
        border: 1px solid rgba(251, 191, 36, 0.35);
        border-left: 3px solid #fbbf24;
        border-radius: 10px;
        padding: 0.7rem 0.9rem;
        font-size: 0.84rem;
        color: #e2e8f0;
        margin: 0.5rem 0;
    }
    .cp-disclaimer {
        background: rgba(15, 23, 42, 0.75);
        border: 1px solid rgba(99, 102, 241, 0.28);
        border-left: 3px solid #818cf8;
        border-radius: 10px;
        padding: 0.65rem 0.9rem;
        font-size: 0.82rem;
        color: #cbd5e1;
        margin: 0.55rem 0;
    }
</style>
"""


def inject_saas_styles() -> None:
    st.markdown(SAAS_CSS, unsafe_allow_html=True)


def esc(text: object) -> str:
    return html.escape(str(text or ""))


def render_html(markup: str) -> None:
    """Render raw HTML safely via st.markdown without Markdown 4-space code-block indentation."""
    compact = "\n".join(line.strip() for line in markup.splitlines() if line.strip())
    st.markdown(compact, unsafe_allow_html=True)


def render_top_header(
    title: str,
    subtitle: str,
    *,
    accent_word: str = "",
    right_badge_text: str = "",
    right_badge_active: bool = True,
    role_badge: str = "",
) -> None:
    safe_title = esc(title)
    if accent_word and accent_word in title:
        safe_title = safe_title.replace(
            esc(accent_word), f'<span class="cp-title-accent">{esc(accent_word)}</span>', 1
        )
    pills_html = ""
    if role_badge:
        pills_html += f'<span class="cp-status-pill pill-role">💼 Target Role: {esc(role_badge)}</span> '
    if right_badge_text:
        cls = "pill-active" if right_badge_active else "pill-offline"
        pills_html += f'<span class="cp-status-pill {cls}">⚡ {esc(right_badge_text)}</span>'

    render_html(
        f"""
        <div class="cp-top-bar">
            <div>
                <h1 class="cp-title">{safe_title}</h1>
                <p class="cp-subtitle">{esc(subtitle)}</p>
            </div>
            <div>{pills_html}</div>
        </div>
        """
    )


def render_kpi_card(label: str, value: str, subtext: str = "") -> None:
    sub_html = f'<div style="font-size:0.78rem; color:#94a3b8; margin-top:0.2rem;">{esc(subtext)}</div>' if subtext else ""
    render_html(
        f"""
        <div class="cp-glass" style="padding:0.85rem 1rem;">
            <div style="font-size:0.72rem; font-weight:700; text-transform:uppercase; letter-spacing:0.05em; color:#94a3b8;">
                {esc(label)}
            </div>
            <div style="font-size:1.45rem; font-weight:800; color:#f8fafc; margin-top:0.2rem; line-height:1.15;">
                {esc(value)}
            </div>
            {sub_html}
        </div>
        """
    )


def status_badge_html(status: str) -> str:
    cls_map = {
        "Verified": "badge-verified",
        "Partial": "badge-partial",
        "Missing": "badge-missing",
        "Required": "badge-required",
        "Preferred": "badge-preferred",
        "easy": "badge-easy",
        "medium": "badge-medium",
        "hard": "badge-hard",
    }
    css_cls = cls_map.get(status, "badge-preferred")
    icon_map = {
        "Verified": "✓ ",
        "Partial": "◐ ",
        "Missing": "✕ ",
    }
    prefix = icon_map.get(status, "")
    return f'<span class="cp-badge {css_cls}">{prefix}{esc(status)}</span>'
