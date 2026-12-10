from __future__ import annotations

from typing import Dict, List

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.models import PipelineBenchmark, ScoreBreakdown, SkillMatchResult
from src.ui.styles import esc, render_html, status_badge_html


def plot_donut_gauge(
    percentage: float,
    center_sublabel: str = "Match",
    color: str = "#10b981",
    height: int = 205,
) -> go.Figure:
    """Render a glowing dark-mode circular donut gauge."""
    pct = max(0.0, min(100.0, float(percentage)))
    rem = max(0.0, 100.0 - pct)

    fig = go.Figure(
        go.Pie(
            values=[pct, rem],
            hole=0.74,
            sort=False,
            direction="clockwise",
            textinfo="none",
            hoverinfo="none",
            marker=dict(
                colors=[color, "rgba(148, 163, 184, 0.16)"],
                line=dict(color="rgba(15, 23, 42, 0.9)", width=2),
            ),
        )
    )
    fig.update_layout(
        showlegend=False,
        height=height,
        margin=dict(l=18, r=18, t=14, b=14),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        annotations=[
            dict(
                text=f"<b>{pct:.0f}%</b><br><span style='font-size:12px;color:#94a3b8'>{esc(center_sublabel)}</span>",
                x=0.5,
                y=0.5,
                font=dict(size=22, color="#f8fafc"),
                showarrow=False,
            )
        ],
    )
    return fig


def plot_mini_score_ring(
    score: float,
    label: str,
    color: str = "#10b981",
) -> go.Figure:
    """Render a compact 0-10 circular metric ring for Mock Interview analytics."""
    val = max(0.0, min(10.0, float(score)))
    rem = max(0.0, 10.0 - val)
    fig = go.Figure(
        go.Pie(
            values=[val, rem],
            hole=0.76,
            sort=False,
            direction="clockwise",
            textinfo="none",
            hoverinfo="none",
            marker=dict(
                colors=[color, "rgba(148, 163, 184, 0.16)"],
                line=dict(color="rgba(15, 23, 42, 0.85)", width=1),
            ),
        )
    )
    fig.update_layout(
        showlegend=False,
        height=145,
        margin=dict(l=12, r=12, t=10, b=30),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        annotations=[
            dict(
                text=f"<b>{val:.1f}</b><br><span style='font-size:10px;color:#94a3b8'>/10</span>",
                x=0.5,
                y=0.52,
                font=dict(size=15, color="#f8fafc"),
                showarrow=False,
            ),
            dict(
                text=esc(label),
                x=0.5,
                y=-0.20,
                font=dict(size=11, color="#cbd5e1"),
                showarrow=False,
            ),
        ],
    )
    return fig


def plot_role_vs_you_bars(matches: List[SkillMatchResult]) -> go.Figure:
    """Grouped bar chart comparing JD Requirement Target vs Candidate Evidence Score."""
    top = matches[:7]
    skills = [m.skill if len(m.skill) <= 14 else m.skill[:12] + ".." for m in top]
    req_vals = [100 if m.priority == "Required" else 75 for m in top]
    you_vals = [
        100 if m.status == "Verified" else (55 if m.status == "Partial" else 10)
        for m in top
    ]

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            name="Required (JD)",
            x=skills,
            y=req_vals,
            marker_color="#8b5cf6",
            marker_line_width=0,
        )
    )
    fig.add_trace(
        go.Bar(
            name="Your Skills",
            x=skills,
            y=you_vals,
            marker_color="#10b981",
            marker_line_width=0,
        )
    )
    fig.update_layout(
        barmode="group",
        height=230,
        margin=dict(l=8, r=8, t=24, b=28),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
            font=dict(color="#cbd5e1", size=11),
        ),
        yaxis=dict(
            range=[0, 112],
            gridcolor="rgba(148, 163, 184, 0.12)",
            tickfont=dict(color="#94a3b8", size=10),
            ticksuffix="%",
        ),
        xaxis=dict(tickfont=dict(color="#cbd5e1", size=10)),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def plot_skill_radar(matches: List[SkillMatchResult]) -> go.Figure:
    """Render a Skill Radar comparing candidate evidence vs job requirements."""
    top = matches[:6]
    if not top:
        return go.Figure()

    labels = [m.skill if len(m.skill) <= 13 else m.skill[:11] + ".." for m in top]
    you_scores = [
        95 if m.status == "Verified" else (52 if m.status == "Partial" else 12)
        for m in top
    ]
    req_scores = [90 if m.priority == "Required" else 70 for m in top]

    # Close polygon
    labels_c = labels + [labels[0]]
    you_c = you_scores + [you_scores[0]]
    req_c = req_scores + [req_scores[0]]

    fig = go.Figure()
    fig.add_trace(
        go.Scatterpolar(
            r=req_c,
            theta=labels_c,
            fill="toself",
            name="Job Requirement",
            line=dict(color="#10b981", width=2),
            fillcolor="rgba(16, 185, 129, 0.14)",
        )
    )
    fig.add_trace(
        go.Scatterpolar(
            r=you_c,
            theta=labels_c,
            fill="toself",
            name="Your Profile",
            line=dict(color="#38bdf8", width=2.5),
            fillcolor="rgba(56, 189, 248, 0.22)",
        )
    )
    fig.update_layout(
        polar=dict(
            bgcolor="rgba(15, 23, 42, 0.45)",
            radialaxis=dict(
                visible=True,
                range=[0, 100],
                gridcolor="rgba(148, 163, 184, 0.2)",
                tickfont=dict(color="#94a3b8", size=9),
            ),
            angularaxis=dict(
                gridcolor="rgba(148, 163, 184, 0.2)",
                tickfont=dict(color="#e2e8f0", size=10),
            ),
        ),
        showlegend=True,
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.06,
            xanchor="center",
            x=0.5,
            font=dict(color="#cbd5e1", size=11),
        ),
        height=300,
        margin=dict(l=82, r=82, t=42, b=32),
        paper_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def plot_score_breakdown(score: ScoreBreakdown) -> go.Figure:
    """Horizontal bar breakdown of the deterministic explainable match score."""
    categories = [
        "Role Alignment (15%)",
        "Evidence Depth (20%)",
        "Skill Coverage (65%)",
        "Overall Match Score",
    ]
    values = [
        score.role_alignment_score,
        score.evidence_depth_score,
        score.skill_coverage_score,
        score.overall_score,
    ]
    colors = ["#64748b", "#0ea5e9", "#8b5cf6", "#10b981"]

    fig = go.Figure(
        go.Bar(
            x=values,
            y=categories,
            orientation="h",
            marker_color=colors,
            text=[f"{v:.1f}%" for v in values],
            textposition="outside",
            textfont=dict(color="#f8fafc"),
        )
    )
    fig.update_layout(
        xaxis=dict(
            range=[0, 115],
            gridcolor="rgba(148, 163, 184, 0.12)",
            tickfont=dict(color="#94a3b8"),
        ),
        yaxis=dict(tickfont=dict(color="#e2e8f0")),
        height=230,
        margin=dict(l=10, r=25, t=10, b=20),
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def plot_interview_dimensions(dimension_averages: Dict[str, float]) -> go.Figure:
    dims = list(dimension_averages.keys())
    vals = list(dimension_averages.values())
    fig = go.Figure(
        go.Bar(
            x=dims,
            y=vals,
            marker_color=["#10b981", "#38bdf8", "#8b5cf6", "#34d399"][: len(dims)],
            text=[f"{v:.1f}/10" for v in vals],
            textposition="outside",
            textfont=dict(color="#f8fafc"),
        )
    )
    fig.update_layout(
        yaxis=dict(
            range=[0, 11.4],
            gridcolor="rgba(148, 163, 184, 0.14)",
            tickfont=dict(color="#94a3b8"),
        ),
        xaxis=dict(tickfont=dict(color="#e2e8f0")),
        height=240,
        margin=dict(l=10, r=10, t=20, b=25),
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def plot_rag_benchmark_comparison(
    traditional: PipelineBenchmark,
    upgraded: PipelineBenchmark,
) -> go.Figure | None:
    """Compare measured metrics between Traditional RAG and Upgraded RAG."""
    trad_map = {m.metric_name: m for m in traditional.metrics}
    up_map = {m.metric_name: m for m in upgraded.metrics}
    metric_names = [
        name
        for name in trad_map
        if (trad_map[name].available and trad_map[name].score is not None)
        or (name in up_map and up_map[name].available and up_map[name].score is not None)
    ]
    if not metric_names:
        return None

    trad_vals = [
        trad_map[n].score if (n in trad_map and trad_map[n].available) else None
        for n in metric_names
    ]
    up_vals = [
        up_map[n].score if (n in up_map and up_map[n].available) else None
        for n in metric_names
    ]

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            name=traditional.pipeline_name,
            x=metric_names,
            y=trad_vals,
            marker_color="#64748b",
            text=[f"{v:.3f}" if v is not None else "N/A" for v in trad_vals],
            textposition="outside",
            textfont=dict(color="#cbd5e1"),
        )
    )
    fig.add_trace(
        go.Bar(
            name=upgraded.pipeline_name,
            x=metric_names,
            y=up_vals,
            marker_color="#8b5cf6",
            text=[f"{v:.3f}" if v is not None else "N/A" for v in up_vals],
            textposition="outside",
            textfont=dict(color="#f8fafc"),
        )
    )
    fig.update_layout(
        barmode="group",
        yaxis=dict(
            range=[0, 1.18],
            title="Measured Score (0.0–1.0)",
            gridcolor="rgba(148, 163, 184, 0.14)",
            tickfont=dict(color="#94a3b8"),
        ),
        xaxis=dict(tickfont=dict(color="#e2e8f0")),
        height=320,
        margin=dict(l=10, r=10, t=28, b=30),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
            font=dict(color="#cbd5e1"),
        ),
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def render_skill_matrix_html(matches: List[SkillMatchResult]) -> None:
    """Render the dark glassmorphism Explainable Skill Match Matrix table."""
    if not matches:
        st.info("No skills match the active filters.")
        return

    rows_html = []
    for idx, m in enumerate(matches, 1):
        source_badge = (
            f'<div style="margin-top:0.35rem;"><span class="badge-source">↗ Resume › {esc(m.evidence_section)}</span></div>'
            if m.evidence_section != "None"
            else '<div style="margin-top:0.35rem;"><span class="badge-source">No evidence section</span></div>'
        )
        conf_pct = f"{int(m.confidence * 100)}%"
        rows_html.append(
            f"""
            <tr>
                <td style="color:#94a3b8; font-weight:700;">{idx}</td>
                <td>
                    <div style="font-weight:700; color:#f8fafc;">{esc(m.skill)}</div>
                    <div style="margin-top:0.25rem;">{status_badge_html(m.priority)}</div>
                </td>
                <td>
                    <div style="color:#cbd5e1; line-height:1.35;">"{esc(m.evidence)}"</div>
                    {source_badge}
                </td>
                <td>{status_badge_html(m.status)}</td>
                <td style="font-weight:700; color:#7dd3fc;">{conf_pct}</td>
                <td style="color:#cbd5e1; line-height:1.35;">{esc(m.recommended_improvement)}</td>
            </tr>
            """
        )

    table_html = (
        '<div class="cp-glass" style="overflow-x:auto;">'
        '<div class="cp-card-title" style="flex-direction:column; align-items:flex-start; gap:0.25rem;">'
        '<span>Explainable Skill Match Matrix</span>'
        '<span style="font-size:0.75rem; color:#94a3b8; font-weight:500;">'
        'Verified = Practical Proof &nbsp;|&nbsp; Partial = Listed-Only or Adjacent &nbsp;|&nbsp; Missing = Absent'
        '</span>'
        '</div>'
        '<table class="cp-matrix" style="table-layout:fixed; width:100%;">'
        '<thead><tr>'
        '<th style="width:4%;">#</th>'
        '<th style="width:15%;">Required Skill</th>'
        '<th style="width:31%;">Resume Evidence (with source)</th>'
        '<th style="width:11%;">Status</th>'
        '<th style="width:10%;">Confidence</th>'
        '<th style="width:29%;">Recommended Improvement</th>'
        '</tr></thead>'
        f'<tbody>{"".join(rows_html)}</tbody>'
        '</table></div>'
    )
    render_html(table_html)


def skill_matches_to_dataframe(matches: List[SkillMatchResult]) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "Skill": m.skill,
                "Priority": m.priority,
                "In Resume": "Yes" if m.in_resume else "No",
                "Status": m.status,
                "Evidence Section": m.evidence_section,
                "Confidence": f"{int(m.confidence * 100)}% ({m.confidence_label})",
                "Contribution": f"{m.score_contribution}/{m.weight}",
                "Supporting Evidence": m.evidence,
                "Recommended Improvement": m.recommended_improvement,
            }
            for m in matches
        ]
    )


def render_empty_state(message: str) -> None:
    st.info(message)
