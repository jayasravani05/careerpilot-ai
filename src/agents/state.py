from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional, TypedDict

WorkflowTask = Literal[
    "full_analysis",
    "roadmap_refresh",
    "interview_question",
    "interview_evaluate",
]


class CareerPilotState(TypedDict, total=False):
    """Typed LangGraph state passed across all 7 CareerPilot agent nodes."""

    # Execution & isolation metadata
    user_id: str
    workspace_hash: str
    task: WorkflowTask
    use_llm: bool
    model_name: str
    api_key: Optional[str]
    include_roadmap: bool
    include_interview: bool
    continue_interview: bool

    # Raw inputs (stored in memory during run; never logged)
    resume_text: str
    jd_text: str

    # Node 1 & Node 2 outputs
    resume_profile: Dict[str, Any]
    jd_profile: Dict[str, Any]
    extraction_mode: str

    # Node 3 outputs
    skill_matches: List[Dict[str, Any]]
    score_breakdown: Dict[str, Any]

    # Node 4 outputs
    gap_report: Dict[str, Any]

    # Node 5 outputs
    roadmap_items: List[Dict[str, Any]]

    # Node 6 & Node 7 outputs
    interview_mode: str
    current_difficulty: str
    focus_skill: Optional[str]
    interview_history: List[Dict[str, Any]]
    active_question: Optional[Dict[str, Any]]
    user_answer: str
    last_evaluation: Optional[Dict[str, Any]]

    # Execution observability
    node_trace: List[str]
    tool_trace: List[Dict[str, Any]]
    errors: List[str]
