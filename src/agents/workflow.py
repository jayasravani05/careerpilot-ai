from __future__ import annotations

from typing import Any, Dict, Literal, Optional

from langgraph.graph import END, START, StateGraph

from src.agents.nodes import (
    career_gap_analyzer_node,
    interview_prep_agent_node,
    jd_analyzer_node,
    learning_roadmap_agent_node,
    performance_evaluator_node,
    resume_analyzer_node,
    skill_evidence_matcher_node,
)
from src.agents.state import CareerPilotState, WorkflowTask
from src.file_utils import compute_text_hash, sanitize_user_id


def route_entry(
    state: CareerPilotState,
) -> Literal[
    "resume_analyzer",
    "learning_roadmap_agent",
    "interview_prep_agent",
    "performance_evaluator",
]:
    """Conditional entry router selecting the appropriate subgraph for the task."""
    task = state.get("task", "full_analysis")
    if task == "roadmap_refresh":
        return "learning_roadmap_agent"
    if task == "interview_evaluate":
        return "performance_evaluator"
    if task == "interview_question":
        return "interview_prep_agent"
    return "resume_analyzer"


def route_after_gap_analysis(
    state: CareerPilotState,
) -> Literal["learning_roadmap_agent", "interview_prep_agent", "__end__"]:
    """Route to roadmap generation when gaps exist or requested, else interview or END."""
    if state.get("include_roadmap", True):
        return "learning_roadmap_agent"
    if state.get("include_interview", False):
        return "interview_prep_agent"
    return "__end__"


def route_after_roadmap(
    state: CareerPilotState,
) -> Literal["interview_prep_agent", "__end__"]:
    """Optionally prepare the initial interview question after roadmap creation."""
    if state.get("include_interview", False):
        return "interview_prep_agent"
    return "__end__"


def route_after_evaluation(
    state: CareerPilotState,
) -> Literal["interview_prep_agent", "__end__"]:
    """Adaptively generate the next interview question if the session continues."""
    if state.get("errors"):
        return "__end__"
    if state.get("continue_interview", True):
        return "interview_prep_agent"
    return "__end__"


def build_careerpilot_graph():
    """Compile the 7-node LangGraph StateGraph for CareerPilot AI."""
    builder = StateGraph(CareerPilotState)

    builder.add_node("resume_analyzer", resume_analyzer_node)
    builder.add_node("jd_analyzer", jd_analyzer_node)
    builder.add_node("skill_evidence_matcher", skill_evidence_matcher_node)
    builder.add_node("career_gap_analyzer", career_gap_analyzer_node)
    builder.add_node("learning_roadmap_agent", learning_roadmap_agent_node)
    builder.add_node("interview_prep_agent", interview_prep_agent_node)
    builder.add_node("performance_evaluator", performance_evaluator_node)

    builder.add_conditional_edges(
        START,
        route_entry,
        {
            "resume_analyzer": "resume_analyzer",
            "learning_roadmap_agent": "learning_roadmap_agent",
            "interview_prep_agent": "interview_prep_agent",
            "performance_evaluator": "performance_evaluator",
        },
    )

    builder.add_edge("resume_analyzer", "jd_analyzer")
    builder.add_edge("jd_analyzer", "skill_evidence_matcher")
    builder.add_edge("skill_evidence_matcher", "career_gap_analyzer")

    builder.add_conditional_edges(
        "career_gap_analyzer",
        route_after_gap_analysis,
        {
            "learning_roadmap_agent": "learning_roadmap_agent",
            "interview_prep_agent": "interview_prep_agent",
            "__end__": END,
        },
    )

    builder.add_conditional_edges(
        "learning_roadmap_agent",
        route_after_roadmap,
        {
            "interview_prep_agent": "interview_prep_agent",
            "__end__": END,
        },
    )

    builder.add_conditional_edges(
        "performance_evaluator",
        route_after_evaluation,
        {
            "interview_prep_agent": "interview_prep_agent",
            "__end__": END,
        },
    )

    builder.add_edge("interview_prep_agent", END)
    return builder.compile()


_COMPILED_GRAPH = None


def get_careerpilot_graph():
    global _COMPILED_GRAPH
    if _COMPILED_GRAPH is None:
        _COMPILED_GRAPH = build_careerpilot_graph()
    return _COMPILED_GRAPH


def run_careerpilot_workflow(
    resume_text: str,
    jd_text: str,
    *,
    user_id: str = "default_user",
    task: WorkflowTask = "full_analysis",
    use_llm: bool = True,
    model_name: str = "openai/gpt-oss-20b",
    api_key: Optional[str] = None,
    include_roadmap: bool = True,
    include_interview: bool = False,
    continue_interview: bool = True,
    interview_mode: str = "Technical",
    current_difficulty: str = "medium",
    extra_state: Optional[Dict[str, Any]] = None,
) -> CareerPilotState:
    """Execute the CareerPilot LangGraph workflow and return final structured state."""
    uid = sanitize_user_id(user_id)
    w_hash = compute_text_hash(f"{resume_text}\n---\n{jd_text}")[:16]

    initial_state: CareerPilotState = {
        "user_id": uid,
        "workspace_hash": w_hash,
        "task": task,
        "use_llm": use_llm,
        "model_name": model_name,
        "api_key": api_key,
        "include_roadmap": include_roadmap,
        "include_interview": include_interview,
        "continue_interview": continue_interview,
        "resume_text": resume_text,
        "jd_text": jd_text,
        "interview_mode": interview_mode,
        "current_difficulty": current_difficulty,
        "node_trace": [],
        "tool_trace": [],
        "errors": [],
    }
    if extra_state:
        initial_state.update(extra_state)  # type: ignore[typeddict-item]

    graph = get_careerpilot_graph()
    return graph.invoke(initial_state)
