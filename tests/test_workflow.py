from __future__ import annotations

from pathlib import Path

from src.agents.workflow import run_careerpilot_workflow


def test_full_langgraph_workflow_offline() -> None:
    res = Path("data/sample_resume.txt").read_text(encoding="utf-8")
    jd = Path("data/sample_job_description.txt").read_text(encoding="utf-8")

    state = run_careerpilot_workflow(
        res,
        jd,
        user_id="wf_tester",
        task="full_analysis",
        use_llm=False,
        include_roadmap=True,
        include_interview=True,
    )

    expected_nodes = [
        "Resume Analyzer Agent",
        "Job Description Analyzer Agent",
        "Skill Evidence Matching Agent",
        "Career Gap Analysis Agent",
        "Learning Roadmap Agent",
        "Interview Preparation Agent",
    ]
    assert state["node_trace"] == expected_nodes
    assert len(state["tool_trace"]) >= 4
    assert state["score_breakdown"]["overall_score"] > 0
    assert len(state["roadmap_items"]) > 0
    assert state["active_question"] is not None


def test_conditional_routing_skips_roadmap_and_evaluates_interview() -> None:
    res = Path("data/sample_resume.txt").read_text(encoding="utf-8")
    jd = Path("data/sample_job_description.txt").read_text(encoding="utf-8")

    analysis_state = run_careerpilot_workflow(
        res,
        jd,
        user_id="wf_tester_2",
        task="full_analysis",
        use_llm=False,
        include_roadmap=False,
        include_interview=True,
    )
    assert "Learning Roadmap Agent" not in analysis_state["node_trace"]
    assert "Interview Preparation Agent" in analysis_state["node_trace"]

    eval_state = run_careerpilot_workflow(
        res,
        jd,
        user_id="wf_tester_2",
        task="interview_evaluate",
        use_llm=False,
        continue_interview=True,
        extra_state={
            "resume_profile": analysis_state["resume_profile"],
            "jd_profile": analysis_state["jd_profile"],
            "skill_matches": analysis_state["skill_matches"],
            "active_question": analysis_state["active_question"],
            "interview_history": [],
            "user_answer": (
                "Because retrieval quality determines grounding, we evaluate context recall and "
                "faithfulness. For example, splitting by section prevents the JD from crowding out "
                "resume chunks, and we monitor latency and edge cases."
            ),
        },
    )
    assert eval_state["node_trace"] == [
        "Performance Evaluation Agent",
        "Interview Preparation Agent",
    ]
    assert len(eval_state["interview_history"]) == 1
    assert eval_state["last_evaluation"]["overall_score"] > 0
