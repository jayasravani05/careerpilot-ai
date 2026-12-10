from __future__ import annotations

from pathlib import Path

from src.interview_engine import (
    adapt_difficulty,
    build_final_interview_report,
    evaluate_interview_answer,
    generate_next_question,
)
from src.models import InterviewTurn
from src.roadmap_engine import generate_personalized_roadmap, recommend_next_actions
from src.skill_engine import extract_profiles, match_skills_with_evidence


def test_roadmap_linked_to_jd_and_progress_recommendations() -> None:
    res = Path("data/sample_resume.txt").read_text(encoding="utf-8")
    jd = Path("data/sample_job_description.txt").read_text(encoding="utf-8")
    res_p, jd_p, _ = extract_profiles(res, jd, use_llm=False)
    matches = match_skills_with_evidence(res_p, jd_p)

    items = generate_personalized_roadmap(matches, jd_p, res_p, use_llm=False)
    assert len(items) > 0
    assert any(jd_p.role_title in item.why_required for item in items)

    items[0] = items[0].model_copy(update={"progress_status": "Completed"})
    rec = recommend_next_actions(items, jd_p)
    assert rec["completed_count"] == 1
    assert rec["completion_pct"] > 0


def test_adaptive_interview_difficulty_and_final_report() -> None:
    assert adapt_difficulty("medium", 8.2) == "hard"
    assert adapt_difficulty("medium", 4.1) == "easy"
    assert adapt_difficulty("medium", 6.5) == "medium"

    res = Path("data/sample_resume.txt").read_text(encoding="utf-8")
    jd = Path("data/sample_job_description.txt").read_text(encoding="utf-8")
    res_p, jd_p, _ = extract_profiles(res, jd, use_llm=False)
    matches = match_skills_with_evidence(res_p, jd_p)

    q1 = generate_next_question(res_p, jd_p, matches, "Project-Based", "medium", [], use_llm=False)
    assert q1.mode == "Project-Based"

    ev_short = evaluate_interview_answer(q1, "I used python.", jd_p, res_p, use_llm=False)
    assert ev_short.overall_score < 5.0
    assert ev_short.next_difficulty == "easy"

    turn = InterviewTurn(turn_index=1, question=q1, user_answer="I used python.", evaluation=ev_short)
    report = build_final_interview_report("sess_1", "Project-Based", [turn], use_llm=False)
    assert report.questions_answered == 1
    assert "Correctness" in report.dimension_averages
