from __future__ import annotations

from pathlib import Path

from src.skill_engine import (
    compute_explainable_score,
    extract_profiles,
    match_skills_with_evidence,
)


def _sample_docs() -> tuple[str, str]:
    res = Path("data/sample_resume.txt").read_text(encoding="utf-8")
    jd = Path("data/sample_job_description.txt").read_text(encoding="utf-8")
    return res, jd


def test_listed_skill_without_project_proof_is_never_verified() -> None:
    resume_text, jd_text = _sample_docs()
    res_prof, jd_prof, mode = extract_profiles(resume_text, jd_text, use_llm=False)
    assert mode == "deterministic"

    matches = match_skills_with_evidence(res_prof, jd_prof)
    by_skill = {m.skill: m for m in matches}

    # Python is proven in Projects & Summary
    assert by_skill["Python"].status == "Verified"
    assert by_skill["Python"].evidence_section in ("Projects", "Summary")

    # LangChain is completely absent
    assert by_skill["LangChain"].status == "Missing"
    assert "No supporting evidence" in by_skill["LangChain"].evidence

    # SQL is ONLY in Skills list -> must be Partial, NOT Verified
    assert by_skill["SQL"].status == "Partial"
    assert by_skill["SQL"].evidence_section == "Skills"

    # RAG is adjacent to basic chatbot -> Partial
    assert by_skill["RAG, Embeddings & Vector Databases"].status == "Partial"


def test_explainable_score_math_and_disclaimer() -> None:
    resume_text, jd_text = _sample_docs()
    res_prof, jd_prof, _ = extract_profiles(resume_text, jd_text, use_llm=False)
    matches = match_skills_with_evidence(res_prof, jd_prof)
    score = compute_explainable_score(matches, resume_text, jd_text)

    expected_cov = round(score.earned_weight / score.total_weight * 100.0, 1)
    assert score.skill_coverage_score == expected_cov
    assert 0.0 <= score.overall_score <= 100.0
    assert "Not an official ATS score" in score.disclaimer
