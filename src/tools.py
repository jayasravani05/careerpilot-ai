from __future__ import annotations

import json
from typing import Any, Dict, List, Optional

from langchain_core.tools import tool

from src.interview_engine import evaluate_interview_answer, generate_next_question
from src.models import (
    DifficultyLevel,
    InterviewMode,
    InterviewQuestion,
    InterviewTurn,
    JDProfile,
    ResumeProfile,
    SkillMatchResult,
)
from src.roadmap_engine import generate_personalized_roadmap
from src.skill_engine import (
    compute_explainable_score,
    extract_profiles,
    match_skills_with_evidence,
)


@tool
def extract_skills_tool(
    resume_text: str,
    jd_text: str,
    use_llm: bool = False,
) -> Dict[str, Any]:
    """Extract structured ResumeProfile and JDProfile from raw resume and job description text."""
    resume_profile, jd_profile, mode = extract_profiles(
        resume_text, jd_text, use_llm=use_llm
    )
    return {
        "extraction_mode": mode,
        "resume_profile": resume_profile.model_dump(),
        "jd_profile": jd_profile.model_dump(),
    }


@tool
def verify_skill_evidence_tool(
    resume_profile_json: str,
    jd_profile_json: str,
) -> List[Dict[str, Any]]:
    """Verify each job requirement against resume sections (Projects/Experience vs Skills-only)."""
    resume_profile = ResumeProfile.model_validate_json(resume_profile_json)
    jd_profile = JDProfile.model_validate_json(jd_profile_json)
    matches = match_skills_with_evidence(resume_profile, jd_profile)
    return [m.model_dump() for m in matches]


@tool
def compute_explainable_score_tool(
    skill_matches_json: str,
    resume_text: str,
    jd_text: str,
) -> Dict[str, Any]:
    """Calculate deterministic explainable match score breakdown from verified skill evidence."""
    raw_matches = json.loads(skill_matches_json)
    matches = [SkillMatchResult.model_validate(item) for item in raw_matches]
    score = compute_explainable_score(matches, resume_text, jd_text)
    return score.model_dump()


@tool
def generate_learning_roadmap_tool(
    skill_matches_json: str,
    jd_profile_json: str,
    resume_profile_json: str,
    use_llm: bool = False,
) -> List[Dict[str, Any]]:
    """Generate a prioritized, JD-linked learning roadmap for Missing and Partial skills."""
    matches = [SkillMatchResult.model_validate(m) for m in json.loads(skill_matches_json)]
    jd_profile = JDProfile.model_validate_json(jd_profile_json)
    resume_profile = ResumeProfile.model_validate_json(resume_profile_json)
    items = generate_personalized_roadmap(
        matches, jd_profile, resume_profile, use_llm=use_llm
    )
    return [item.model_dump() for item in items]


@tool
def generate_interview_question_tool(
    resume_profile_json: str,
    jd_profile_json: str,
    skill_matches_json: str,
    mode: str = "Technical",
    difficulty: str = "medium",
    history_turns_json: str = "[]",
    focus_skill: Optional[str] = None,
    use_llm: bool = False,
) -> Dict[str, Any]:
    """Generate an adaptive interview question grounded in JD requirements and resume gaps."""
    resume_profile = ResumeProfile.model_validate_json(resume_profile_json)
    jd_profile = JDProfile.model_validate_json(jd_profile_json)
    matches = [SkillMatchResult.model_validate(m) for m in json.loads(skill_matches_json)]
    history = [InterviewTurn.model_validate(t) for t in json.loads(history_turns_json)]
    q = generate_next_question(
        resume_profile=resume_profile,
        jd_profile=jd_profile,
        skill_matches=matches,
        mode=mode,  # type: ignore[arg-type]
        difficulty=difficulty,  # type: ignore[arg-type]
        history_turns=history,
        focus_skill=focus_skill,
        use_llm=use_llm,
    )
    return q.model_dump()


@tool
def evaluate_interview_answer_tool(
    question_json: str,
    user_answer: str,
    jd_profile_json: str,
    resume_profile_json: str,
    use_llm: bool = False,
) -> Dict[str, Any]:
    """Evaluate an interview response across correctness, depth, clarity, and relevance."""
    question = InterviewQuestion.model_validate_json(question_json)
    jd_profile = JDProfile.model_validate_json(jd_profile_json)
    resume_profile = ResumeProfile.model_validate_json(resume_profile_json)
    evaluation = evaluate_interview_answer(
        question=question,
        user_answer=user_answer,
        jd_profile=jd_profile,
        resume_profile=resume_profile,
        use_llm=use_llm,
    )
    return evaluation.model_dump()


ALL_CAREERPILOT_TOOLS = [
    extract_skills_tool,
    verify_skill_evidence_tool,
    compute_explainable_score_tool,
    generate_learning_roadmap_tool,
    generate_interview_question_tool,
    evaluate_interview_answer_tool,
]
