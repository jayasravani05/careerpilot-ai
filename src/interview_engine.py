from __future__ import annotations

import re
import uuid
from typing import Dict, List, Optional

from pydantic import BaseModel, Field

from src.config import get_safe_logger
from src.llm_utils import get_groq_llm, invoke_structured_json
from src.models import (
    AnswerEvaluation,
    DifficultyLevel,
    InterviewMode,
    InterviewQuestion,
    InterviewReport,
    InterviewTurn,
    JDProfile,
    ResumeProfile,
    SkillMatchResult,
)

logger = get_safe_logger(__name__)

DIFFICULTY_ORDER: tuple[DifficultyLevel, ...] = ("easy", "medium", "hard")


class _GeneratedQuestionLLM(BaseModel):
    target_skill: str
    question_text: str
    rationale: str
    expected_focus: List[str] = Field(default_factory=list)


class _AnswerEvalLLM(BaseModel):
    correctness: float = Field(ge=0.0, le=10.0)
    technical_depth: float = Field(ge=0.0, le=10.0)
    clarity: float = Field(ge=0.0, le=10.0)
    relevance: float = Field(ge=0.0, le=10.0)
    strengths: List[str] = Field(default_factory=list)
    knowledge_gaps: List[str] = Field(default_factory=list)
    feedback: str
    recommended_focus: str = ""


class _FinalReportLLM(BaseModel):
    strengths: List[str] = Field(default_factory=list)
    weaknesses: List[str] = Field(default_factory=list)
    knowledge_gaps: List[str] = Field(default_factory=list)
    revision_topics: List[str] = Field(default_factory=list)
    summary: str


def adapt_difficulty(
    current: DifficultyLevel,
    overall_score: float,
) -> DifficultyLevel:
    """Adjust next question difficulty based on candidate performance."""
    idx = DIFFICULTY_ORDER.index(current)
    if overall_score >= 7.5 and idx < len(DIFFICULTY_ORDER) - 1:
        return DIFFICULTY_ORDER[idx + 1]
    if overall_score < 5.0 and idx > 0:
        return DIFFICULTY_ORDER[idx - 1]
    return current


def _pick_target_skill(
    skill_matches: List[SkillMatchResult],
    history_turns: List[InterviewTurn],
    explicit_focus: Optional[str] = None,
) -> str:
    if explicit_focus:
        return explicit_focus

    asked_skills = {t.question.target_skill.lower() for t in history_turns}
    # Prioritize unasked Partial or Missing required skills, then Verified skills
    ordered = sorted(
        skill_matches,
        key=lambda m: (
            0 if m.status == "Partial" else (1 if m.status == "Missing" else 2),
            0 if m.priority == "Required" else 1,
        ),
    )
    for m in ordered:
        if m.skill.lower() not in asked_skills:
            return m.skill
    return ordered[0].skill if ordered else "System Design & Problem Solving"


def _deterministic_question(
    mode: InterviewMode,
    difficulty: DifficultyLevel,
    target_skill: str,
    jd_profile: JDProfile,
    resume_profile: ResumeProfile,
    turn_num: int,
) -> InterviewQuestion:
    q_id = f"q_{uuid.uuid4().hex[:8]}"
    project_ref = (
        resume_profile.projects[turn_num % len(resume_profile.projects)]
        if resume_profile.projects
        else "your most recent project"
    )

    if mode == "HR":
        prompts = {
            "easy": f"Tell me about a time you learned a new technology like {target_skill} quickly to solve a problem for a project.",
            "medium": f"For the {jd_profile.role_title} role, how do you prioritize closing skill gaps such as {target_skill} while delivering on deadlines?",
            "hard": f"Describe a situation where you received critical technical feedback on {project_ref}. How did you handle disagreement and improve the outcome?",
        }
        focus = ["Ownership and accountability", "Structured STAR storytelling", "Growth mindset"]
    elif mode == "Project-Based":
        prompts = {
            "easy": f"Walk me through the architecture and data flow of '{project_ref}'. Why did you choose that approach?",
            "medium": f"If you had to evolve '{project_ref}' to incorporate {target_skill} for {jd_profile.role_title}, what components would change and why?",
            "hard": f"In '{project_ref}', what are the top failure modes, latency bottlenecks, and evaluation metrics you would monitor in production?",
        }
        focus = ["Architecture trade-offs", "Concrete implementation details", "Failure modes & evaluation"]
    else:
        prompts = {
            "easy": f"Explain the core purpose of {target_skill} and where it fits in a {jd_profile.role_title} workflow.",
            "medium": f"Design a practical solution using {target_skill} for {jd_profile.role_title}. How would you validate output quality and handle edge cases?",
            "hard": f"Compare architectural trade-offs, failure modes, and scaling bottlenecks when deploying {target_skill} in production for {jd_profile.role_title}.",
        }
        focus = ["Technical accuracy", "Architectural trade-offs", "Edge-case & quality handling"]

    return InterviewQuestion(
        question_id=q_id,
        mode=mode,
        difficulty=difficulty,
        target_skill=target_skill,
        question_text=prompts[difficulty],
        rationale=f"Assesses {target_skill} ({mode} mode, {difficulty} level) aligned to {jd_profile.role_title}.",
        expected_focus=focus,
    )


def generate_next_question(
    resume_profile: ResumeProfile,
    jd_profile: JDProfile,
    skill_matches: List[SkillMatchResult],
    mode: InterviewMode,
    difficulty: DifficultyLevel,
    history_turns: List[InterviewTurn],
    focus_skill: Optional[str] = None,
    use_llm: bool = True,
    model: Optional[str] = None,
    api_key: Optional[str] = None,
) -> InterviewQuestion:
    """Generate an adaptive interview question grounded in JD, resume, and prior performance."""
    target_skill = _pick_target_skill(skill_matches, history_turns, focus_skill)
    turn_num = len(history_turns)

    if not use_llm:
        return _deterministic_question(
            mode, difficulty, target_skill, jd_profile, resume_profile, turn_num
        )

    try:
        llm = get_groq_llm(model=model, temperature=0.35, api_key=api_key)
        prior_qs = "\n".join(
            f"- [{t.question.difficulty}] ({t.question.target_skill}): {t.question.question_text} -> Score {t.evaluation.overall_score}/10"
            for t in history_turns[-5:]
        ) or "None yet"
        prior_gaps = ", ".join(
            gap
            for t in history_turns[-3:]
            for gap in t.evaluation.knowledge_gaps
        ) or "None identified yet"
        projects_str = "\n".join(f"- {p}" for p in resume_profile.projects) or "No projects listed"
        resps_str = "\n".join(f"- {r}" for r in jd_profile.responsibilities) or "General role duties"

        llm_q = invoke_structured_json(
            llm,
            system_prompt=(
                "You are an expert technical & career interviewer conducting an adaptive mock interview. "
                "Generate ONE specific, non-generic question matching the requested mode, difficulty, "
                "and target skill, grounded in the candidate's resume and target JD. Do not repeat prior questions."
            ),
            user_prompt=(
                f"INTERVIEW MODE: {mode}\n"
                f"DIFFICULTY: {difficulty}\n"
                f"TARGET SKILL / FOCUS: {target_skill}\n"
                f"TARGET ROLE: {jd_profile.role_title}\n"
                f"JD RESPONSIBILITIES:\n{resps_str}\n\n"
                f"CANDIDATE PROJECTS:\n{projects_str}\n\n"
                f"RECENT QUESTIONS & SCORES:\n{prior_qs}\n"
                f"RECENT KNOWLEDGE GAPS: {prior_gaps}\n"
            ),
            schema_cls=_GeneratedQuestionLLM,
        )
        return InterviewQuestion(
            question_id=f"q_{uuid.uuid4().hex[:8]}",
            mode=mode,
            difficulty=difficulty,
            target_skill=llm_q.target_skill or target_skill,
            question_text=llm_q.question_text,
            rationale=llm_q.rationale,
            expected_focus=llm_q.expected_focus or ["Clarity", "Technical accuracy", "Role relevance"],
        )
    except Exception as exc:
        logger.info("Using deterministic interview question fallback (%s)", type(exc).__name__)
        return _deterministic_question(
            mode, difficulty, target_skill, jd_profile, resume_profile, turn_num
        )


def _heuristic_evaluate_answer(
    question: InterviewQuestion,
    user_answer: str,
) -> AnswerEvaluation:
    """Reasoned non-keyword-only fallback evaluator when LLM is unavailable."""
    text = (user_answer or "").strip()
    words = re.findall(r"\b\w+\b", text)
    word_count = len(words)

    if word_count < 8:
        correctness, depth, clarity, relevance = 2.5, 2.0, 3.5, 3.0
        strengths = ["Attempted a concise response."]
        gaps = [
            f"Answer is too brief ({word_count} words) to demonstrate understanding of {question.target_skill}.",
            "Missing concrete mechanism, trade-offs, or example.",
        ]
        feedback = (
            "Your answer is too short to evaluate technical competence. Expand on the core concept, "
            "give a concrete example, and explain trade-offs or failure handling."
        )
    else:
        has_reasoning = any(
            marker in text.lower()
            for marker in ("because", "therefore", "trade-off", "however", "for example", "such as", "measure", "latency", "accuracy", "evaluate")
        )
        has_structure = "\n" in text or len(re.split(r"[.!?]+", text)) >= 3
        q_tokens = {
            w.lower()
            for w in re.findall(r"\b[a-zA-Z]{4,}\b", question.question_text + " " + question.target_skill)
        }
        a_tokens = {w.lower() for w in words if len(w) >= 4}
        overlap_ratio = len(q_tokens & a_tokens) / max(1, len(q_tokens))

        correctness = min(8.5, 4.5 + (2.0 if has_reasoning else 0.5) + min(2.0, word_count / 45.0))
        depth = min(8.5, 4.0 + (2.5 if has_reasoning else 0.5) + min(2.0, word_count / 55.0))
        clarity = min(9.0, 5.0 + (2.0 if has_structure else 0.5) + min(2.0, word_count / 60.0))
        relevance = min(9.0, 4.5 + min(4.5, overlap_ratio * 8.0 + (1.5 if has_reasoning else 0.0)))

        strengths = []
        if has_reasoning:
            strengths.append("Includes causal reasoning, examples, or trade-off discussion.")
        if has_structure:
            strengths.append("Structured explanation across multiple clear points.")
        if not strengths:
            strengths.append("Addresses the general topic area of the question.")

        gaps = []
        if not has_reasoning:
            gaps.append(f"Lacks concrete examples, trade-offs, or validation strategy for {question.target_skill}.")
        if word_count < 35:
            gaps.append("Could provide deeper architectural or implementation detail.")

        feedback = (
            f"Evaluated using offline heuristic rubric (connect Groq API key for semantic LLM grading). "
            f"Focus next on deeper architectural trade-offs and concrete evaluation metrics for {question.target_skill}."
        )

    overall = round(0.35 * correctness + 0.30 * depth + 0.20 * relevance + 0.15 * clarity, 2)
    next_diff = adapt_difficulty(question.difficulty, overall)

    return AnswerEvaluation(
        correctness=round(correctness, 1),
        technical_depth=round(depth, 1),
        clarity=round(clarity, 1),
        relevance=round(relevance, 1),
        overall_score=overall,
        strengths=strengths,
        knowledge_gaps=gaps or [f"Further edge-case depth on {question.target_skill}"],
        feedback=feedback,
        next_difficulty=next_diff,
        recommended_focus=gaps[0] if gaps else f"Advance to {next_diff} {question.target_skill} scenarios",
    )


def evaluate_interview_answer(
    question: InterviewQuestion,
    user_answer: str,
    jd_profile: JDProfile,
    resume_profile: ResumeProfile,
    use_llm: bool = True,
    model: Optional[str] = None,
    api_key: Optional[str] = None,
) -> AnswerEvaluation:
    """Evaluate a candidate's answer semantically across correctness, depth, clarity, and relevance."""
    cleaned_answer = (user_answer or "").strip()
    if not cleaned_answer:
        raise ValueError("Please enter an answer before submitting for evaluation.")

    if not use_llm:
        return _heuristic_evaluate_answer(question, cleaned_answer)

    try:
        llm = get_groq_llm(model=model, temperature=0.15, api_key=api_key)
        eval_out = invoke_structured_json(
            llm,
            system_prompt=(
                "You are a senior hiring manager evaluating an interview answer. "
                "Do NOT grade by simple keyword matching — evaluate conceptual correctness, "
                "engineering/technical depth, clarity of communication, and relevance to the question "
                "and target role. Be fair, specific, and constructive."
            ),
            user_prompt=(
                f"TARGET ROLE: {jd_profile.role_title}\n"
                f"CANDIDATE LEVEL: {resume_profile.candidate_level}\n"
                f"INTERVIEW MODE: {question.mode} | DIFFICULTY: {question.difficulty}\n"
                f"TARGET SKILL: {question.target_skill}\n"
                f"QUESTION: {question.question_text}\n"
                f"EXPECTED FOCUS: {', '.join(question.expected_focus)}\n\n"
                f"CANDIDATE ANSWER:\n{cleaned_answer}\n"
            ),
            schema_cls=_AnswerEvalLLM,
        )
        overall = round(
            0.35 * eval_out.correctness
            + 0.30 * eval_out.technical_depth
            + 0.20 * eval_out.relevance
            + 0.15 * eval_out.clarity,
            2,
        )
        next_diff = adapt_difficulty(question.difficulty, overall)
        return AnswerEvaluation(
            correctness=round(eval_out.correctness, 1),
            technical_depth=round(eval_out.technical_depth, 1),
            clarity=round(eval_out.clarity, 1),
            relevance=round(eval_out.relevance, 1),
            overall_score=overall,
            strengths=eval_out.strengths,
            knowledge_gaps=eval_out.knowledge_gaps,
            feedback=eval_out.feedback,
            next_difficulty=next_diff,
            recommended_focus=eval_out.recommended_focus
            or (eval_out.knowledge_gaps[0] if eval_out.knowledge_gaps else question.target_skill),
        )
    except Exception as exc:
        logger.info("Using heuristic answer evaluation fallback (%s)", type(exc).__name__)
        return _heuristic_evaluate_answer(question, cleaned_answer)


def build_final_interview_report(
    session_id: str,
    mode: InterviewMode,
    turns: List[InterviewTurn],
    use_llm: bool = True,
    model: Optional[str] = None,
    api_key: Optional[str] = None,
) -> InterviewReport:
    """Compile strengths, weaknesses, knowledge gaps, and revision topics across interview turns."""
    if not turns:
        raise ValueError("Cannot generate a final report before answering at least one question.")

    n = len(turns)
    dim_avgs: Dict[str, float] = {
        "Correctness": round(sum(t.evaluation.correctness for t in turns) / n, 2),
        "Technical Depth": round(sum(t.evaluation.technical_depth for t in turns) / n, 2),
        "Clarity": round(sum(t.evaluation.clarity for t in turns) / n, 2),
        "Relevance": round(sum(t.evaluation.relevance for t in turns) / n, 2),
    }
    avg_score = round(sum(t.evaluation.overall_score for t in turns) / n, 2)

    all_strengths = list(dict.fromkeys(s for t in turns for s in t.evaluation.strengths))
    all_gaps = list(dict.fromkeys(g for t in turns for g in t.evaluation.knowledge_gaps))
    weak_skills = list(
        dict.fromkeys(
            t.question.target_skill
            for t in turns
            if t.evaluation.overall_score < 6.5
        )
    )

    if use_llm:
        try:
            llm = get_groq_llm(model=model, temperature=0.2, api_key=api_key)
            transcript = "\n\n".join(
                f"Turn {t.turn_index} [{t.question.mode} | {t.question.difficulty} | {t.question.target_skill}]\n"
                f"Q: {t.question.question_text}\n"
                f"Score: {t.evaluation.overall_score}/10 | Gaps: {', '.join(t.evaluation.knowledge_gaps)}"
                for t in turns
            )
            llm_rep = invoke_structured_json(
                llm,
                system_prompt="Synthesize a concise, actionable final interview performance report.",
                user_prompt=f"INTERVIEW SUMMARY:\n{transcript}",
                schema_cls=_FinalReportLLM,
            )
            return InterviewReport(
                session_id=session_id,
                mode=mode,
                questions_answered=n,
                average_score=avg_score,
                dimension_averages=dim_avgs,
                strengths=llm_rep.strengths or all_strengths[:5],
                weaknesses=llm_rep.weaknesses or weak_skills,
                knowledge_gaps=llm_rep.knowledge_gaps or all_gaps[:6],
                revision_topics=llm_rep.revision_topics or weak_skills or [turns[-1].question.target_skill],
                summary=llm_rep.summary,
            )
        except Exception as exc:
            logger.info("Using deterministic final interview report (%s)", type(exc).__name__)

    return InterviewReport(
        session_id=session_id,
        mode=mode,
        questions_answered=n,
        average_score=avg_score,
        dimension_averages=dim_avgs,
        strengths=all_strengths[:5] or ["Completed structured interview turns."],
        weaknesses=weak_skills or ["Deepen production-scale trade-off explanations."],
        knowledge_gaps=all_gaps[:6],
        revision_topics=weak_skills or [t.question.target_skill for t in turns[:3]],
        summary=(
            f"Completed {n} {mode} interview question(s) with an average score of {avg_score}/10. "
            f"Highest dimension: {max(dim_avgs, key=dim_avgs.get)}; "  # type: ignore[arg-type]
            f"Focus revision on: {', '.join(weak_skills or [turns[-1].question.target_skill])}."
        ),
    )
