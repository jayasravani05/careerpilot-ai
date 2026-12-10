from __future__ import annotations

import json
from typing import Any, Dict, List, Optional

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from src.agents.state import CareerPilotState
from src.config import get_groq_api_key, get_safe_logger
from src.llm_utils import get_groq_llm, invoke_structured_json
from src.models import (
    AnswerEvaluation,
    GapAnalysisReport,
    InterviewQuestion,
    InterviewTurn,
    JDProfile,
    ResumeProfile,
    RoadmapItem,
    ScoreBreakdown,
    SkillMatchResult,
)
from src.persistence import PersistenceStore
from src.skill_engine import (
    extract_jd_profile_deterministic,
    extract_resume_profile_deterministic,
)
from src.tools import (
    compute_explainable_score_tool,
    evaluate_interview_answer_tool,
    generate_interview_question_tool,
    generate_learning_roadmap_tool,
    verify_skill_evidence_tool,
)

logger = get_safe_logger(__name__)


class _GapLLMOutput(BaseModel):
    readiness_level: str
    executive_summary: str
    verified_strengths: List[str] = Field(default_factory=list)
    critical_gaps: List[str] = Field(default_factory=list)
    partial_skill_risks: List[str] = Field(default_factory=list)
    resume_improvements: List[str] = Field(default_factory=list)


def _should_use_llm(state: CareerPilotState) -> bool:
    if not state.get("use_llm", True):
        return False
    return get_groq_api_key(state.get("api_key")) is not None


def _append_trace(state: CareerPilotState, node_name: str) -> List[str]:
    return [*state.get("node_trace", []), node_name]


def _append_tool(
    state: CareerPilotState,
    agent: str,
    tool_name: str,
    summary: str,
) -> List[Dict[str, Any]]:
    return [
        *state.get("tool_trace", []),
        {"agent": agent, "tool": tool_name, "summary": summary},
    ]


# ------------------------------------------------------------------
# Node 1: Resume Analyzer Agent
# ------------------------------------------------------------------
def resume_analyzer_node(state: CareerPilotState) -> Dict[str, Any]:
    """Parse uploaded resume into structured sections, projects, and listed vs proven skills."""
    resume_text = state.get("resume_text", "")
    det_profile = extract_resume_profile_deterministic(resume_text)
    extraction_mode = "deterministic"

    if _should_use_llm(state):
        try:
            llm = get_groq_llm(
                model=state.get("model_name"),
                temperature=0.1,
                api_key=state.get("api_key"),
            )

            class _ResumeExtract(BaseModel):
                candidate_level: str
                summary: str
                listed_skills: List[str] = Field(default_factory=list)
                demonstrated_skills: List[str] = Field(default_factory=list)
                projects: List[str] = Field(default_factory=list)
                experience_highlights: List[str] = Field(default_factory=list)

            parsed = invoke_structured_json(
                llm,
                system_prompt=(
                    "You are the Resume Analyzer Agent. Extract ONLY factual entries present "
                    "in the resume. Strictly separate listed_skills (written in a skills list) "
                    "from demonstrated_skills (proven in Projects or Experience)."
                ),
                user_prompt=f"RESUME:\n{resume_text}",
                schema_cls=_ResumeExtract,
            )
            det_profile = ResumeProfile(
                candidate_level=parsed.candidate_level or det_profile.candidate_level,
                summary=parsed.summary or det_profile.summary,
                sections=det_profile.sections,
                listed_skills=parsed.listed_skills or det_profile.listed_skills,
                demonstrated_skills=parsed.demonstrated_skills or det_profile.demonstrated_skills,
                projects=parsed.projects or det_profile.projects,
                experience_highlights=parsed.experience_highlights or det_profile.experience_highlights,
            )
            extraction_mode = "llm+deterministic"
        except Exception as exc:
            logger.info("Resume Analyzer fell back to deterministic (%s)", type(exc).__name__)

    return {
        "resume_profile": det_profile.model_dump(),
        "extraction_mode": extraction_mode,
        "node_trace": _append_trace(state, "Resume Analyzer Agent"),
    }


# ------------------------------------------------------------------
# Node 2: Job Description Analyzer Agent
# ------------------------------------------------------------------
def jd_analyzer_node(state: CareerPilotState) -> Dict[str, Any]:
    """Extract target role, responsibilities, and prioritized requirements from the JD."""
    jd_text = state.get("jd_text", "")
    det_jd = extract_jd_profile_deterministic(jd_text)

    if _should_use_llm(state):
        try:
            llm = get_groq_llm(
                model=state.get("model_name"),
                temperature=0.1,
                api_key=state.get("api_key"),
            )

            class _JDExtract(BaseModel):
                role_title: str
                seniority: str
                responsibilities: List[str] = Field(default_factory=list)
                requirements: List[Dict[str, Any]] = Field(default_factory=list)

            parsed = invoke_structured_json(
                llm,
                system_prompt=(
                    "You are the Job Description Analyzer Agent. Extract the exact role title, "
                    "seniority, concrete responsibilities, and skill requirements (each with "
                    "skill, priority='Required' or 'Preferred', category, expected_context)."
                ),
                user_prompt=f"JOB DESCRIPTION:\n{jd_text}",
                schema_cls=_JDExtract,
            )
            from src.models import JobRequirement

            llm_reqs: List[JobRequirement] = []
            for r in parsed.requirements:
                try:
                    llm_reqs.append(JobRequirement.model_validate(r))
                except Exception:
                    continue

            merged_reqs = det_jd.requirements[:]
            seen = {req.skill.lower() for req in merged_reqs}
            for req in llm_reqs:
                if req.skill.lower() not in seen:
                    seen.add(req.skill.lower())
                    merged_reqs.append(req)

            det_jd = JDProfile(
                role_title=parsed.role_title or det_jd.role_title,
                seniority=parsed.seniority or det_jd.seniority,
                responsibilities=parsed.responsibilities or det_jd.responsibilities,
                requirements=merged_reqs,
            )
        except Exception as exc:
            logger.info("JD Analyzer fell back to deterministic (%s)", type(exc).__name__)

    return {
        "jd_profile": det_jd.model_dump(),
        "node_trace": _append_trace(state, "Job Description Analyzer Agent"),
    }


# ------------------------------------------------------------------
# Node 3: Skill Evidence Matching Agent (with Tool Calling)
# ------------------------------------------------------------------
def skill_evidence_matcher_node(state: CareerPilotState) -> Dict[str, Any]:
    """Match JD requirements against resume sections via bound verification & scoring tools."""
    resume_profile_json = json.dumps(state.get("resume_profile", {}))
    jd_profile_json = json.dumps(state.get("jd_profile", {}))
    resume_text = state.get("resume_text", "")
    jd_text = state.get("jd_text", "")

    tool_trace = list(state.get("tool_trace", []))

    # Demonstrate real LLM tool binding when Groq key is available
    if _should_use_llm(state):
        try:
            llm = get_groq_llm(
                model=state.get("model_name"),
                temperature=0.0,
                api_key=state.get("api_key"),
            )
            bound = llm.bind_tools([verify_skill_evidence_tool, compute_explainable_score_tool])
            ai_msg = bound.invoke(
                [
                    SystemMessage(
                        content=(
                            "You are the Skill Evidence Matching Agent. Select the skill evidence "
                            "verification tool to audit the candidate's resume against JD requirements."
                        )
                    ),
                    HumanMessage(
                        content=(
                            "Verify skill evidence for the parsed resume and JD profiles, "
                            "then calculate the explainable match score."
                        )
                    ),
                ]
            )
            if getattr(ai_msg, "tool_calls", None):
                tool_trace.append(
                    {
                        "agent": "Skill Evidence Matching Agent",
                        "tool": "llm.bind_tools_dispatch",
                        "summary": f"Model selected {[tc['name'] for tc in ai_msg.tool_calls]}",
                    }
                )
        except Exception as exc:
            logger.debug("LLM tool-bind dispatch skipped (%s)", type(exc).__name__)

    matches_list = verify_skill_evidence_tool.invoke(
        {
            "resume_profile_json": resume_profile_json,
            "jd_profile_json": jd_profile_json,
        }
    )
    tool_trace.append(
        {
            "agent": "Skill Evidence Matching Agent",
            "tool": "verify_skill_evidence_tool",
            "summary": f"Evaluated {len(matches_list)} JD requirements with section-level evidence",
        }
    )

    score_dict = compute_explainable_score_tool.invoke(
        {
            "skill_matches_json": json.dumps(matches_list),
            "resume_text": resume_text,
            "jd_text": jd_text,
        }
    )
    tool_trace.append(
        {
            "agent": "Skill Evidence Matching Agent",
            "tool": "compute_explainable_score_tool",
            "summary": f"Computed explainable match score = {score_dict.get('overall_score')}%",
        }
    )

    return {
        "skill_matches": matches_list,
        "score_breakdown": score_dict,
        "node_trace": _append_trace(state, "Skill Evidence Matching Agent"),
        "tool_trace": tool_trace,
    }


# ------------------------------------------------------------------
# Node 4: Career Gap Analysis Agent
# ------------------------------------------------------------------
def career_gap_analyzer_node(state: CareerPilotState) -> Dict[str, Any]:
    """Synthesize verified strengths, critical gaps, partial-skill risks, and resume fixes."""
    matches = [SkillMatchResult.model_validate(m) for m in state.get("skill_matches", [])]
    score = ScoreBreakdown.model_validate(state.get("score_breakdown", {"overall_score": 0, "skill_coverage_score": 0, "evidence_depth_score": 0, "role_alignment_score": 0}))
    jd_profile = JDProfile.model_validate(state.get("jd_profile", {}))

    verified = [m for m in matches if m.status == "Verified"]
    partial = [m for m in matches if m.status == "Partial"]
    missing = [m for m in matches if m.status == "Missing"]

    if score.overall_score >= 75:
        readiness = "Strong Fit"
    elif score.overall_score >= 55:
        readiness = "Competitive Fit"
    elif score.overall_score >= 35:
        readiness = "Developing Fit"
    else:
        readiness = "Early Readiness"

    verified_strengths = [f"{m.skill} ({m.evidence_section}): {m.evidence}" for m in verified]
    critical_gaps = [
        f"{m.skill} [{m.priority}]: {m.evidence}"
        for m in sorted(missing, key=lambda x: 0 if x.priority == "Required" else 1)
    ]
    partial_risks = [
        f"{m.skill} [{m.priority}]: {m.evidence}"
        for m in partial
    ]
    resume_improvements = [m.recommended_improvement for m in (missing + partial)[:6]]
    exec_summary = (
        f"Candidate shows {readiness} ({score.overall_score}% CareerPilot Match Score) for "
        f"{jd_profile.role_title}: {len(verified)} Verified, {len(partial)} Partial, "
        f"and {len(missing)} Missing skills across {len(matches)} extracted requirements."
    )

    report = GapAnalysisReport(
        readiness_level=readiness,
        executive_summary=exec_summary,
        verified_strengths=verified_strengths,
        critical_gaps=critical_gaps,
        partial_skill_risks=partial_risks,
        resume_improvements=resume_improvements,
    )

    if _should_use_llm(state) and matches:
        try:
            llm = get_groq_llm(
                model=state.get("model_name"),
                temperature=0.2,
                api_key=state.get("api_key"),
            )
            evidence_lines = "\n".join(
                f"- {m.skill} ({m.priority}): {m.status} | {m.evidence}"
                for m in matches
            )
            llm_gap = invoke_structured_json(
                llm,
                system_prompt=(
                    "You are the Career Gap Analysis Agent. Synthesize a sharp, honest gap analysis "
                    "based STRICTLY on the verified evidence table. Do NOT claim listed-only skills are proven."
                ),
                user_prompt=(
                    f"TARGET ROLE: {jd_profile.role_title}\n"
                    f"EXPLAINABLE SCORE: {score.overall_score}% (Coverage {score.skill_coverage_score}%, "
                    f"Evidence Depth {score.evidence_depth_score}%)\n"
                    f"SKILL EVIDENCE:\n{evidence_lines}"
                ),
                schema_cls=_GapLLMOutput,
            )
            report = GapAnalysisReport(
                readiness_level=readiness,
                executive_summary=llm_gap.executive_summary or exec_summary,
                verified_strengths=llm_gap.verified_strengths or verified_strengths,
                critical_gaps=llm_gap.critical_gaps or critical_gaps,
                partial_skill_risks=llm_gap.partial_skill_risks or partial_risks,
                resume_improvements=llm_gap.resume_improvements or resume_improvements,
            )
        except Exception as exc:
            logger.info("Career Gap Analyzer used deterministic synthesis (%s)", type(exc).__name__)

    return {
        "gap_report": report.model_dump(),
        "node_trace": _append_trace(state, "Career Gap Analysis Agent"),
    }


# ------------------------------------------------------------------
# Node 5: Learning Roadmap Agent
# ------------------------------------------------------------------
def learning_roadmap_agent_node(state: CareerPilotState) -> Dict[str, Any]:
    """Generate JD-linked roadmap items via tool call and preserve persisted progress."""
    use_llm = _should_use_llm(state)
    roadmap_dicts = generate_learning_roadmap_tool.invoke(
        {
            "skill_matches_json": json.dumps(state.get("skill_matches", [])),
            "jd_profile_json": json.dumps(state.get("jd_profile", {})),
            "resume_profile_json": json.dumps(state.get("resume_profile", {})),
            "use_llm": use_llm,
        }
    )

    items = [RoadmapItem.model_validate(item) for item in roadmap_dicts]
    user_id = state.get("user_id")
    workspace_hash = state.get("workspace_hash")
    if user_id and workspace_hash:
        try:
            store = PersistenceStore()
            items = store.save_roadmap_items(
                user_id, workspace_hash, items, preserve_existing_progress=True
            )
        except Exception as exc:
            logger.warning("Could not persist roadmap items (%s)", type(exc).__name__)

    return {
        "roadmap_items": [i.model_dump() for i in items],
        "node_trace": _append_trace(state, "Learning Roadmap Agent"),
        "tool_trace": _append_tool(
            state,
            "Learning Roadmap Agent",
            "generate_learning_roadmap_tool",
            f"Generated {len(items)} JD-linked learning milestones",
        ),
    }


# ------------------------------------------------------------------
# Node 6: Interview Preparation Agent
# ------------------------------------------------------------------
def interview_prep_agent_node(state: CareerPilotState) -> Dict[str, Any]:
    """Generate an adaptive interview question tailored to JD, resume, and difficulty."""
    use_llm = _should_use_llm(state)
    mode = state.get("interview_mode", "Technical")
    difficulty = state.get("current_difficulty", "medium")
    question_dict = generate_interview_question_tool.invoke(
        {
            "resume_profile_json": json.dumps(state.get("resume_profile", {})),
            "jd_profile_json": json.dumps(state.get("jd_profile", {})),
            "skill_matches_json": json.dumps(state.get("skill_matches", [])),
            "mode": mode,
            "difficulty": difficulty,
            "history_turns_json": json.dumps(state.get("interview_history", [])),
            "focus_skill": state.get("focus_skill"),
            "use_llm": use_llm,
        }
    )
    q = InterviewQuestion.model_validate(question_dict)
    return {
        "active_question": q.model_dump(),
        "node_trace": _append_trace(state, "Interview Preparation Agent"),
        "tool_trace": _append_tool(
            state,
            "Interview Preparation Agent",
            "generate_interview_question_tool",
            f"Prepared {q.mode} question ({q.difficulty}) targeting {q.target_skill}",
        ),
    }


# ------------------------------------------------------------------
# Node 7: Performance Evaluation Agent
# ------------------------------------------------------------------
def performance_evaluator_node(state: CareerPilotState) -> Dict[str, Any]:
    """Evaluate user interview answer across 4 dimensions and adapt difficulty."""
    active_q = state.get("active_question")
    user_answer = state.get("user_answer", "")
    if not active_q:
        return {
            "errors": [*state.get("errors", []), "No active question to evaluate."],
            "node_trace": _append_trace(state, "Performance Evaluation Agent"),
        }

    use_llm = _should_use_llm(state)
    eval_dict = evaluate_interview_answer_tool.invoke(
        {
            "question_json": json.dumps(active_q),
            "user_answer": user_answer,
            "jd_profile_json": json.dumps(state.get("jd_profile", {})),
            "resume_profile_json": json.dumps(state.get("resume_profile", {})),
            "use_llm": use_llm,
        }
    )
    evaluation = AnswerEvaluation.model_validate(eval_dict)
    question_obj = InterviewQuestion.model_validate(active_q)
    history = list(state.get("interview_history", []))
    new_turn = InterviewTurn(
        turn_index=len(history) + 1,
        question=question_obj,
        user_answer=user_answer,
        evaluation=evaluation,
    )
    history.append(new_turn.model_dump())

    return {
        "last_evaluation": evaluation.model_dump(),
        "current_difficulty": evaluation.next_difficulty,
        "focus_skill": (
            evaluation.knowledge_gaps[0].split(":")[0][:40]
            if evaluation.overall_score < 5.5 and evaluation.knowledge_gaps
            else None
        ),
        "interview_history": history,
        "user_answer": "",
        "node_trace": _append_trace(state, "Performance Evaluation Agent"),
        "tool_trace": _append_tool(
            state,
            "Performance Evaluation Agent",
            "evaluate_interview_answer_tool",
            f"Scored {evaluation.overall_score}/10 -> next difficulty: {evaluation.next_difficulty}",
        ),
    }
