from __future__ import annotations

import re
from typing import Dict, List, Optional

from pydantic import BaseModel, Field

from src.config import get_safe_logger
from src.llm_utils import get_groq_llm, invoke_structured_json
from src.models import (
    JDProfile,
    ResumeProfile,
    RoadmapItem,
    SkillMatchResult,
)

logger = get_safe_logger(__name__)


class _RoadmapLLMItem(BaseModel):
    skill: str
    why_required: str
    learning_objectives: List[str] = Field(default_factory=list)
    practical_assignments: List[str] = Field(default_factory=list)
    mini_project: str
    completion_criteria: str
    estimated_hours: int = 8


class _RoadmapLLMResponse(BaseModel):
    items: List[_RoadmapLLMItem] = Field(default_factory=list)


def _slugify(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", value.lower()).strip("_") or "skill"


def _find_related_responsibility(skill: str, jd_profile: JDProfile) -> str:
    tokens = [t for t in re.split(r"[^a-z0-9]+", skill.lower()) if len(t) >= 3]
    for resp in jd_profile.responsibilities:
        lowered = resp.lower()
        if any(tok in lowered for tok in tokens):
            return resp
    if jd_profile.responsibilities:
        return jd_profile.responsibilities[0]
    return f"Core capability for {jd_profile.role_title}"


def _deterministic_roadmap_item(
    match: SkillMatchResult,
    rank: int,
    jd_profile: JDProfile,
    resume_profile: ResumeProfile,
) -> RoadmapItem:
    skill = match.skill
    linked_resp = _find_related_responsibility(skill, jd_profile)
    existing_project = (
        resume_profile.projects[0]
        if resume_profile.projects
        else "your existing Python/ML project"
    )
    hours = 6 if match.status == "Partial" else 12
    action_verb = "Deepen & verify" if match.status == "Partial" else "Learn & implement"

    why_required = (
        f"Target role ({jd_profile.role_title}) lists '{skill}' as {match.priority}; "
        f"directly supports responsibility: \"{linked_resp}\". "
        f"Current status is {match.status} ({match.evidence_section})."
    )

    objectives = [
        f"Understand core architecture, patterns, and trade-offs of {skill} for {jd_profile.role_title}.",
        f"{action_verb} {skill} with reproducible code and automated verification.",
        f"Document measurable outcomes on your resume under Projects or Experience.",
    ]
    assignments = [
        f"Build a focused sandbox module applying {skill} to a real workflow from '{linked_resp[:80]}'.",
        f"Upgrade '{existing_project[:70]}' by integrating {skill} with error handling and unit tests.",
    ]
    mini_project = (
        f"Role-Aligned {skill} Mini-Project: Create an end-to-end prototype for {jd_profile.role_title} "
        f"demonstrating {skill} with a README, sample inputs/outputs, and test coverage."
    )
    completion_criteria = (
        f"Working repository with passing tests, documented architecture decisions, and 2 quantified "
        f"resume bullets proving hands-on {skill} experience."
    )

    return RoadmapItem(
        item_id=f"rm_{_slugify(skill)}",
        skill=skill,
        current_status=match.status,
        priority_rank=rank,
        why_required=why_required,
        learning_objectives=objectives,
        practical_assignments=assignments,
        mini_project=mini_project,
        completion_criteria=completion_criteria,
        estimated_hours=hours,
        progress_status="Not Started",
        notes="",
    )


def generate_personalized_roadmap(
    skill_matches: List[SkillMatchResult],
    jd_profile: JDProfile,
    resume_profile: ResumeProfile,
    use_llm: bool = True,
    model: Optional[str] = None,
    api_key: Optional[str] = None,
) -> List[RoadmapItem]:
    """Generate a prioritized, JD-linked learning roadmap for Missing and Partial skills."""
    gap_matches_raw = [m for m in skill_matches if m.status in ("Missing", "Partial")]
    # Rank: Required+Missing (0), Required+Partial (1), Preferred+Missing (2), Preferred+Partial (3)
    gap_matches_raw.sort(
        key=lambda m: (
            0 if m.priority == "Required" else 1,
            0 if m.status == "Missing" else 1,
            m.skill.lower(),
        )
    )
    seen_ids: set[str] = set()
    gap_matches: List[SkillMatchResult] = []
    for m in gap_matches_raw:
        slug = _slugify(m.skill)
        if slug not in seen_ids:
            seen_ids.add(slug)
            gap_matches.append(m)

    if not gap_matches:
        return []

    base_items = [
        _deterministic_roadmap_item(match, idx + 1, jd_profile, resume_profile)
        for idx, match in enumerate(gap_matches)
    ]

    if not use_llm:
        return base_items

    try:
        llm = get_groq_llm(model=model, temperature=0.25, api_key=api_key)
        gap_summary = "\n".join(
            f"- {m.skill} | Priority: {m.priority} | Status: {m.status} | Evidence: {m.evidence}"
            for m in gap_matches
        )
        resp_text = "\n".join(f"- {r}" for r in jd_profile.responsibilities) or "Not explicitly listed"
        proj_text = "\n".join(f"- {p}" for p in resume_profile.projects) or "None listed"

        llm_out = invoke_structured_json(
            llm,
            system_prompt=(
                "You are a Senior AI Career Mentor creating a practical, non-generic learning roadmap. "
                "Every item MUST explicitly connect to the target job description responsibilities and "
                "build upon the candidate's existing background."
            ),
            user_prompt=(
                f"TARGET ROLE: {jd_profile.role_title}\n"
                f"JD RESPONSIBILITIES:\n{resp_text}\n\n"
                f"CANDIDATE EXISTING PROJECTS:\n{proj_text}\n\n"
                f"SKILLS NEEDING IMPROVEMENT:\n{gap_summary}\n\n"
                "Generate one roadmap entry for EACH skill listed above in the exact same skill name."
            ),
            schema_cls=_RoadmapLLMResponse,
        )

        llm_by_skill: Dict[str, _RoadmapLLMItem] = {
            item.skill.strip().lower(): item for item in llm_out.items
        }
        enriched: List[RoadmapItem] = []
        for base in base_items:
            matched_llm = llm_by_skill.get(base.skill.lower())
            if matched_llm:
                enriched.append(
                    base.model_copy(
                        update={
                            "why_required": matched_llm.why_required or base.why_required,
                            "learning_objectives": matched_llm.learning_objectives or base.learning_objectives,
                            "practical_assignments": matched_llm.practical_assignments or base.practical_assignments,
                            "mini_project": matched_llm.mini_project or base.mini_project,
                            "completion_criteria": matched_llm.completion_criteria or base.completion_criteria,
                            "estimated_hours": max(2, min(60, matched_llm.estimated_hours or base.estimated_hours)),
                        }
                    )
                )
            else:
                enriched.append(base)
        return enriched
    except Exception as exc:
        logger.info("Roadmap fell back to deterministic generation (%s)", type(exc).__name__)
        return base_items


def recommend_next_actions(
    roadmap_items: List[RoadmapItem],
    jd_profile: JDProfile,
) -> Dict[str, object]:
    """Compute progress metrics and prioritized recommendations from incomplete skills."""
    total = len(roadmap_items)
    completed = [i for i in roadmap_items if i.progress_status == "Completed"]
    in_progress = [i for i in roadmap_items if i.progress_status == "In Progress"]
    not_started = [i for i in roadmap_items if i.progress_status == "Not Started"]
    incomplete = in_progress + not_started

    total_hours = sum(i.estimated_hours for i in roadmap_items)
    remaining_hours = sum(i.estimated_hours for i in incomplete)
    completion_pct = round((len(completed) / total * 100.0), 1) if total else 100.0

    next_focus = incomplete[:3]
    summary_lines = [
        f"{item.skill} ({item.progress_status}, ~{item.estimated_hours}h): {item.mini_project}"
        for item in next_focus
    ]

    return {
        "role_title": jd_profile.role_title,
        "total_items": total,
        "completed_count": len(completed),
        "in_progress_count": len(in_progress),
        "not_started_count": len(not_started),
        "completion_pct": completion_pct,
        "total_hours": total_hours,
        "remaining_hours": remaining_hours,
        "next_focus_items": next_focus,
        "recommendations": summary_lines,
    }
