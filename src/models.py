from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field

SkillStatus = Literal["Verified", "Partial", "Missing"]
SkillPriority = Literal["Required", "Preferred"]
ProgressStatus = Literal["Not Started", "In Progress", "Completed"]
InterviewMode = Literal["Technical", "HR", "Project-Based"]
DifficultyLevel = Literal["easy", "medium", "hard"]


class ResumeProfile(BaseModel):
    """Structured representation of an uploaded candidate resume."""

    candidate_level: str = "Entry-Level / Early Career"
    summary: str = ""
    sections: Dict[str, str] = Field(default_factory=dict)
    listed_skills: List[str] = Field(default_factory=list)
    demonstrated_skills: List[str] = Field(default_factory=list)
    projects: List[str] = Field(default_factory=list)
    experience_highlights: List[str] = Field(default_factory=list)


class JobRequirement(BaseModel):
    """Single extracted requirement from a Job Description."""

    skill: str
    priority: SkillPriority = "Required"
    category: str = "Technical"
    expected_context: str = ""
    aliases: List[str] = Field(default_factory=list)


class JDProfile(BaseModel):
    """Structured representation of a target Job Description."""

    role_title: str = "Target Role"
    seniority: str = "Mid / Entry"
    responsibilities: List[str] = Field(default_factory=list)
    requirements: List[JobRequirement] = Field(default_factory=list)


class SkillMatchResult(BaseModel):
    """Evidence-backed assessment of one job requirement against the resume."""

    skill: str
    priority: SkillPriority = "Required"
    in_resume: bool = False
    status: SkillStatus = "Missing"
    evidence: str = "No supporting evidence found."
    evidence_section: str = "None"
    confidence: float = Field(default=0.8, ge=0.0, le=1.0)
    confidence_label: str = "High"
    recommended_improvement: str = ""
    weight: float = 1.0
    score_contribution: float = 0.0


class ScoreBreakdown(BaseModel):
    """Deterministic, explainable match score and its exact components."""

    overall_score: float = Field(ge=0.0, le=100.0)
    skill_coverage_score: float = Field(ge=0.0, le=100.0)
    evidence_depth_score: float = Field(ge=0.0, le=100.0)
    role_alignment_score: float = Field(ge=0.0, le=100.0)
    required_verified: int = 0
    required_partial: int = 0
    required_missing: int = 0
    preferred_verified: int = 0
    preferred_partial: int = 0
    preferred_missing: int = 0
    total_weight: float = 0.0
    earned_weight: float = 0.0
    formula_description: str = (
        "Overall = 0.65 * Skill Coverage (Required=1.0, Preferred=0.5; "
        "Verified=1.0, Partial=0.5, Missing=0.0) + "
        "0.20 * Evidence Depth (% matched skills with project/experience proof) + "
        "0.15 * Role Alignment (semantic/lexical similarity between resume & JD)"
    )
    disclaimer: str = (
        "CareerPilot Explainable Match Score — computed deterministically from "
        "extracted requirements and verified resume evidence. Not an official ATS score."
    )


class GapAnalysisReport(BaseModel):
    """Strategic gap analysis synthesized from skill evidence matches."""

    readiness_level: str = "Developing Fit"
    executive_summary: str = ""
    verified_strengths: List[str] = Field(default_factory=list)
    critical_gaps: List[str] = Field(default_factory=list)
    partial_skill_risks: List[str] = Field(default_factory=list)
    resume_improvements: List[str] = Field(default_factory=list)


class RoadmapItem(BaseModel):
    """Actionable learning item tied to a specific JD skill gap."""

    item_id: str
    skill: str
    current_status: SkillStatus
    priority_rank: int = 1
    why_required: str
    learning_objectives: List[str] = Field(default_factory=list)
    practical_assignments: List[str] = Field(default_factory=list)
    mini_project: str = ""
    completion_criteria: str = ""
    estimated_hours: int = 8
    progress_status: ProgressStatus = "Not Started"
    notes: str = ""


class InterviewQuestion(BaseModel):
    """Structured interview question grounded in JD & resume context."""

    question_id: str
    mode: InterviewMode = "Technical"
    difficulty: DifficultyLevel = "medium"
    target_skill: str = "General"
    question_text: str
    rationale: str = ""
    expected_focus: List[str] = Field(default_factory=list)


class AnswerEvaluation(BaseModel):
    """Multi-dimensional rubric evaluation of a candidate's interview answer."""

    correctness: float = Field(ge=0.0, le=10.0)
    technical_depth: float = Field(ge=0.0, le=10.0)
    clarity: float = Field(ge=0.0, le=10.0)
    relevance: float = Field(ge=0.0, le=10.0)
    overall_score: float = Field(ge=0.0, le=10.0)
    strengths: List[str] = Field(default_factory=list)
    knowledge_gaps: List[str] = Field(default_factory=list)
    feedback: str = ""
    next_difficulty: DifficultyLevel = "medium"
    recommended_focus: str = ""


class InterviewTurn(BaseModel):
    """Completed interview turn combining question, user answer, and evaluation."""

    turn_index: int
    question: InterviewQuestion
    user_answer: str
    evaluation: AnswerEvaluation


class InterviewReport(BaseModel):
    """Final performance summary across an interview session."""

    session_id: str
    mode: InterviewMode
    questions_answered: int
    average_score: float
    dimension_averages: Dict[str, float] = Field(default_factory=dict)
    strengths: List[str] = Field(default_factory=list)
    weaknesses: List[str] = Field(default_factory=list)
    knowledge_gaps: List[str] = Field(default_factory=list)
    revision_topics: List[str] = Field(default_factory=list)
    summary: str = ""


class EvalMetricResult(BaseModel):
    """Single evaluation metric distinguishing unavailable from zero."""

    metric_name: str
    score: Optional[float] = None
    available: bool = False
    note: str = ""


class PipelineBenchmark(BaseModel):
    """Measured benchmark output for one RAG pipeline configuration."""

    pipeline_name: str
    samples_count: int
    avg_latency_sec: float
    metrics: List[EvalMetricResult] = Field(default_factory=list)
    per_sample: List[Dict[str, Any]] = Field(default_factory=list)
