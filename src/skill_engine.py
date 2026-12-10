from __future__ import annotations

import re
from typing import Dict, List, Optional, Tuple

from pydantic import BaseModel, Field
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src.config import get_safe_logger
from src.llm_utils import get_groq_llm, invoke_structured_json
from src.models import (
    JDProfile,
    JobRequirement,
    ResumeProfile,
    ScoreBreakdown,
    SkillMatchResult,
    SkillPriority,
    SkillStatus,
)
from src.rag_engine import parse_jd_sections, parse_resume_sections

logger = get_safe_logger(__name__)

# Practical action verbs indicating hands-on implementation rather than passive keyword listing
PRACTICAL_ACTION_VERBS = (
    "built",
    "developed",
    "implemented",
    "designed",
    "created",
    "deployed",
    "engineered",
    "trained",
    "analyzed",
    "automated",
    "architected",
    "worked on",
    "integrated",
    "evaluated",
    "fine-tuned",
    "orchestrated",
    "using",
    "with",
)

# Canonical skill ontology mapping JD concepts to exact aliases and adjacent/foundational clues
SKILL_ONTOLOGY: Dict[str, Dict[str, object]] = {
    "python": {
        "canonical": "Python",
        "category": "Programming",
        "exact_aliases": ["python", "python programming", "python3"],
        "adjacent_aliases": [],
    },
    "generative ai & llm fundamentals": {
        "canonical": "Generative AI & LLM Fundamentals",
        "category": "AI / LLM",
        "exact_aliases": [
            "generative ai",
            "genai",
            "llm",
            "llms",
            "large language model",
            "large language models",
            "openai",
            "groq",
            "gpt",
            "llama",
            "hugging face",
            "huggingface",
        ],
        "adjacent_aliases": ["nlp", "natural language processing", "machine learning", "sentiment analysis"],
    },
    "langchain": {
        "canonical": "LangChain",
        "category": "Agentic & LLM Frameworks",
        "exact_aliases": ["langchain", "lcel", "langchain-core", "langchain-groq"],
        "adjacent_aliases": [],
    },
    "rag, embeddings, vector databases": {
        "canonical": "RAG, Embeddings & Vector Databases",
        "category": "Retrieval & Vector Search",
        "exact_aliases": [
            "rag",
            "retrieval-augmented generation",
            "retrieval augmented generation",
            "vector database",
            "vector databases",
            "chromadb",
            "chroma",
            "faiss",
            "pinecone",
            "qdrant",
            "weaviate",
            "sentence-transformers",
            "text embeddings",
        ],
        "adjacent_aliases": ["chatbot", "rule-based python logic", "semantic search", "embeddings"],
    },
    "prompt engineering": {
        "canonical": "Prompt Engineering",
        "category": "AI / LLM",
        "exact_aliases": ["prompt engineering", "prompting", "few-shot", "chain-of-thought", "system prompt"],
        "adjacent_aliases": [],
    },
    "api development": {
        "canonical": "API Development",
        "category": "Backend & Engineering",
        "exact_aliases": ["api development", "fastapi", "flask", "rest api", "restful api", "graphql", "backend api"],
        "adjacent_aliases": ["streamlit"],
    },
    "git and deployment basics": {
        "canonical": "Git & Deployment Basics",
        "category": "DevOps & Tooling",
        "exact_aliases": ["git", "github", "gitlab", "ci/cd", "cloud deployment", "deployment"],
        "adjacent_aliases": ["streamlit"],
    },
    "langgraph": {
        "canonical": "LangGraph",
        "category": "Agentic & LLM Frameworks",
        "exact_aliases": ["langgraph", "lang graph", "stategraph"],
        "adjacent_aliases": ["ai agents", "agentic"],
    },
    "aws bedrock or azure openai": {
        "canonical": "AWS Bedrock / Azure OpenAI",
        "category": "Cloud AI",
        "exact_aliases": ["aws bedrock", "azure openai", "bedrock", "aws", "azure"],
        "adjacent_aliases": [],
    },
    "docker": {
        "canonical": "Docker",
        "category": "DevOps & Tooling",
        "exact_aliases": ["docker", "dockerfile", "containerization", "containers"],
        "adjacent_aliases": [],
    },
    "sql": {
        "canonical": "SQL",
        "category": "Data & Databases",
        "exact_aliases": ["sql", "postgresql", "mysql", "sqlite", "tsql"],
        "adjacent_aliases": ["pandas"],
    },
    "statistics": {
        "canonical": "Statistics & Data Analysis",
        "category": "Data Science",
        "exact_aliases": ["statistics", "statistical analysis", "probability", "hypothesis testing", "eda"],
        "adjacent_aliases": ["data cleaning", "pandas", "numpy"],
    },
    "machine learning": {
        "canonical": "Machine Learning",
        "category": "AI / ML",
        "exact_aliases": ["machine learning", "ml", "scikit-learn", "sklearn", "predictive modeling", "data models"],
        "adjacent_aliases": ["data science", "pandas"],
    },
    "power bi": {
        "canonical": "Power BI & Dashboards",
        "category": "BI & Visualization",
        "exact_aliases": ["power bi", "powerbi", "tableau", "dashboards", "data visualization"],
        "adjacent_aliases": ["streamlit", "visualization"],
    },
    "mongodb": {
        "canonical": "MongoDB",
        "category": "Data & Databases",
        "exact_aliases": ["mongodb", "nosql", "aggregation pipelines"],
        "adjacent_aliases": ["sql"],
    },
    "fastapi": {
        "canonical": "FastAPI",
        "category": "Backend & Engineering",
        "exact_aliases": ["fastapi", "rest apis", "rest api"],
        "adjacent_aliases": ["api"],
    },
    "ai agents & tool calling": {
        "canonical": "AI Agents & Tool Calling",
        "category": "Agentic & LLM Frameworks",
        "exact_aliases": ["ai agents", "tool calling", "function calling", "agentic", "react agent"],
        "adjacent_aliases": ["chatbot"],
    },
    "llm evaluation": {
        "canonical": "LLM & RAG Evaluation",
        "category": "Evaluation & Quality",
        "exact_aliases": ["ragas", "evaluate llm", "llm evaluation", "retrieval quality", "benchmarking"],
        "adjacent_aliases": ["scikit-learn", "evaluation"],
    },
}


class _ExtractedJDWrapper(BaseModel):
    role_title: str = "Target Role"
    seniority: str = "Mid / Entry"
    responsibilities: List[str] = Field(default_factory=list)
    requirements: List[JobRequirement] = Field(default_factory=list)


class _ExtractedResumeWrapper(BaseModel):
    candidate_level: str = "Entry-Level"
    summary: str = ""
    listed_skills: List[str] = Field(default_factory=list)
    demonstrated_skills: List[str] = Field(default_factory=list)
    projects: List[str] = Field(default_factory=list)
    experience_highlights: List[str] = Field(default_factory=list)


def _contains_term(text: str, term: str) -> bool:
    """Case-insensitive whole-word/phrase check safe for short terms like C, R, AI, SQL."""
    t = term.strip().lower()
    if not t:
        return False
    pattern = r"(?<![a-z0-9])" + re.escape(t) + r"(?![a-z0-9])"
    return re.search(pattern, text.lower()) is not None


def _lookup_ontology(skill_text: str) -> Tuple[str, str, List[str], List[str]]:
    lowered = skill_text.strip().lower()
    if lowered in SKILL_ONTOLOGY:
        entry = SKILL_ONTOLOGY[lowered]
        return (
            str(entry["canonical"]),
            str(entry["category"]),
            list(entry["exact_aliases"]),  # type: ignore[arg-type]
            list(entry["adjacent_aliases"]),  # type: ignore[arg-type]
        )

    # Pass 1: Exact match against canonical name or any exact alias
    for key, entry in SKILL_ONTOLOGY.items():
        canonical_lower = str(entry["canonical"]).lower()
        exact_list = [a.lower() for a in entry["exact_aliases"]]  # type: ignore[attr-defined]
        if lowered == canonical_lower or lowered in exact_list:
            return (
                str(entry["canonical"]),
                str(entry["category"]),
                list(entry["exact_aliases"]),  # type: ignore[arg-type]
                list(entry["adjacent_aliases"]),  # type: ignore[arg-type]
            )

    # Pass 2: Longest-alias substring match for free-form JD phrases
    best_match: Optional[Tuple[int, Dict[str, object]]] = None
    for key, entry in SKILL_ONTOLOGY.items():
        aliases = [key, str(entry["canonical"]).lower()] + list(entry["exact_aliases"])  # type: ignore[arg-type]
        for alias in aliases:
            if _contains_term(lowered, alias):
                score = len(alias)
                if best_match is None or score > best_match[0]:
                    best_match = (score, entry)
    if best_match is not None:
        entry = best_match[1]
        return (
            str(entry["canonical"]),
            str(entry["category"]),
            list(entry["exact_aliases"]),  # type: ignore[arg-type]
            list(entry["adjacent_aliases"]),  # type: ignore[arg-type]
        )

    # Fallback for any custom/unseen JD skill
    parts = [p.strip().lower() for p in re.split(r"[,/]| and | or ", lowered) if len(p.strip()) >= 2]
    exact = list(dict.fromkeys([lowered] + parts))
    return skill_text.strip(), "Domain / Technical", exact, []


def _split_bullet_items(section_text: str) -> List[str]:
    items: List[str] = []
    for line in (section_text or "").splitlines():
        cleaned = re.sub(r"^[\-\*\u2022\d\.\)\s]+", "", line).strip()
        if cleaned:
            items.append(cleaned)
    return items


def extract_resume_profile_deterministic(resume_text: str) -> ResumeProfile:
    """Deterministically parse resume sections, projects, experience, and listed skills."""
    sections = parse_resume_sections(resume_text)
    summary = sections.get("Summary", "")
    skills_raw = sections.get("Skills", "")
    listed_skills = [
        s.strip()
        for s in re.split(r"[,;\n\|]+", skills_raw)
        if s.strip() and len(s.strip()) <= 50
    ]
    projects = _split_bullet_items(sections.get("Projects", ""))
    experience = _split_bullet_items(sections.get("Experience", ""))

    practical_blob = "\n".join(projects + experience + ([summary] if any(v in summary.lower() for v in ("built", "developed", "experience")) else []))
    demonstrated: List[str] = []
    for skill in listed_skills:
        if _contains_term(practical_blob, skill):
            demonstrated.append(skill)

    lowered = resume_text.lower()
    if "senior" in lowered or "lead" in lowered:
        level = "Senior"
    elif "intern" in lowered or "student" in lowered or "fresher" in lowered:
        level = "Entry-Level / Intern"
    else:
        level = "Early-to-Mid Career"

    return ResumeProfile(
        candidate_level=level,
        summary=summary,
        sections=sections,
        listed_skills=listed_skills,
        demonstrated_skills=demonstrated,
        projects=projects,
        experience_highlights=experience,
    )


def extract_jd_profile_deterministic(jd_text: str) -> JDProfile:
    """Deterministically parse role title, responsibilities, and prioritized JD requirements."""
    sections = parse_jd_sections(jd_text)
    role_title = sections.get("Role", "").splitlines()[0].strip() if sections.get("Role") else "Target Role"
    responsibilities = _split_bullet_items(sections.get("Responsibilities", ""))

    requirements: List[JobRequirement] = []
    seen_canonicals: set[str] = set()

    def _add_req(raw_skill: str, priority: SkillPriority, context: str) -> None:
        canonical, category, exact_aliases, _ = _lookup_ontology(raw_skill)
        key = canonical.lower()
        if key in seen_canonicals:
            return
        seen_canonicals.add(key)
        requirements.append(
            JobRequirement(
                skill=canonical,
                priority=priority,
                category=category,
                expected_context=context,
                aliases=exact_aliases,
            )
        )

    for line in _split_bullet_items(sections.get("Required Skills", "")):
        _add_req(line, "Required", f"Listed under Required Skills: {line}")

    for line in _split_bullet_items(sections.get("Preferred Skills", "")):
        _add_req(line, "Preferred", f"Listed under Preferred Skills: {line}")

    # Also capture explicit responsibilities not already covered (e.g., AI Agents / LLM Eval)
    resp_text = "\n".join(responsibilities)
    for key, entry in SKILL_ONTOLOGY.items():
        if key in ("ai agents & tool calling", "llm evaluation"):
            if any(_contains_term(resp_text, alias) for alias in entry["exact_aliases"]):  # type: ignore[arg-type]
                _add_req(str(entry["canonical"]), "Required", "Mentioned in Role Responsibilities")

    # If JD lacked explicit Required/Preferred headings (e.g., paragraph-style JD), scan ontology across sentences
    if not requirements:
        for sentence in re.split(r"(?<=[.!?])\s+|\n+", jd_text):
            s_clean = sentence.strip()
            if not s_clean:
                continue
            is_pref = any(
                marker in s_clean.lower()
                for marker in ("plus", "preferred", "nice to have", "bonus", "optional")
            )
            prio: SkillPriority = "Preferred" if is_pref else "Required"
            for entry in SKILL_ONTOLOGY.values():
                aliases = list(entry["exact_aliases"])  # type: ignore[arg-type]
                if any(_contains_term(s_clean, a) for a in aliases):
                    _add_req(str(entry["canonical"]), prio, f"Extracted from JD: {s_clean[:110]}")

    if not requirements:
        for line in _split_bullet_items(jd_text):
            if len(line) <= 60:
                _add_req(line, "Required", line)

    lowered = jd_text.lower()
    seniority = "Senior" if "senior" in lowered else ("Entry / Junior" if "junior" in lowered or "intern" in lowered else "Mid / General")

    return JDProfile(
        role_title=role_title,
        seniority=seniority,
        responsibilities=responsibilities,
        requirements=requirements,
    )


def extract_profiles(
    resume_text: str,
    jd_text: str,
    use_llm: bool = True,
    model: Optional[str] = None,
    api_key: Optional[str] = None,
) -> Tuple[ResumeProfile, JDProfile, str]:
    """Extract ResumeProfile and JDProfile using LLM + deterministic guardrails, or deterministic fallback."""
    det_resume = extract_resume_profile_deterministic(resume_text)
    det_jd = extract_jd_profile_deterministic(jd_text)

    if not use_llm:
        return det_resume, det_jd, "deterministic"

    try:
        llm = get_groq_llm(model=model, temperature=0.1, api_key=api_key)
        llm_resume = invoke_structured_json(
            llm,
            system_prompt=(
                "You are a precise Resume Parser. Extract ONLY facts explicitly present in the resume. "
                "Distinguish listed_skills (merely written in a skills list) from demonstrated_skills "
                "(proven inside projects or work experience). Never invent experience."
            ),
            user_prompt=f"RESUME TEXT:\n{resume_text}",
            schema_cls=_ExtractedResumeWrapper,
        )
        merged_resume = ResumeProfile(
            candidate_level=llm_resume.candidate_level or det_resume.candidate_level,
            summary=llm_resume.summary or det_resume.summary,
            sections=det_resume.sections,
            listed_skills=llm_resume.listed_skills or det_resume.listed_skills,
            demonstrated_skills=llm_resume.demonstrated_skills or det_resume.demonstrated_skills,
            projects=llm_resume.projects or det_resume.projects,
            experience_highlights=llm_resume.experience_highlights or det_resume.experience_highlights,
        )

        llm_jd = invoke_structured_json(
            llm,
            system_prompt=(
                "You are a Job Description Analyzer. Extract the role title, responsibilities, "
                "and technical/domain skill requirements labeled accurately as Required or Preferred."
            ),
            user_prompt=f"JOB DESCRIPTION TEXT:\n{jd_text}",
            schema_cls=_ExtractedJDWrapper,
        )
        # Merge deterministic + LLM requirements without losing structured sections
        reqs = det_jd.requirements if det_jd.requirements else llm_jd.requirements
        merged_jd = JDProfile(
            role_title=llm_jd.role_title or det_jd.role_title,
            seniority=llm_jd.seniority or det_jd.seniority,
            responsibilities=llm_jd.responsibilities or det_jd.responsibilities,
            requirements=reqs,
        )
        return merged_resume, merged_jd, "llm+deterministic"
    except Exception as exc:
        logger.info("Using deterministic profile extraction (%s)", type(exc).__name__)
        return det_resume, det_jd, "deterministic"


def _find_evidence_lines(
    sections: Dict[str, str], aliases: List[str]
) -> List[Tuple[str, str]]:
    """Return list of (section_name, matching_line) across resume sections."""
    hits: List[Tuple[str, str]] = []
    for section_name, section_body in sections.items():
        for raw_line in section_body.splitlines():
            line = raw_line.strip()
            if not line:
                continue
            if any(_contains_term(line, alias) for alias in aliases):
                hits.append((section_name, line))
    return hits


def _has_practical_context(section_name: str, line: str) -> bool:
    if section_name in ("Projects", "Experience"):
        return True
    if section_name == "Summary":
        lowered = line.lower()
        return any(verb in lowered for verb in PRACTICAL_ACTION_VERBS)
    return False


def _recommendation_for_skill(skill: str, status: SkillStatus, priority: SkillPriority) -> str:
    if status == "Verified":
        return f"Quantify impact and architecture details for {skill} in your resume bullets."
    if status == "Partial":
        return (
            f"Move {skill} from passive mention/basic usage to a documented end-to-end project "
            f"with measurable outcomes ({priority} requirement)."
        )
    return (
        f"Build and document a hands-on mini-project demonstrating {skill} and add clear "
        f"implementation bullets to Projects ({priority} requirement)."
    )


def match_skills_with_evidence(
    resume_profile: ResumeProfile,
    jd_profile: JDProfile,
) -> List[SkillMatchResult]:
    """Evaluate every JD requirement against parsed resume sections with strict evidence rules.

    Rule: Listing a skill only in a Skills section NEVER qualifies as Verified; it is
    classified as Partial until backed by Projects or Experience evidence.
    """
    sections = resume_profile.sections or {"Resume": resume_profile.summary}
    results: List[SkillMatchResult] = []

    for req in jd_profile.requirements:
        canonical, _, exact_aliases, adjacent_aliases = _lookup_ontology(req.skill)
        all_exact = list(dict.fromkeys(exact_aliases + [a.lower() for a in req.aliases]))
        weight = 1.0 if req.priority == "Required" else 0.5

        exact_hits = _find_evidence_lines(sections, all_exact)
        practical_hits = [
            (sec, line) for sec, line in exact_hits if _has_practical_context(sec, line)
        ]
        listed_only_hits = [
            (sec, line) for sec, line in exact_hits if not _has_practical_context(sec, line)
        ]
        adjacent_hits = _find_evidence_lines(sections, adjacent_aliases) if adjacent_aliases else []

        if practical_hits:
            sec, line = practical_hits[0]
            # Multiple practical hits increase confidence
            conf = min(0.96, 0.85 + 0.04 * (len(practical_hits) - 1))
            status: SkillStatus = "Verified"
            in_resume = True
            evidence = line
            evidence_section = sec
            conf_label = "High"
            contribution = weight * 1.0
        elif listed_only_hits:
            sec, line = listed_only_hits[0]
            status = "Partial"
            in_resume = True
            evidence = (
                f"Mentioned in {sec} ('{line[:120]}'), but no project or work experience "
                "evidence proves practical implementation."
            )
            evidence_section = sec
            conf = 0.72
            conf_label = "Medium"
            contribution = weight * 0.5
        elif adjacent_hits:
            sec, line = adjacent_hits[0]
            status = "Partial"
            in_resume = True
            evidence = (
                f"Found adjacent/foundational evidence in {sec} ('{line[:120]}'), "
                f"but no direct production/project demonstration of {canonical}."
            )
            evidence_section = sec
            conf = 0.62
            conf_label = "Medium"
            contribution = weight * 0.5
        else:
            status = "Missing"
            in_resume = False
            evidence = "No supporting evidence found."
            evidence_section = "None"
            conf = 0.90
            conf_label = "High"
            contribution = 0.0

        results.append(
            SkillMatchResult(
                skill=canonical,
                priority=req.priority,
                in_resume=in_resume,
                status=status,
                evidence=evidence,
                evidence_section=evidence_section,
                confidence=round(conf, 2),
                confidence_label=conf_label,
                recommended_improvement=_recommendation_for_skill(
                    canonical, status, req.priority
                ),
                weight=weight,
                score_contribution=round(contribution, 2),
            )
        )

    return results


def _compute_role_alignment(resume_text: str, jd_text: str) -> float:
    """Compute bounded TF-IDF cosine similarity (0-100) between resume and JD."""
    if not resume_text.strip() or not jd_text.strip():
        return 0.0
    try:
        vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
        matrix = vectorizer.fit_transform([resume_text, jd_text])
        sim = float(cosine_similarity(matrix[0:1], matrix[1:2])[0][0])
        return round(max(0.0, min(100.0, sim * 100.0)), 1)
    except Exception:
        return 0.0


def compute_explainable_score(
    skill_matches: List[SkillMatchResult],
    resume_text: str,
    jd_text: str,
) -> ScoreBreakdown:
    """Compute a deterministic, explainable match score from verified evidence.

    Never generated or altered by an LLM, and explicitly not an official ATS score.
    """
    if not skill_matches:
        return ScoreBreakdown(
            overall_score=0.0,
            skill_coverage_score=0.0,
            evidence_depth_score=0.0,
            role_alignment_score=_compute_role_alignment(resume_text, jd_text),
        )

    total_weight = sum(m.weight for m in skill_matches)
    earned_weight = sum(m.score_contribution for m in skill_matches)
    skill_coverage = (earned_weight / total_weight * 100.0) if total_weight > 0 else 0.0

    matched_items = [m for m in skill_matches if m.status in ("Verified", "Partial")]
    verified_items = [m for m in skill_matches if m.status == "Verified"]
    evidence_depth = (
        (len(verified_items) / len(matched_items) * 100.0) if matched_items else 0.0
    )

    role_alignment = _compute_role_alignment(resume_text, jd_text)

    overall = (
        0.65 * skill_coverage
        + 0.20 * evidence_depth
        + 0.15 * role_alignment
    )

    req_items = [m for m in skill_matches if m.priority == "Required"]
    pref_items = [m for m in skill_matches if m.priority == "Preferred"]

    return ScoreBreakdown(
        overall_score=round(overall, 1),
        skill_coverage_score=round(skill_coverage, 1),
        evidence_depth_score=round(evidence_depth, 1),
        role_alignment_score=round(role_alignment, 1),
        required_verified=sum(1 for m in req_items if m.status == "Verified"),
        required_partial=sum(1 for m in req_items if m.status == "Partial"),
        required_missing=sum(1 for m in req_items if m.status == "Missing"),
        preferred_verified=sum(1 for m in pref_items if m.status == "Verified"),
        preferred_partial=sum(1 for m in pref_items if m.status == "Partial"),
        preferred_missing=sum(1 for m in pref_items if m.status == "Missing"),
        total_weight=round(total_weight, 2),
        earned_weight=round(earned_weight, 2),
    )
