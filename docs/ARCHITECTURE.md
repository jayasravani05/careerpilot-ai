# System Architecture

CareerPilot AI separates presentation, agent orchestration, retrieval, domain scoring, persistence, and evaluation into decoupled Python modules.

## High-Level Architecture

```mermaid
flowchart TD
    UI["Streamlit 7-Page UI\n(app.py, src/ui/)"] --> Files["Validated File Parser\n(src/file_utils.py)"]
    UI --> DB["SQLite Persistence\n(src/persistence.py)"]
    UI --> Vec["Isolated ChromaDB Collections\n(src/rag_engine.py)"]
    UI --> Graph["LangGraph 7-Node StateGraph\n(src/agents/workflow.py)"]
    UI --> Eval["RAGAS Benchmark Engine\n(src/evaluation.py)"]

    Graph --> Tools["LangChain @tool Registry\n(src/tools.py)"]
    Tools --> Skill["Evidence & Scoring Engine\n(src/skill_engine.py)"]
    Tools --> Road["JD-Linked Roadmap Engine\n(src/roadmap_engine.py)"]
    Tools --> Int["Adaptive Interview Engine\n(src/interview_engine.py)"]

    Skill --> LLM["Groq LLM + JSON Fallback\n(src/llm_utils.py)"]
    Road --> LLM
    Int --> LLM
    Eval --> Vec
    Eval --> LLM
```

## LangGraph Multi-Agent Orchestration

Defined in `src/agents/state.py`, `src/agents/nodes.py`, and `src/agents/workflow.py`:

```mermaid
flowchart LR
    S((START)) --> R{"route_entry(task)"}
    R -->|full_analysis| N1["1. Resume Analyzer"]
    N1 --> N2["2. JD Analyzer"]
    N2 --> N3["3. Skill Evidence Matcher"]
    N3 --> N4["4. Career Gap Analyzer"]
    N4 -->|include_roadmap=True| N5["5. Learning Roadmap"]
    N4 -->|include_roadmap=False & include_interview=True| N6["6. Interview Prep"]
    N4 -->|otherwise| E((END))
    N5 -->|include_interview=True| N6
    N5 -->|otherwise| E

    R -->|roadmap_refresh| N5
    R -->|interview_question| N6
    R -->|interview_evaluate| N7["7. Performance Evaluator"]
    N7 -->|continue_interview=True| N6
    N7 -->|otherwise| E
    N6 --> E
```

### Node Responsibilities

| Node | Input | Responsibility | Output in `CareerPilotState` |
| --- | --- | --- | --- |
| `resume_analyzer` | `resume_text` | Parses headings, projects, experience, and separates `listed_skills` vs `demonstrated_skills` | `resume_profile`, `extraction_mode` |
| `jd_analyzer` | `jd_text` | Extracts role title, seniority, responsibilities, and `Required`/`Preferred` requirements (structured or prose JDs) | `jd_profile` |
| `skill_evidence_matcher` | `resume_profile`, `jd_profile` | Dispatches `verify_skill_evidence_tool` and `compute_explainable_score_tool` | `skill_matches`, `score_breakdown`, `tool_trace` |
| `career_gap_analyzer` | `skill_matches`, `score_breakdown` | Synthesizes readiness tier, verified strengths, partial-skill risks, and critical gaps | `gap_report` |
| `learning_roadmap_agent` | `skill_matches`, `jd_profile`, `resume_profile` | Calls `generate_learning_roadmap_tool` and merges with persisted SQLite progress | `roadmap_items` |
| `interview_prep_agent` | `interview_mode`, `current_difficulty`, `interview_history` | Calls `generate_interview_question_tool` avoiding repeated topics | `active_question` |
| `performance_evaluator` | `active_question`, `user_answer` | Calls `evaluate_interview_answer_tool` across 4 dimensions and adapts next difficulty | `last_evaluation`, `current_difficulty`, `interview_history` |

## Evidence-Based Scoring Formula

Computed deterministically in `src/skill_engine.py`:

- **Weights:** `Required = 1.0`, `Preferred = 0.5`
- **Status Multipliers:** `Verified = 1.0` (proven in `Projects`, `Experience`, or action-backed `Summary`), `Partial = 0.5` (listed in `Skills` only or adjacent/foundational), `Missing = 0.0`
- **Composite Score:**
  $$\text{Overall Match Score} = 0.65 \times \text{Skill Coverage} + 0.20 \times \text{Evidence Depth} + 0.15 \times \text{Role Alignment}$$
  where `Role Alignment` is TF-IDF cosine similarity (1–2 n-grams) between the resume and JD text.

## Dual RAG Pipelines & Multi-User Isolation

- **Traditional RAG Baseline (`src/rag_engine.py`):** Whole-document `Document` creation → `RecursiveCharacterTextSplitter` → ChromaDB similarity search (`k=6`) → single prompt generation (`run_career_coach`).
- **Upgraded Section-Aware RAG (`src/rag_engine.py`):** Section-tagged documents (`[Resume | Projects]`, `[Job Description | Required Skills]`, etc.) → balanced per-`doc_type` MMR retrieval (`retrieve_upgraded_context`) with `user_id` metadata filters → citation-enforced prompt (`run_upgraded_rag`).
- **Storage Isolation:** Each `user_id` is sanitized (`sanitize_user_id`) and mapped to `storage/chroma/<user_id>/` and workspace-scoped SQLite keys `(user_id, workspace_hash)`.
