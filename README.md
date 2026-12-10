# CareerPilot AI — Agentic Career Intelligence Platform

**An agentic AI career intelligence platform powered by RAG and LangGraph, featuring evidence-based skill matching, personalized learning roadmaps, adaptive mock interviews, and RAGAS evaluation.**

![Python](https://img.shields.io/badge/Python-3.10%E2%80%933.13-3776AB?logo=python&logoColor=white)
![LangGraph](https://img.shields.io/badge/LangGraph-1.3-6366F1)
![LangChain](https://img.shields.io/badge/LangChain-1.5-1C3C3C)
![Streamlit](https://img.shields.io/badge/Streamlit-1.68-FF4B4B?logo=streamlit&logoColor=white)
![ChromaDB](https://img.shields.io/badge/ChromaDB-1.5-F59E0B)
![RAGAS](https://img.shields.io/badge/Evaluation-RAGAS-10B981)

---

## Table of Contents

1. [Overview](#overview)
2. [Problem Statement](#problem-statement)
3. [Why CareerPilot AI?](#why-careerpilot-ai)
4. [Key Features](#key-features)
5. [System Architecture](#system-architecture)
6. [Agentic AI Workflow](#agentic-ai-workflow)
7. [RAG Pipeline](#rag-pipeline)
8. [Technology Stack](#technology-stack)
9. [Project Directory Structure](#project-directory-structure)
10. [Installation Instructions](#installation-instructions)
11. [Environment Configuration](#environment-configuration)
12. [How to Run Locally](#how-to-run-locally)
13. [Application Screenshots](#application-screenshots)
14. [Example Workflows](#example-workflows)
15. [Evaluation Methodology and Benchmark Results](#evaluation-methodology-and-benchmark-results)
16. [Security and Privacy Considerations](#security-and-privacy-considerations)
17. [Current Limitations](#current-limitations)
18. [Future Enhancements](#future-enhancements)
19. [Author](#author)
20. [License and Attribution](#license-and-attribution)

---

## Overview

**CareerPilot AI** transforms a traditional single-chain Retrieval-Augmented Generation (RAG) career coach into a modular, multi-agent career intelligence system. Given a candidate's resume and a target job description (`.txt`, `.pdf`, or `.docx`), the platform audits skill requirements against concrete resume sections, computes a deterministic explainable match score, generates a persistent job-aligned learning roadmap, runs adaptive mock interviews, and benchmarks retrieval quality with RAGAS.

> **Scoring Disclaimer:** CareerPilot AI computes an explainable match score strictly from extracted job requirements and verified resume evidence. It is **not** an official Applicant Tracking System (ATS) score.

---

## Problem Statement

Conventional LLM resume analyzers and naive RAG career assistants suffer from four common failure modes:

1. **Keyword Illusion:** Listing a skill in a `Skills` bullet is treated as equivalent to proving hands-on experience in `Projects` or `Work Experience`.
2. **Opaque Scores:** Asking an LLM to output an arbitrary "ATS score" produces inconsistent, unexplainable numbers with no deterministic audit trail.
3. **Unbalanced Retrieval:** Mixing resume and job description chunks in a flat vector index allows one document to crowd out the other during top-$k$ similarity retrieval.
4. **Static Guidance:** Generic advice does not persist progress across sessions, adapt interview difficulty to candidate performance, or measure retrieval faithfulness.

---

## Why CareerPilot AI?

- **Evidence over Claims:** Enforces a strict rule that skills appearing only in a passive `Skills` list or adjacent coursework cannot be classified as `Verified` — they are flagged as `Partial` until backed by project or work-experience evidence.
- **Deterministic Explainable Math:** Match scores are calculated in Python (`src/skill_engine.py`) with full component transparency rather than invented by an LLM.
- **Stateful Multi-Agent Orchestration:** A 7-node LangGraph `StateGraph` separates parsing, matching, gap synthesis, roadmap planning, question generation, and answer evaluation with conditional routing and tool calling.
- **Baseline Preservation & Benchmarking:** Preserves the original 6-stage Traditional RAG pipeline (`src/rag_engine.py`) alongside the upgraded section-aware MMR pipeline so retrieval improvements can be measured directly via RAGAS.

---

## Key Features

- **Evidence-Based Skill Intelligence (`src/skill_engine.py`):** Classifies every extracted `Required` and `Preferred` requirement as `Verified`, `Partial`, or `Missing`, citing the exact resume section, evidence snippet, confidence level, and targeted improvement.
- **7-Node LangGraph Career Copilot (`src/agents/`):** Orchestrates specialized agents with LangChain `@tool` calling (`src/tools.py`) and execution/tool traces visible in the UI.
- **Personalized Career Roadmap (`src/roadmap_engine.py`):** Produces milestones tied directly to the target JD's responsibilities, including learning objectives, practical assignments, mini-projects, completion criteria, hour estimates, and Kanban/Timeline tracking (`Not Started`, `In Progress`, `Completed`) persisted in SQLite.
- **Adaptive AI Mock Interview (`src/interview_engine.py`):** Supports `Technical`, `HR`, and `Project-Based` modes; grades responses across Correctness, Technical Depth, Clarity, and Relevance; adapts difficulty (`easy` / `medium` / `hard`); and compiles a Final Performance Report.
- **RAGAS Benchmarking (`src/evaluation.py`):** Evaluates `Faithfulness`, `Answer Relevancy`, `Context Precision`, `Context Recall`, `Cross-Doc Source Coverage`, and latency across curated queries (`data/eval_dataset.json`), reporting unavailable metrics as `Unavailable` rather than `0.0`.
- **Multi-User Isolation (`src/persistence.py`, `src/rag_engine.py`):** Scopes SQLite records by `(user_id, workspace_hash)` and stores ChromaDB collections per sanitized `user_id` without destructive global rebuilds.

---

## System Architecture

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

For full module contracts and database schema details, see [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

---

## Agentic AI Workflow

The LangGraph `StateGraph` (`src/agents/workflow.py`) routes requests conditionally via `route_entry(task)` (`full_analysis`, `roadmap_refresh`, `interview_question`, `interview_evaluate`) across 7 specialized nodes:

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

1. **Resume Analyzer Agent:** Extracts sections, candidate level, projects, and separates `listed_skills` from `demonstrated_skills`.
2. **JD Analyzer Agent:** Extracts target role, seniority, responsibilities, and `Required` / `Preferred` skills across both structured and prose job descriptions.
3. **Skill Evidence Matching Agent:** Dispatches `verify_skill_evidence_tool` and `compute_explainable_score_tool` (demonstrating `llm.bind_tools` + deterministic verification).
4. **Career Gap Analysis Agent:** Synthesizes readiness tier, verified strengths, partial-skill risks, and critical gaps.
5. **Learning Roadmap Agent:** Calls `generate_learning_roadmap_tool` and merges with persisted SQLite progress.
6. **Interview Preparation Agent:** Calls `generate_interview_question_tool` grounded in JD gaps and resume projects without repeating topics.
7. **Performance Evaluation Agent:** Calls `evaluate_interview_answer_tool` across 4 rubric dimensions and adapts next-turn difficulty.

---

## RAG Pipeline

CareerPilot AI maintains both pipelines in `src/rag_engine.py`:

| Stage | Traditional RAG (Baseline) | Upgraded Section-Aware RAG |
| --- | --- | --- |
| Document Loading | Whole Resume & JD `Document` objects (`create_documents`) | Section-tagged `Document` objects (`[Resume \| Projects]`, `[Job Description \| Required Skills]`, etc.) |
| Splitting | `RecursiveCharacterTextSplitter` | `RecursiveCharacterTextSplitter` preserving section & `user_id` metadata |
| Embeddings | `sentence-transformers/all-MiniLM-L6-v2` | Cached `all-MiniLM-L6-v2` (`HF_HUB_DISABLE_XET=1`, local-cache priority) |
| Vector Storage | User-isolated ChromaDB collection | User-isolated ChromaDB collection (`cp_upgraded_<user>_<hash>`) |
| Retrieval | Top-$k$ similarity search (`retrieve_context`) | Cross-document MMR search balanced across `resume` and `job_description` (`retrieve_upgraded_context`) |
| Generation | General coaching prompt (`run_career_coach`) | Section-citing grounded prompt (`run_upgraded_rag`) |

---

## Technology Stack

- **Language & Runtime:** Python 3.10–3.13 (tested on 3.13.2)
- **Orchestration & LLM:** LangGraph, LangChain, Groq (`openai/gpt-oss-20b` default, `qwen/qwen3.8-27b`, `openai/gpt-oss-120b`)
- **Embeddings & Vector Store:** HuggingFace `sentence-transformers/all-MiniLM-L6-v2`, ChromaDB
- **Evaluation & Analytics:** RAGAS, scikit-learn (TF-IDF cosine similarity), Pandas, Plotly
- **Document Parsing:** `pypdf`, `docx2txt`, `python-docx`
- **Persistence & UI:** SQLite3, Streamlit, Pydantic v2, `pytest`

---

## Project Directory Structure

```text
careerpilot-ai/
├── app.py                          # Streamlit 7-page application entry point
├── requirements.txt                # Python dependencies
├── .env.example                    # Environment variable template (no real secrets)
├── .gitignore                      # Excludes .env, .venv, DBs, caches, temp files
├── CHANGELOG.md                    # Upgrade and release history
├── CONTRIBUTING.md                 # Developer guidelines
├── README.md                       # Project documentation
├── .streamlit/
│   └── config.toml                 # Dark theme configuration
├── data/
│   ├── eval_dataset.json           # Curated RAG evaluation benchmark dataset
│   ├── sample_job_description.txt  # Sanitized sample Generative AI Engineer JD
│   └── sample_resume.txt           # Sanitized sample candidate resume
├── docs/
│   ├── ARCHITECTURE.md             # Detailed architecture and data model reference
│   ├── SETUP.md                    # Environment and execution guide
│   └── images/                     # Application screenshots (sanitized sample data)
├── src/
│   ├── __init__.py
│   ├── config.py                   # Typed configuration & privacy-safe logger
│   ├── evaluation.py               # RAGAS & retrieval benchmarking engine
│   ├── file_utils.py               # Validated .txt/.pdf/.docx reader with temp cleanup
│   ├── interview_engine.py         # Adaptive mock interview & final report engine
│   ├── llm_utils.py                # Groq LLM factory & structured JSON fallback
│   ├── models.py                   # Pydantic v2 domain schemas
│   ├── persistence.py              # User-isolated SQLite persistence
│   ├── rag_engine.py               # Traditional baseline & upgraded section-aware RAG
│   ├── roadmap_engine.py           # JD-linked roadmap & progress recommendations
│   ├── skill_engine.py             # Evidence-based skill matching & scoring engine
│   ├── tools.py                    # LangChain @tool definitions
│   ├── agents/
│   │   ├── __init__.py
│   │   ├── nodes.py                # 7 specialized LangGraph agent nodes
│   │   ├── state.py                # LangGraph CareerPilotState TypedDict
│   │   └── workflow.py             # Compiled StateGraph with conditional routing
│   └── ui/
│       ├── __init__.py
│       ├── components.py           # Plotly charts & skill matrix rendering
│       ├── pages.py                # 7 Streamlit page renderers
│       └── styles.py               # Custom CSS, cards, badges & safe HTML helper
└── tests/                          # Unit & integration test suite (15 tests)
```

---

## Installation Instructions

1. Clone the repository:
   ```bash
   git clone https://github.com/jayasravani05/careerpilot-ai.git
   cd careerpilot-ai
   ```
2. Create and activate a virtual environment:
   ```powershell
   # Windows PowerShell
   py -3.13 -m venv .venv
   .\.venv\Scripts\activate
   ```
   ```bash
   # macOS / Linux
   python3 -m venv .venv
   source .venv/bin/activate
   ```
3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

See [docs/SETUP.md](docs/SETUP.md) for troubleshooting and embedding cache notes.

---

## Environment Configuration

Copy `.env.example` to `.env` and configure your credentials:

```env
GROQ_API_KEY=your_groq_api_key_here
CAREERPILOT_DEFAULT_MODEL=openai/gpt-oss-20b
CAREERPILOT_EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2
CAREERPILOT_STORAGE_DIR=storage
```

If `GROQ_API_KEY` is omitted, deterministic skill matching, roadmap generation, and heuristic interview fallback remain functional, while LLM-based RAG Q&A and RAGAS judge metrics report `Unavailable`. You may also supply a session-only key on the **Settings** page without writing it to disk.

---

## How to Run Locally

Start the Streamlit server:

```bash
streamlit run app.py
```

Open `http://localhost:8501` in your browser.

Run the test suite:

```bash
pytest -v
```

---

## Application Screenshots

All screenshots below were captured using the sanitized built-in sample dataset (`data/sample_resume.txt` and `data/sample_job_description.txt`).

| Dashboard | Skill Intelligence |
| :---: | :---: |
| ![Dashboard](docs/images/dashboard.png) | ![Skill Intelligence](docs/images/skill_intelligence.png) |
| *Executive overview with Explainable Match Score, Skill Summary, Career Readiness Progress, and Role vs. Candidate coverage.* | *Scoring breakdown, deterministic formula, Skill Radar comparison, and evidence-verified matrix rules.* |

| Career Roadmap | AI Mock Interview |
| :---: | :---: |
| ![Career Roadmap](docs/images/career_roadmap.png) | ![AI Mock Interview](docs/images/mock_interview.png) |
| *JD-linked learning milestones in Kanban view with AI Next Action recommendations and persistent status tracking.* | *Adaptive question flow, 4-dimension performance rings, difficulty adjustment, and LangGraph workflow trace.* |

---

## Example Workflows

1. **Evidence Audit & Score Breakdown:** Open **Dashboard** or **Resume Analysis**, click **Load Sample Resume & Run Agentic Analysis** (or upload your own `.txt`/`.pdf`/`.docx`), and inspect **Skill Intelligence** to see why `Python` is `Verified` (project proof), `RAG` and `SQL` are `Partial` (basic chatbot / skills-only mention), and `LangChain` is `Missing`.
2. **Progress-Aware Roadmap:** On **Career Roadmap**, move a milestone from `Not Started` to `In Progress` or `Completed`, add repository notes, and click **Refresh Roadmap from Incomplete Skills** to reprioritize remaining items without losing completed work.
3. **Adaptive Mock Interview:** On **AI Mock Interview**, choose `Technical`, `Project-Based`, or `HR`, submit answers, observe difficulty adaptation based on rubric scores, and generate a **Final Report**.
4. **RAG Comparison:** On **Resume Analysis**, ask the same question using both `Traditional RAG (Baseline)` and `Upgraded Section-Aware RAG` to inspect retrieved section chunks side by side.

---

## Evaluation Methodology and Benchmark Results

### Methodology

`src/evaluation.py` runs both pipelines on identical queries from `data/eval_dataset.json` (`n = 2` sample benchmark run below using `openai/gpt-oss-20b` and `all-MiniLM-L6-v2`):

- **RAGAS Metrics:** `Faithfulness`, `Answer Relevancy` (`strictness=1`), `Context Precision`, and `Context Recall`.
- **Deterministic Retrieval Metric:** `Cross-Doc Source Coverage` (fraction of expected document types — `resume` and `job_description` — present in retrieved chunks).
- **Honesty Guarantee:** Any metric that returns `NaN` or lacks an active LLM judge is recorded as `Unavailable` (`None`), never coerced to `0.0`.

### Measured Results (`n = 2` Sample Run, `openai/gpt-oss-20b`)

| Metric | Traditional RAG (Baseline) | Upgraded Section-Aware RAG | Notes |
| --- | --- | --- | --- |
| **Faithfulness** | Unavailable | `1.0000` | Baseline judge calls hit `LLMDidNotFinishException`; reported as `Unavailable` rather than `0.0` |
| **Answer Relevancy** | `0.5166` | `0.8036` | Measured with `AnswerRelevancy(strictness=1)` |
| **Context Precision** | `0.7500` | `0.7333` | Measured via RAGAS |
| **Context Recall** | `1.0000` | `0.5000` | Measured via RAGAS (`eval_01`, `eval_02`) |
| **Cross-Doc Source Coverage** | `1.0000` | `1.0000` | Both `resume` and `job_description` chunks retrieved |

Execute the full 6-question benchmark directly in the **RAG Evaluation** tab for your own active documents.

---

## Security and Privacy Considerations

- **Secret Management:** `.env` is excluded in `.gitignore`. API keys are read from environment variables or stored in memory (`st.session_state`) during a session without logging or persisting to SQLite.
- **No Document Content Logging:** `get_safe_logger` logs only character counts, hashes, timings, and status events — never raw resume or job description text.
- **Upload Validation & Cleanup:** `src/file_utils.py` enforces allowed extensions (`.txt`, `.pdf`, `.docx`), a 10 MB size ceiling, HTML entity unescaping, and `try...finally` deletion of temporary files.
- **User Isolation:** Each `user_id` is sanitized (`sanitize_user_id`) and isolated in both SQLite and ChromaDB (`storage/chroma/<user_id>`).

---

## Current Limitations

- **Single-Node Local Persistence:** SQLite and local ChromaDB directories are designed for single-host local or small-team execution rather than horizontally scaled multi-region deployments.
- **Groq Rate & Token Limits:** Large multi-item roadmap enrichment or multi-question RAGAS runs on smaller/reasoning Groq models can hit token or rate limits, triggering deterministic or `Unavailable` fallbacks.
- **Ontology & Heuristic Scope:** Custom niche domain acronyms not in `SKILL_ONTOLOGY` rely on LLM extraction when active or token matching when offline.
- **No Authentication Layer:** Workspace switching uses a user-selected identifier (`user_id`) without OAuth/login enforcement.

---

## Future Enhancements

- Add user authentication and encrypted cloud storage (e.g., PostgreSQL + managed vector store) for multi-tenant SaaS deployment.
- Expand `SKILL_ONTOLOGY` and add automated cross-encoder reranking before RAG generation.
- Export tailored resume bullet rewrites and interview transcripts as formatted PDF/Markdown reports.
- Add CI/CD workflows (GitHub Actions) for automated `pytest` and lint checks on pull requests.

---

## Author

- **Author:** Gurram Jaya Sravani
- **GitHub:** [https://github.com/jayasravani05](https://github.com/jayasravani05)

---

## License and Attribution

- **License Status:** This repository is currently **unlicensed** (no `LICENSE` file is included) pending verification of baseline code provenance and third-party licensing terms.
- **Project Provenance & Contributions:**
  - **Reused Baseline:** The initial 6-stage Traditional RAG pattern (document loading, `RecursiveCharacterTextSplitter`, `HuggingFaceEmbeddings`, ChromaDB retrieval, and baseline Q&A prompt) originates from the baseline *AI Career Coach using Traditional RAG* implementation and is preserved in `src/rag_engine.py` for baseline parity and benchmarking.
  - **Original CareerPilot AI Additions:** The 7-node LangGraph multi-agent architecture (`src/agents/`), LangChain tool-calling wrappers (`src/tools.py`), evidence-based skill matching and deterministic scoring engine (`src/skill_engine.py`), SQLite persistence and multi-user Chroma isolation (`src/persistence.py`, `src/rag_engine.py`), JD-linked roadmap engine (`src/roadmap_engine.py`), adaptive mock interview engine (`src/interview_engine.py`), RAGAS benchmarking suite (`src/evaluation.py`, `data/eval_dataset.json`), multi-page UI (`app.py`, `src/ui/`), and test suite (`tests/`) were built as the CareerPilot AI upgrade.
  - **Third-Party Libraries:** Built with open-source frameworks listed in [requirements.txt](requirements.txt) (including LangChain, LangGraph, Streamlit, ChromaDB, HuggingFace Sentence Transformers, RAGAS, Plotly, scikit-learn, pypdf, and docx2txt), each governed by its respective upstream license.
