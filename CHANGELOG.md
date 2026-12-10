# Changelog

All notable changes to **CareerPilot AI** are documented in this file.

## Unreleased — CareerPilot AI Upgrade

### Added
- **7-Node LangGraph Agentic Workflow (`src/agents/`):**
  - Implemented `CareerPilotState` and compiled `StateGraph` with conditional routing (`full_analysis`, `roadmap_refresh`, `interview_question`, `interview_evaluate`) across *Resume Analyzer*, *JD Analyzer*, *Skill Evidence Matcher*, *Career Gap Analyzer*, *Learning Roadmap*, *Interview Prep*, and *Performance Evaluator* agents.
- **Tool Calling (`src/tools.py`):**
  - Added LangChain `@tool` wrappers for skill extraction, evidence verification, explainable scoring, roadmap generation, interview question generation, and answer evaluation.
- **Evidence-Based Skill Intelligence (`src/skill_engine.py`):**
  - Added section-aware resume/JD parsing, canonical skill ontology matching, strict rule preventing listed-only skills from being classified as `Verified`, and deterministic scoring (`0.65 * Skill Coverage + 0.20 * Evidence Depth + 0.15 * Role Alignment`).
- **Personalized Career Roadmap (`src/roadmap_engine.py`) & Local Persistence (`src/persistence.py`):**
  - Added JD-linked milestone generation with Kanban/Timeline tracking (`Not Started`, `In Progress`, `Completed`) persisted per user in SQLite (`storage/careerpilot.db`).
- **Adaptive AI Mock Interview (`src/interview_engine.py`):**
  - Added `Technical`, `HR`, and `Project-Based` interview modes, 4-dimension evaluation (`Correctness`, `Technical Depth`, `Clarity`, `Relevance`), dynamic difficulty adaptation (`easy` / `medium` / `hard`), and final performance reports.
- **RAG Evaluation & Benchmarking (`src/evaluation.py`, `data/eval_dataset.json`):**
  - Integrated RAGAS (`Faithfulness`, `Answer Relevancy`, `Context Precision`, `Context Recall`) alongside `Cross-Doc Source Coverage` and latency comparison between Traditional RAG and Upgraded Section-Aware RAG.
- **Multi-Page SaaS UI (`app.py`, `src/ui/`):**
  - Built 7 pages (*Dashboard*, *Resume Analysis*, *Skill Intelligence*, *Career Roadmap*, *AI Mock Interview*, *RAG Evaluation*, *Settings*) with interactive Plotly charts and custom dark theme (`.streamlit/config.toml`).
- **Automated Test Suite (`tests/`):**
  - Added 15 unit and integration tests covering file validation, skill matching, SQLite isolation, ChromaDB retrieval, LangGraph routing, adaptive interviews, and evaluation handling.

### Changed
- **Preserved & Upgraded RAG Pipeline (`src/rag_engine.py`):**
  - Preserved the 6-stage Traditional RAG baseline while replacing destructive global `shutil.rmtree` rebuilds with user-isolated ChromaDB collections, lazy-loaded HuggingFace embeddings (`HF_HUB_DISABLE_XET=1`), and balanced cross-document MMR retrieval (`retrieve_upgraded_context`).
- **Hardened File Parsing (`src/file_utils.py`):**
  - Added extension/size/text validation, HTML entity unescaping, `getvalue()` stream safety, and `try...finally` temporary file cleanup.
- **Updated Active Groq Models (`src/config.py`):**
  - Configured `openai/gpt-oss-20b` (default), `qwen/qwen3.8-27b`, and `openai/gpt-oss-120b` with structured JSON fallback in `src/llm_utils.py`.
