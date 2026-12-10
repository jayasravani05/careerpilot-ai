# Contributing to CareerPilot AI

Thank you for your interest in contributing to **CareerPilot AI**.

## Development Setup

1. Clone the repository and create a Python virtual environment (Python 3.10–3.13 recommended):
   ```powershell
   py -3.13 -m venv .venv
   .\.venv\Scripts\activate
   pip install -r requirements.txt
   ```
2. Copy `.env.example` to `.env` and add your Groq API key (`GROQ_API_KEY`). Never commit `.env` or personal documents.
3. Run the test suite before and after making changes:
   ```powershell
   pytest -v
   ```

## Engineering Guidelines

- **Modular Separation:** Keep UI code (`src/ui/`), agent orchestration (`src/agents/`), RAG retrieval (`src/rag_engine.py`), business logic (`src/skill_engine.py`, `src/roadmap_engine.py`, `src/interview_engine.py`), persistence (`src/persistence.py`), and evaluation (`src/evaluation.py`) decoupled.
- **No Fabricated Metrics or Scores:**
  - The match score in `src/skill_engine.py` must remain deterministic and explainable from extracted evidence (never invented by an LLM and never labeled an official ATS score).
  - RAGAS metrics in `src/evaluation.py` must distinguish `Unavailable` (`None`) from `0.0`.
- **Privacy & Security Hygiene:**
  - Never hardcode credentials or log raw resume/JD contents.
  - Maintain per-user isolation in SQLite and ChromaDB (`sanitize_user_id` + workspace-scoped collections).
- **Testing:** Add unit tests under `tests/` for any new logic or bug fixes, ensuring offline testability without requiring live API keys.

## Commit Message Style

Use clear, conventional commit messages (e.g., `feat:`, `fix:`, `docs:`, `test:`, `refactor:`) describing the concrete change.
