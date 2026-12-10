# Setup & Execution Guide

## Prerequisites

- **Python:** 3.10 – 3.13 (verified on Python 3.13.2)
- **Groq API Key:** Required for LLM-assisted agents, RAG Q&A, semantic interview grading, and RAGAS evaluation. Obtain a key from the Groq console. *(Offline deterministic mode remains available without a key.)*

## 1. Environment Setup

### Windows (PowerShell)

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
```

### macOS / Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## 2. Configure Environment Variables

Copy `.env.example` to `.env` and fill in your credentials:

```env
GROQ_API_KEY=your_groq_api_key_here
CAREERPILOT_DEFAULT_MODEL=openai/gpt-oss-20b
CAREERPILOT_EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2
CAREERPILOT_STORAGE_DIR=storage
```

Alternatively, you can paste a session-only `GROQ_API_KEY` on the **Settings** page in the UI (kept in memory only).

## 3. Run the Application

```powershell
streamlit run app.py
```

The application opens at `http://localhost:8501`.

> **First-Run Embedding Note:** On first use of vector indexing, `sentence-transformers/all-MiniLM-L6-v2` (~90 MB) is downloaded from HuggingFace Hub and cached locally. `src/rag_engine.py` automatically disables `hf_xet` (`HF_HUB_DISABLE_XET=1`) to prevent Windows download stalls and prefers the local cache (`local_files_only=True`) once downloaded.

## 4. Run Tests

```powershell
pytest -v
```

Unit tests use fast deterministic hash embeddings and offline stubs where appropriate so all 15 tests run without network calls or API keys.

## 5. Run Live RAGAS Evaluation

Navigate to **RAG Evaluation** in the sidebar, select the number of curated test questions from `data/eval_dataset.json`, and click **Run Live RAG Benchmark (Traditional vs Upgraded)**. Ensure `GROQ_API_KEY` is active to compute LLM-judged metrics (`Faithfulness`, `Answer Relevancy`, `Context Precision`, `Context Recall`).
