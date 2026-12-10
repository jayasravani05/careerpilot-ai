from __future__ import annotations

from pathlib import Path
from typing import List

from langchain_core.embeddings import Embeddings

from src import evaluation, rag_engine
from src.evaluation import load_eval_dataset, run_rag_benchmark


class _FastHashEmbeddings(Embeddings):
    def _vec(self, text: str) -> List[float]:
        v = [0.0] * 32
        for tok in text.lower().split():
            v[hash(tok) % 32] += 1.0
        n = sum(x * x for x in v) ** 0.5 or 1.0
        return [x / n for x in v]

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return [self._vec(t) for t in texts]

    def embed_query(self, text: str) -> List[float]:
        return self._vec(text)


def test_eval_dataset_valid() -> None:
    ds = load_eval_dataset()
    assert len(ds) >= 4
    assert all("question" in row and "ground_truth" in row for row in ds)


def test_benchmark_marks_unavailable_metrics_without_fabricating(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setattr(rag_engine, "get_embeddings", lambda model_name=None: _FastHashEmbeddings())
    monkeypatch.setattr(rag_engine, "get_user_chroma_dir", lambda uid: tmp_path / uid)
    monkeypatch.setattr(evaluation, "get_groq_api_key", lambda api_key=None: None)

    res = Path("data/sample_resume.txt").read_text(encoding="utf-8")
    jd = Path("data/sample_job_description.txt").read_text(encoding="utf-8")

    run_id, trad, upg = run_rag_benchmark(
        res,
        jd,
        user_id="eval_test",
        max_samples=2,
        api_key=None,
    )
    assert run_id.startswith("eval_")
    assert trad.samples_count == 2
    assert upg.samples_count == 2

    # LLM-based RAGAS metrics must be marked Unavailable (score=None), NEVER fabricated as 0.0
    trad_faith = next(m for m in trad.metrics if m.metric_name == "Faithfulness")
    assert trad_faith.available is False
    assert trad_faith.score is None

    # Deterministic Cross-Doc Source Coverage IS available and measured
    upg_cov = next(m for m in upg.metrics if m.metric_name == "Cross-Doc Source Coverage")
    assert upg_cov.available is True
    assert upg_cov.score is not None and upg_cov.score == 1.0
