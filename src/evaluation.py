from __future__ import annotations

import json
import math
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from src.config import get_groq_api_key, get_safe_logger
from src.file_utils import compute_text_hash, sanitize_user_id
from src.models import EvalMetricResult, PipelineBenchmark
from src.rag_engine import (
    build_vectorstore,
    create_documents,
    create_structured_documents,
    get_embeddings,
    get_llm,
    retrieve_context,
    retrieve_upgraded_context,
    run_career_coach,
    run_upgraded_rag,
    split_documents,
)

logger = get_safe_logger(__name__)

DEFAULT_EVAL_DATASET_PATH = Path("data/eval_dataset.json")


def load_eval_dataset(path: Optional[Path] = None) -> List[Dict[str, Any]]:
    """Load curated RAG evaluation questions and ground-truth reference answers."""
    target = Path(path) if path else DEFAULT_EVAL_DATASET_PATH
    if not target.exists():
        raise FileNotFoundError(f"Evaluation dataset not found at {target}")
    data = json.loads(target.read_text(encoding="utf-8"))
    if not isinstance(data, list) or not data:
        raise ValueError("Evaluation dataset must be a non-empty JSON list.")
    return data


def _safe_mean(values: List[Any]) -> Optional[float]:
    clean: List[float] = []
    for v in values:
        if v is None:
            continue
        try:
            f = float(v)
            if not math.isnan(f) and not math.isinf(f):
                clean.append(f)
        except (TypeError, ValueError):
            continue
    if not clean:
        return None
    return round(sum(clean) / len(clean), 4)


def _compute_cross_doc_coverage(
    retrieved_docs: List[Any],
    expected_sources: List[str],
) -> float:
    if not expected_sources:
        return 1.0
    found_types = {
        str(d.metadata.get("doc_type", "")).lower() for d in retrieved_docs
    }
    hits = sum(1 for src in expected_sources if src.lower() in found_types)
    return round(hits / len(expected_sources), 4)


def _evaluate_with_ragas(
    records: List[Dict[str, Any]],
    model: Optional[str] = None,
    api_key: Optional[str] = None,
) -> Tuple[List[EvalMetricResult], List[Dict[str, Any]]]:
    """Run RAGAS evaluation metrics and strictly mark unavailable metrics as None."""
    target_metrics = [
        ("Faithfulness", ("faithfulness",)),
        ("Answer Relevancy", ("answer_relevancy", "response_relevancy")),
        ("Context Precision", ("context_precision", "llm_context_precision_with_reference")),
        ("Context Recall", ("context_recall",)),
    ]

    if not get_groq_api_key(api_key) or any(not r.get("response") for r in records):
        unavailable = [
            EvalMetricResult(
                metric_name=label,
                score=None,
                available=False,
                note="Unavailable: requires GROQ_API_KEY for generation and RAGAS LLM judge.",
            )
            for label, _ in target_metrics
        ]
        return unavailable, records

    try:
        from ragas import EvaluationDataset, evaluate
        from ragas.embeddings import LangchainEmbeddingsWrapper
        from ragas.llms import LangchainLLMWrapper
        from ragas.metrics import (
            AnswerRelevancy,
            ContextPrecision,
            ContextRecall,
            Faithfulness,
        )
    except Exception as exc:
        unavailable = [
            EvalMetricResult(
                metric_name=label,
                score=None,
                available=False,
                note=f"Unavailable: RAGAS import failed ({type(exc).__name__}).",
            )
            for label, _ in target_metrics
        ]
        return unavailable, records

    ragas_rows = [
        {
            "user_input": r["question"],
            "retrieved_contexts": r["contexts"],
            "response": r["response"],
            "reference": r["ground_truth"],
        }
        for r in records
    ]

    try:
        from src.llm_utils import get_groq_llm

        judge_llm = LangchainLLMWrapper(
            get_groq_llm(model=model, temperature=0.0, api_key=api_key, max_tokens=4096)
        )
        judge_emb = LangchainEmbeddingsWrapper(get_embeddings())
        dataset = EvaluationDataset.from_list(ragas_rows)
        metrics_to_run = [
            Faithfulness(),
            AnswerRelevancy(strictness=1),
            ContextPrecision(),
            ContextRecall(),
        ]
        result = evaluate(
            dataset=dataset,
            metrics=metrics_to_run,
            llm=judge_llm,
            embeddings=judge_emb,
            raise_exceptions=False,
        )
        df = result.to_pandas()
    except Exception as exc:
        logger.warning("RAGAS evaluation failed (%s)", type(exc).__name__)
        unavailable = [
            EvalMetricResult(
                metric_name=label,
                score=None,
                available=False,
                note=f"Unavailable: RAGAS execution error ({type(exc).__name__}).",
            )
            for label, _ in target_metrics
        ]
        return unavailable, records

    metric_results: List[EvalMetricResult] = []
    for label, col_candidates in target_metrics:
        matched_col = next((c for c in col_candidates if c in df.columns), None)
        if not matched_col:
            metric_results.append(
                EvalMetricResult(
                    metric_name=label,
                    score=None,
                    available=False,
                    note="Unavailable: metric column not produced by RAGAS.",
                )
            )
            continue

        col_values = df[matched_col].tolist()
        mean_val = _safe_mean(col_values)
        for idx, rec in enumerate(records):
            raw_v = col_values[idx] if idx < len(col_values) else None
            try:
                f_v = float(raw_v) if raw_v is not None else None
                rec[matched_col] = (
                    None if (f_v is None or math.isnan(f_v) or math.isinf(f_v)) else round(f_v, 4)
                )
            except (TypeError, ValueError):
                rec[matched_col] = None

        if mean_val is None:
            metric_results.append(
                EvalMetricResult(
                    metric_name=label,
                    score=None,
                    available=False,
                    note="Unavailable: all sample judge scores returned NaN.",
                )
            )
        else:
            metric_results.append(
                EvalMetricResult(
                    metric_name=label,
                    score=mean_val,
                    available=True,
                    note="Measured via RAGAS on live retrieved contexts & responses.",
                )
            )

    return metric_results, records


def _run_single_pipeline(
    pipeline_name: str,
    mode: str,
    samples: List[Dict[str, Any]],
    resume_text: str,
    jd_text: str,
    user_id: str,
    chunk_size: int,
    chunk_overlap: int,
    model: Optional[str],
    api_key: Optional[str],
) -> PipelineBenchmark:
    uid = sanitize_user_id(user_id)
    w_hash = compute_text_hash(f"{resume_text}\n{jd_text}")[:12]

    if mode == "baseline":
        docs = create_documents(resume_text, jd_text, user_id=uid, workspace_hash=w_hash)
    else:
        docs = create_structured_documents(
            resume_text, jd_text, user_id=uid, workspace_hash=w_hash
        )

    chunks = split_documents(docs, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    vectorstore = build_vectorstore(
        chunks,
        user_id=uid,
        workspace_hash=f"eval_{w_hash}",
        mode=mode,
    )

    has_key = get_groq_api_key(api_key) is not None
    records: List[Dict[str, Any]] = []
    latencies: List[float] = []
    coverages: List[float] = []

    for sample in samples:
        q = sample["question"]
        expected_sources = sample.get("expected_sources", ["resume", "job_description"])
        t0 = time.perf_counter()

        if mode == "baseline":
            if has_key:
                answer, src_docs = run_career_coach(
                    vectorstore, resume_text, jd_text, q, model=model, api_key=api_key
                )
            else:
                _, src_docs = retrieve_context(vectorstore, q, k=6)
                answer = ""
        else:
            if has_key:
                answer, src_docs = run_upgraded_rag(
                    vectorstore, q, user_id=uid, model=model, api_key=api_key, k_per_type=3
                )
            else:
                _, src_docs = retrieve_upgraded_context(
                    vectorstore, q, k_per_type=3, user_id=uid
                )
                answer = ""

        elapsed = round(time.perf_counter() - t0, 3)
        latencies.append(elapsed)
        cov = _compute_cross_doc_coverage(src_docs, expected_sources)
        coverages.append(cov)

        records.append(
            {
                "id": sample.get("id", ""),
                "question": q,
                "ground_truth": sample["ground_truth"],
                "contexts": [d.page_content for d in src_docs],
                "retrieved_sources": [
                    f"{d.metadata.get('doc_type', '?')}|{d.metadata.get('section', '?')}"
                    for d in src_docs
                ],
                "response": answer,
                "cross_doc_coverage": cov,
                "latency_sec": elapsed,
            }
        )

    ragas_metrics, enriched_records = _evaluate_with_ragas(
        records, model=model, api_key=api_key
    )
    coverage_metric = EvalMetricResult(
        metric_name="Cross-Doc Source Coverage",
        score=round(sum(coverages) / len(coverages), 4) if coverages else None,
        available=bool(coverages),
        note="Measured fraction of expected document types (Resume & JD) present in retrieved top-k chunks.",
    )

    return PipelineBenchmark(
        pipeline_name=pipeline_name,
        samples_count=len(samples),
        avg_latency_sec=round(sum(latencies) / len(latencies), 3) if latencies else 0.0,
        metrics=[*ragas_metrics, coverage_metric],
        per_sample=enriched_records,
    )


def run_rag_benchmark(
    resume_text: str,
    jd_text: str,
    *,
    user_id: str = "default_user",
    dataset_path: Optional[Path] = None,
    max_samples: int = 6,
    chunk_size: int = 800,
    chunk_overlap: int = 150,
    model: Optional[str] = None,
    api_key: Optional[str] = None,
) -> Tuple[str, PipelineBenchmark, PipelineBenchmark]:
    """Execute live comparison between Traditional RAG and Upgraded Section-Aware RAG."""
    samples = load_eval_dataset(dataset_path)[:max(1, max_samples)]
    run_id = f"eval_{uuid.uuid4().hex[:10]}"

    traditional = _run_single_pipeline(
        pipeline_name="Traditional RAG (Baseline)",
        mode="baseline",
        samples=samples,
        resume_text=resume_text,
        jd_text=jd_text,
        user_id=user_id,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        model=model,
        api_key=api_key,
    )
    upgraded = _run_single_pipeline(
        pipeline_name="Upgraded Section-Aware RAG",
        mode="upgraded",
        samples=samples,
        resume_text=resume_text,
        jd_text=jd_text,
        user_id=user_id,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        model=model,
        api_key=api_key,
    )
    return run_id, traditional, upgraded
