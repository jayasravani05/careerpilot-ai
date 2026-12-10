from __future__ import annotations

import hashlib
from pathlib import Path
from typing import List

from langchain_core.embeddings import Embeddings

from src import rag_engine
from src.rag_engine import (
    build_vectorstore,
    create_documents,
    create_structured_documents,
    retrieve_context,
    retrieve_upgraded_context,
    split_documents,
)


class _DeterministicTestEmbeddings(Embeddings):
    def _embed(self, text: str) -> List[float]:
        vec = [0.0] * 32
        for tok in text.lower().split():
            idx = int(hashlib.md5(tok.encode("utf-8")).hexdigest(), 16) % 32
            vec[idx] += 1.0
        norm = sum(x * x for x in vec) ** 0.5 or 1.0
        return [x / norm for x in vec]

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return [self._embed(t) for t in texts]

    def embed_query(self, text: str) -> List[float]:
        return self._embed(text)


def test_structured_documents_and_isolated_vectorstores(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setattr(rag_engine, "get_embeddings", lambda model_name=None: _DeterministicTestEmbeddings())

    res = Path("data/sample_resume.txt").read_text(encoding="utf-8")
    jd = Path("data/sample_job_description.txt").read_text(encoding="utf-8")

    base_docs = create_documents(res, jd, user_id="user_a", workspace_hash="hash_a")
    assert len(base_docs) == 2

    struct_docs = create_structured_documents(res, jd, user_id="user_a", workspace_hash="hash_a")
    assert len(struct_docs) >= 4
    assert any(d.metadata.get("section") == "Projects" for d in struct_docs)
    assert any(d.metadata.get("doc_type") == "job_description" for d in struct_docs)

    chunks_a = split_documents(struct_docs, chunk_size=400, chunk_overlap=50)
    vs_a = build_vectorstore(
        chunks_a,
        persist_directory=str(tmp_path / "chroma_a"),
        user_id="user_a",
        workspace_hash="hash_a",
        mode="upgraded",
    )

    chunks_b = split_documents(
        create_structured_documents("Name: Bob\nSkills: Java, Spring", "Role: Java Engineer", user_id="user_b", workspace_hash="hash_b"),
        chunk_size=400,
        chunk_overlap=50,
    )
    vs_b = build_vectorstore(
        chunks_b,
        persist_directory=str(tmp_path / "chroma_b"),
        user_id="user_b",
        workspace_hash="hash_b",
        mode="upgraded",
    )

    _, base_hits = retrieve_context(vs_a, "LangChain RAG skills", k=3)
    assert len(base_hits) > 0

    _, up_hits = retrieve_upgraded_context(vs_a, "LangChain RAG skills", k_per_type=2, user_id="user_a")
    doc_types = {d.metadata.get("doc_type") for d in up_hits}
    assert "resume" in doc_types
    assert "job_description" in doc_types

    # User B store remains isolated
    _, b_hits = retrieve_upgraded_context(vs_b, "Java", k_per_type=2, user_id="user_b")
    assert all(d.metadata.get("user_id") == "user_b" for d in b_hits)
