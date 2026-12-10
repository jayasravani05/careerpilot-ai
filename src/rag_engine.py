from __future__ import annotations

import os
import re
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq
from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.config import get_config, get_groq_api_key, get_safe_logger
from src.file_utils import compute_text_hash, sanitize_user_id

load_dotenv()

logger = get_safe_logger(__name__)


def get_llm(
    model: Optional[str] = None,
    temperature: float = 0.2,
    api_key: Optional[str] = None,
) -> ChatGroq:
    """Create a Groq chat LLM using environment variable or session override."""
    cfg = get_config()
    resolved_key = get_groq_api_key(api_key)
    if not resolved_key:
        raise ValueError(
            "GROQ_API_KEY not found. Create a .env file or provide a session key in Settings."
        )
    return ChatGroq(
        model=model or cfg.default_model,
        temperature=temperature,
        api_key=resolved_key,
    )


@lru_cache(maxsize=2)
def _cached_embeddings(model_name: str):
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    from langchain_huggingface import HuggingFaceEmbeddings

    try:
        return HuggingFaceEmbeddings(
            model_name=model_name,
            model_kwargs={"local_files_only": True},
        )
    except Exception:
        return HuggingFaceEmbeddings(model_name=model_name)


def get_embeddings(model_name: Optional[str] = None):
    """Return cached HuggingFace sentence-transformer embeddings."""
    cfg = get_config()
    return _cached_embeddings(model_name or cfg.embedding_model)


# ------------------------------------------------------------------
# Stage 1: Load & Parse Documents
# ------------------------------------------------------------------
def load_text_file(file_path: str, source_name: str, doc_type: str) -> List[Document]:
    path = Path(file_path)
    text = path.read_text(encoding="utf-8", errors="ignore")
    return [
        Document(
            page_content=text,
            metadata={"source": source_name, "doc_type": doc_type, "section": "full"},
        )
    ]


def parse_resume_sections(resume_text: str) -> Dict[str, str]:
    """Split a resume into normalized sections for evidence tracking."""
    heading_aliases = {
        "summary": "Summary",
        "professional summary": "Summary",
        "objective": "Summary",
        "profile": "Summary",
        "skills": "Skills",
        "technical skills": "Skills",
        "core competencies": "Skills",
        "tools & technologies": "Skills",
        "projects": "Projects",
        "key projects": "Projects",
        "academic projects": "Projects",
        "experience": "Experience",
        "work experience": "Experience",
        "professional experience": "Experience",
        "internship": "Experience",
        "internships": "Experience",
        "education": "Education",
        "certifications": "Certifications",
        "certificates": "Certifications",
        "achievements": "Achievements",
    }

    sections: Dict[str, List[str]] = {}
    current_section = "Header"

    for raw_line in (resume_text or "").splitlines():
        line = raw_line.strip()
        if not line:
            continue

        # Check standalone heading like "Skills:" or "PROJECTS"
        normalized = re.sub(r"[:\-\s]+$", "", line).strip().lower()
        if normalized in heading_aliases and len(line) <= 45:
            current_section = heading_aliases[normalized]
            sections.setdefault(current_section, [])
            continue

        # Check inline heading like "Role: ..." or "Skills: Python, SQL"
        inline_match = re.match(r"^([A-Za-z &/]{3,32}):\s+(.+)$", line)
        if inline_match:
            prefix = inline_match.group(1).strip().lower()
            remainder = inline_match.group(2).strip()
            if prefix in heading_aliases:
                current_section = heading_aliases[prefix]
                sections.setdefault(current_section, []).append(remainder)
                continue

        sections.setdefault(current_section, []).append(line)

    return {k: "\n".join(v).strip() for k, v in sections.items() if v}


def parse_jd_sections(jd_text: str) -> Dict[str, str]:
    """Split a job description into normalized sections."""
    heading_aliases = {
        "role": "Role",
        "job title": "Role",
        "position": "Role",
        "about the role": "Overview",
        "overview": "Overview",
        "responsibilities": "Responsibilities",
        "key responsibilities": "Responsibilities",
        "what you will do": "Responsibilities",
        "required skills": "Required Skills",
        "requirements": "Required Skills",
        "must have": "Required Skills",
        "qualifications": "Required Skills",
        "preferred skills": "Preferred Skills",
        "nice to have": "Preferred Skills",
        "bonus skills": "Preferred Skills",
    }

    sections: Dict[str, List[str]] = {}
    current_section = "Overview"

    for raw_line in (jd_text or "").splitlines():
        line = raw_line.strip()
        if not line:
            continue

        normalized = re.sub(r"[:\-\s]+$", "", line).strip().lower()
        if normalized in heading_aliases and len(line) <= 50:
            current_section = heading_aliases[normalized]
            sections.setdefault(current_section, [])
            continue

        inline_match = re.match(r"^([A-Za-z &/]{3,35}):\s+(.+)$", line)
        if inline_match:
            prefix = inline_match.group(1).strip().lower()
            remainder = inline_match.group(2).strip()
            if prefix in heading_aliases:
                current_section = heading_aliases[prefix]
                sections.setdefault(current_section, []).append(remainder)
                continue

        sections.setdefault(current_section, []).append(line)

    return {k: "\n".join(v).strip() for k, v in sections.items() if v}


def create_documents(
    resume_text: str,
    jd_text: str,
    user_id: str = "default_user",
    workspace_hash: Optional[str] = None,
) -> List[Document]:
    """Create baseline LangChain Document objects with user isolation metadata."""
    uid = sanitize_user_id(user_id)
    w_hash = workspace_hash or compute_text_hash(f"{resume_text}\n---\n{jd_text}")[:16]
    return [
        Document(
            page_content=resume_text,
            metadata={
                "source": "uploaded_resume",
                "doc_type": "resume",
                "section": "full",
                "user_id": uid,
                "workspace_hash": w_hash,
            },
        ),
        Document(
            page_content=jd_text,
            metadata={
                "source": "uploaded_job_description",
                "doc_type": "job_description",
                "section": "full",
                "user_id": uid,
                "workspace_hash": w_hash,
            },
        ),
    ]


def create_structured_documents(
    resume_text: str,
    jd_text: str,
    user_id: str = "default_user",
    workspace_hash: Optional[str] = None,
) -> List[Document]:
    """Create section-aware Document objects for upgraded metadata-filtered RAG."""
    uid = sanitize_user_id(user_id)
    w_hash = workspace_hash or compute_text_hash(f"{resume_text}\n---\n{jd_text}")[:16]
    docs: List[Document] = []

    for section, content in parse_resume_sections(resume_text).items():
        docs.append(
            Document(
                page_content=f"[Resume | {section}]\n{content}",
                metadata={
                    "source": f"resume_{section.lower()}",
                    "doc_type": "resume",
                    "section": section,
                    "user_id": uid,
                    "workspace_hash": w_hash,
                },
            )
        )

    for section, content in parse_jd_sections(jd_text).items():
        docs.append(
            Document(
                page_content=f"[Job Description | {section}]\n{content}",
                metadata={
                    "source": f"jd_{section.lower().replace(' ', '_')}",
                    "doc_type": "job_description",
                    "section": section,
                    "user_id": uid,
                    "workspace_hash": w_hash,
                },
            )
        )

    return docs or create_documents(resume_text, jd_text, user_id=uid, workspace_hash=w_hash)


# ------------------------------------------------------------------
# Stage 2: Split Documents
# ------------------------------------------------------------------
def split_documents(
    docs: List[Document], chunk_size: int = 800, chunk_overlap: int = 150
) -> List[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ".", " ", ""],
    )
    return splitter.split_documents(docs)


# ------------------------------------------------------------------
# Stage 3 + 4: Non-Destructive User-Isolated Vector Store
# ------------------------------------------------------------------
def get_user_chroma_dir(user_id: str) -> Path:
    cfg = get_config()
    uid = sanitize_user_id(user_id)
    user_dir = cfg.chroma_root_dir / uid
    user_dir.mkdir(parents=True, exist_ok=True)
    return user_dir


def build_collection_name(user_id: str, workspace_hash: str, mode: str = "rag") -> str:
    uid = sanitize_user_id(user_id)[:18]
    short_hash = (workspace_hash or "default")[:12]
    safe_mode = re.sub(r"[^a-zA-Z0-9_-]", "", mode)[:10] or "rag"
    name = f"cp_{safe_mode}_{uid}_{short_hash}"
    # Chroma collection names must be 3-63 chars, alphanumeric/underscore/hyphen
    return name[:63]


def build_vectorstore(
    chunks: List[Document],
    persist_directory: Optional[str] = None,
    user_id: str = "default_user",
    workspace_hash: Optional[str] = None,
    mode: str = "baseline",
) -> Chroma:
    """Build or load a non-destructive, user-isolated Chroma vector store.

    Avoids global directory deletion so multiple users never mix or overwrite
    each other's indices.
    """
    if not chunks:
        raise ValueError("Cannot build vector store from empty document chunks.")

    uid = sanitize_user_id(user_id)
    inferred_hash = workspace_hash or str(chunks[0].metadata.get("workspace_hash", "default"))
    target_dir = Path(persist_directory) if persist_directory else get_user_chroma_dir(uid)
    target_dir.mkdir(parents=True, exist_ok=True)

    collection_name = build_collection_name(uid, inferred_hash, mode=mode)
    embeddings = get_embeddings()

    # Replace only this specific collection if it already exists (never rmtree the root DB)
    existing = Chroma(
        collection_name=collection_name,
        embedding_function=embeddings,
        persist_directory=str(target_dir),
    )
    try:
        existing_ids = existing.get().get("ids", [])
        if existing_ids:
            existing.delete(ids=existing_ids)
    except Exception as exc:
        logger.debug("Collection pre-clean skipped (%s)", type(exc).__name__)

    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=str(target_dir),
        collection_name=collection_name,
    )
    logger.info(
        "Built isolated Chroma collection=%s chunks=%d user=%s",
        collection_name,
        len(chunks),
        uid,
    )
    return vectorstore


def clear_user_vectorstore(user_id: str) -> None:
    """Delete only the specified user's Chroma collections safely."""
    user_dir = get_user_chroma_dir(user_id)
    if not user_dir.exists():
        return
    try:
        import chromadb

        client = chromadb.PersistentClient(path=str(user_dir))
        for col in client.list_collections():
            client.delete_collection(name=col.name)
        logger.info("Cleared Chroma collections for user=%s", sanitize_user_id(user_id))
    except Exception as exc:
        logger.warning("Could not clear user collections: %s", type(exc).__name__)


# ------------------------------------------------------------------
# Stage 5: Retrieve Context (Baseline + Upgraded)
# ------------------------------------------------------------------
def retrieve_context(
    vectorstore: Chroma, query: str, k: int = 5
) -> Tuple[str, List[Document]]:
    """Traditional similarity search baseline."""
    retriever = vectorstore.as_retriever(search_kwargs={"k": k})
    docs = retriever.invoke(query)
    context = "\n\n".join(
        [f"SOURCE: {d.metadata}\nCONTENT:\n{d.page_content}" for d in docs]
    )
    return context, docs


def retrieve_upgraded_context(
    vectorstore: Chroma,
    query: str,
    k_per_type: int = 3,
    user_id: Optional[str] = None,
) -> Tuple[str, List[Document]]:
    """Balanced cross-document retrieval across Resume and Job Description sections.

    Prevents a single document from crowding out the other in top-k retrieval
    and enforces optional user_id metadata filtering.
    """
    collected: List[Document] = []
    seen_contents: set[str] = set()

    for doc_type in ("resume", "job_description"):
        filter_clause: Dict[str, object]
        if user_id:
            filter_clause = {
                "$and": [
                    {"doc_type": doc_type},
                    {"user_id": sanitize_user_id(user_id)},
                ]
            }
        else:
            filter_clause = {"doc_type": doc_type}

        try:
            docs = vectorstore.max_marginal_relevance_search(
                query,
                k=k_per_type,
                fetch_k=max(k_per_type * 3, 6),
                filter=filter_clause,
            )
        except Exception:
            docs = vectorstore.similarity_search(query, k=k_per_type, filter=filter_clause)

        for doc in docs:
            key = f"{doc.metadata.get('doc_type')}:{doc.page_content[:120]}"
            if key not in seen_contents:
                seen_contents.add(key)
                collected.append(doc)

    context = "\n\n".join(
        [
            f"[{d.metadata.get('doc_type', 'doc').upper()} | {d.metadata.get('section', 'section')}]\n{d.page_content}"
            for d in collected
        ]
    )
    return context, collected


# ------------------------------------------------------------------
# Stage 6: Traditional Baseline & Upgraded RAG Generation
# ------------------------------------------------------------------
def run_career_coach(
    vectorstore: Chroma,
    resume_text: str,
    jd_text: str,
    question: str,
    model: Optional[str] = None,
    api_key: Optional[str] = None,
) -> Tuple[str, List[Document]]:
    """Traditional RAG baseline pipeline (preserved for baseline mode & benchmarking)."""
    llm = get_llm(model=model, api_key=api_key)

    retrieval_query = (
        "Resume content and job description content relevant to this career coaching question:\n"
        f"{question}"
    )

    context, source_docs = retrieve_context(vectorstore, retrieval_query, k=6)

    prompt = ChatPromptTemplate.from_template(
        """
You are an expert AI Career Coach for students, freshers and working professionals.
Use ONLY the given context from the resume and job description.
Do not invent skills, experience or job requirements.

CONTEXT:
{context}

USER QUESTION:
{question}

Give a clear, practical answer with these sections when relevant:
1. Current Match Summary
2. Strengths
3. Missing Skills / Gaps
4. Recommended Improvements
5. Suggested Projects
6. Interview Preparation Tips

Keep the answer simple, actionable and beginner-friendly.
"""
    )

    chain = prompt | llm | StrOutputParser()
    answer = chain.invoke({"context": context, "question": question})
    return answer, source_docs


def run_upgraded_rag(
    vectorstore: Chroma,
    question: str,
    user_id: Optional[str] = None,
    model: Optional[str] = None,
    api_key: Optional[str] = None,
    k_per_type: int = 3,
) -> Tuple[str, List[Document]]:
    """Upgraded section-aware, cross-document MMR RAG response."""
    llm = get_llm(model=model, api_key=api_key)
    context, source_docs = retrieve_upgraded_context(
        vectorstore, question, k_per_type=k_per_type, user_id=user_id
    )

    prompt = ChatPromptTemplate.from_template(
        """
You are CareerPilot AI, an evidence-based Career Intelligence Assistant.
Answer strictly using the retrieved Resume and Job Description sections below.
Rules:
- Distinguish between skills merely listed in a Skills section vs skills proven in Projects or Experience.
- Cite the exact section (e.g., [RESUME | Projects], [JOB_DESCRIPTION | Required Skills]) for each claim.
- Do NOT invent skills, experience, metrics, or an official ATS score.
- If the context lacks information to answer part of the question, state that clearly.

RETRIEVED SECTIONS:
{context}

USER QUESTION:
{question}

Provide a structured, concise, evidence-backed response.
"""
    )
    chain = prompt | llm | StrOutputParser()
    answer = chain.invoke({"context": context, "question": question})
    return answer, source_docs


def generate_complete_report(
    vectorstore: Chroma,
    resume_text: str,
    jd_text: str,
    model: Optional[str] = None,
    api_key: Optional[str] = None,
) -> Tuple[str, List[Document]]:
    """Traditional RAG complete report baseline."""
    question = (
        "Analyze this resume against this job description. Provide match summary, "
        "skill match, missing skills, resume improvement suggestions, project suggestions, "
        "and interview questions grounded strictly in the provided context."
    )
    return run_career_coach(
        vectorstore, resume_text, jd_text, question, model=model, api_key=api_key
    )
