from __future__ import annotations

import hashlib
import html
import re
import tempfile
from pathlib import Path
from typing import Protocol, runtime_checkable

import docx2txt
from pypdf import PdfReader

from src.config import get_config, get_safe_logger

logger = get_safe_logger(__name__)

ALLOWED_EXTENSIONS = {".txt", ".pdf", ".docx"}


@runtime_checkable
class UploadedFileLike(Protocol):
    name: str

    def getvalue(self) -> bytes: ...


def sanitize_user_id(user_id: str) -> str:
    """Normalize user/workspace identifier to safe filesystem/collection characters."""
    cleaned = re.sub(r"[^a-zA-Z0-9_-]", "_", (user_id or "").strip())
    return cleaned[:48] or "default_user"


def compute_text_hash(text: str) -> str:
    """Return a short deterministic SHA-256 digest of text without exposing content."""
    return hashlib.sha256((text or "").encode("utf-8", errors="ignore")).hexdigest()


def validate_document_text(text: str, label: str = "Document", min_chars: int = 20) -> str:
    """Validate non-empty document text and normalize line endings and HTML entities."""
    unescaped = html.unescape(text or "")
    normalized = unescaped.replace("\r\n", "\n").replace("\r", "\n").strip()
    if not normalized:
        raise ValueError(f"{label} cannot be empty. Please upload a file or paste text.")
    if len(normalized) < min_chars:
        raise ValueError(
            f"{label} is too short ({len(normalized)} chars). Provide at least {min_chars} characters."
        )
    return normalized


def read_uploaded_file(uploaded_file: UploadedFileLike | None) -> str:
    """Safely extract text from an uploaded .txt, .pdf, or .docx file.

    Cleans up any temporary files and never logs extracted file contents.
    """
    if uploaded_file is None:
        return ""

    cfg = get_config()
    filename = getattr(uploaded_file, "name", "") or ""
    suffix = Path(filename).suffix.lower()

    if suffix not in ALLOWED_EXTENSIONS:
        raise ValueError(
            f"Unsupported file type '{suffix or 'unknown'}'. Please upload .txt, .pdf, or .docx."
        )

    if hasattr(uploaded_file, "getvalue"):
        raw_bytes = uploaded_file.getvalue()
    elif hasattr(uploaded_file, "read"):
        raw_bytes = uploaded_file.read()
    else:
        raise ValueError("Uploaded object does not support reading bytes.")

    if not raw_bytes:
        raise ValueError("Uploaded file is empty.")

    if len(raw_bytes) > cfg.max_file_size_bytes:
        raise ValueError(
            f"File exceeds maximum allowed size of {cfg.max_file_size_mb} MB."
        )

    if suffix == ".txt":
        text = raw_bytes.decode("utf-8", errors="ignore").strip()
        if not text:
            raise ValueError("Uploaded text file contains no readable text.")
        logger.info("Extracted text from uploaded .txt file (%d chars)", len(text))
        return text

    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(raw_bytes)
            tmp_path = Path(tmp.name)

        if suffix == ".pdf":
            reader = PdfReader(str(tmp_path))
            pages = [page.extract_text() or "" for page in reader.pages]
            text = "\n".join(pages).strip()
        elif suffix == ".docx":
            text = (docx2txt.process(str(tmp_path)) or "").strip()
        else:
            raise ValueError("Unsupported file type.")

        if not text:
            raise ValueError(
                f"No readable text could be extracted from '{Path(filename).name}'."
            )
        logger.info("Extracted text from %s file (%d chars)", suffix, len(text))
        return text
    except ValueError:
        raise
    except Exception as exc:
        logger.warning("Failed to parse %s upload: %s", suffix, type(exc).__name__)
        raise ValueError(f"Could not parse {suffix} file: {exc}") from exc
    finally:
        if tmp_path is not None:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                logger.warning("Temporary file cleanup failed for %s", suffix)
