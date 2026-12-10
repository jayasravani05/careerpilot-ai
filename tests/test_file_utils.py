from __future__ import annotations

import io
import zipfile
from dataclasses import dataclass

import pytest

from src.file_utils import (
    compute_text_hash,
    read_uploaded_file,
    sanitize_user_id,
    validate_document_text,
)


@dataclass
class FakeUpload:
    name: str
    data: bytes

    def getvalue(self) -> bytes:
        return self.data


def _build_minimal_docx(text: str) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(
            "[Content_Types].xml",
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
            '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
            '<Default Extension="xml" ContentType="application/xml"/>'
            '<Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>'
            "</Types>",
        )
        zf.writestr(
            "_rels/.rels",
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/>'
            "</Relationships>",
        )
        zf.writestr(
            "word/document.xml",
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
            f"<w:body><w:p><w:r><w:t>{text}</w:t></w:r></w:p></w:body>"
            "</w:document>",
        )
    return buf.getvalue()


def test_read_txt_upload() -> None:
    upload = FakeUpload(name="resume.txt", data=b"Python Developer with FastAPI experience.")
    assert read_uploaded_file(upload) == "Python Developer with FastAPI experience."


def test_read_docx_upload() -> None:
    docx_bytes = _build_minimal_docx("Built RAG pipelines with Python and ChromaDB.")
    upload = FakeUpload(name="resume.docx", data=docx_bytes)
    extracted = read_uploaded_file(upload)
    assert "ChromaDB" in extracted


def test_unsupported_extension_raises() -> None:
    upload = FakeUpload(name="malware.exe", data=b"MZ")
    with pytest.raises(ValueError, match="Unsupported file type"):
        read_uploaded_file(upload)


def test_empty_file_raises() -> None:
    upload = FakeUpload(name="empty.txt", data=b"")
    with pytest.raises(ValueError, match="empty"):
        read_uploaded_file(upload)


def test_validate_document_text_and_sanitize() -> None:
    assert validate_document_text("  Valid resume text with enough characters  ") != ""
    with pytest.raises(ValueError):
        validate_document_text("short")
    assert sanitize_user_id("User Name!@#123") == "User_Name___123"
    assert len(compute_text_hash("abc")) == 64
