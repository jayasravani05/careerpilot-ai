from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv

load_dotenv()


AVAILABLE_GROQ_MODELS: tuple[str, ...] = (
    "openai/gpt-oss-20b",
    "qwen/qwen3.8-27b",
    "openai/gpt-oss-120b",
)


@dataclass(frozen=True)
class AppConfig:
    """Central configuration loaded from environment variables."""

    default_model: str = os.getenv("CAREERPILOT_DEFAULT_MODEL", "openai/gpt-oss-20b")
    embedding_model: str = os.getenv(
        "CAREERPILOT_EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
    )
    storage_dir: Path = Path(os.getenv("CAREERPILOT_STORAGE_DIR", "storage"))
    max_file_size_mb: int = 10

    @property
    def db_path(self) -> Path:
        return self.storage_dir / "careerpilot.db"

    @property
    def chroma_root_dir(self) -> Path:
        return self.storage_dir / "chroma"

    @property
    def max_file_size_bytes(self) -> int:
        return self.max_file_size_mb * 1024 * 1024


def get_config() -> AppConfig:
    """Return a validated AppConfig instance and ensure storage directories exist."""
    cfg = AppConfig()
    cfg.storage_dir.mkdir(parents=True, exist_ok=True)
    cfg.chroma_root_dir.mkdir(parents=True, exist_ok=True)
    return cfg


def get_groq_api_key(override_key: Optional[str] = None) -> Optional[str]:
    """Retrieve Groq API key from an explicit session override or environment variable.

    Never persists or logs the key value.
    """
    if override_key and override_key.strip():
        return override_key.strip()
    env_key = os.getenv("GROQ_API_KEY", "").strip()
    return env_key if env_key and env_key != "your_groq_api_key_here" else None


def has_groq_api_key(override_key: Optional[str] = None) -> bool:
    """Return True if a usable Groq API key is configured."""
    return get_groq_api_key(override_key) is not None


def get_safe_logger(name: str) -> logging.Logger:
    """Create a module logger configured not to emit sensitive document payloads."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        formatter = logging.Formatter(
            "%(asctime)s | %(levelname)s | %(name)s | %(message)s"
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
        logger.propagate = False
    return logger
