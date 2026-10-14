"""Environment-based configuration for the local RAG service."""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def configure_logging(level: str) -> None:
    """Configure process logging once, without replacing handlers pytest installed."""
    root = logging.getLogger()
    if not root.handlers:
        logging.basicConfig(
            level=getattr(logging, level.upper(), logging.INFO),
            format="%(asctime)s %(levelname)s %(name)s %(message)s",
        )
    root.setLevel(getattr(logging, level.upper(), logging.INFO))


@dataclass(frozen=True)
class Settings:
    """Runtime settings loaded from the environment and an optional `.env` file."""

    project_root: Path
    ollama_base_url: str
    chat_model: str
    embedding_model: str
    embed_batch_size: int
    ollama_timeout_seconds: float
    ollama_max_retries: int
    ollama_retry_backoff_seconds: float
    chunk_size_tokens: int
    chunk_overlap_tokens: int
    top_k: int
    chroma_dir: Path
    pdf_dir: Path
    collection_name: str
    api_key: str
    rag_model_name: str
    log_level: str
    temperature: float
    num_ctx: int
    history_messages: int
    host: str
    port: int

    @property
    def ollama_url(self) -> str:
        return self.ollama_base_url.rstrip("/")


def load_settings() -> Settings:
    """Load settings from the project `.env` file and the process environment."""
    load_dotenv(PROJECT_ROOT / ".env")
    chunk_size = _env_int("CHUNK_SIZE_TOKENS", 800)
    chunk_overlap = _env_int("CHUNK_OVERLAP_TOKENS", 120)
    if chunk_size < 1:
        raise ValueError("CHUNK_SIZE_TOKENS must be at least 1")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("CHUNK_OVERLAP_TOKENS must be >= 0 and smaller than CHUNK_SIZE_TOKENS")

    top_k = _env_int("TOP_K", 5)
    if top_k < 1:
        raise ValueError("TOP_K must be at least 1")

    batch_size = _env_int("EMBED_BATCH_SIZE", 16)
    if batch_size < 1:
        raise ValueError("EMBED_BATCH_SIZE must be at least 1")

    return Settings(
        project_root=PROJECT_ROOT,
        ollama_base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").strip(),
        chat_model=os.getenv("CHAT_MODEL", "qwen3:8b").strip(),
        embedding_model=os.getenv("EMBEDDING_MODEL", "qwen3-embedding:0.6b").strip(),
        embed_batch_size=batch_size,
        ollama_timeout_seconds=_env_float("OLLAMA_TIMEOUT_SECONDS", 180),
        ollama_max_retries=_env_int("OLLAMA_MAX_RETRIES", 3),
        ollama_retry_backoff_seconds=_env_float("OLLAMA_RETRY_BACKOFF_SECONDS", 0.5),
        chunk_size_tokens=chunk_size,
        chunk_overlap_tokens=chunk_overlap,
        top_k=top_k,
        chroma_dir=_resolve_path(os.getenv("CHROMA_DIR", "data/chroma")),
        pdf_dir=_resolve_path(os.getenv("PDF_DIR", "data/pdfs")),
        collection_name=os.getenv("COLLECTION_NAME", "research_pdfs").strip(),
        api_key=os.getenv("API_KEY", "local-dev-key").strip(),
        rag_model_name=os.getenv("RAG_MODEL_NAME", "zhaw-rag").strip(),
        log_level=os.getenv("LOG_LEVEL", "INFO").strip() or "INFO",
        temperature=_env_float("TEMPERATURE", 0.2),
        num_ctx=_env_int("NUM_CTX", 8192),
        history_messages=_env_int("HISTORY_MESSAGES", 6),
        host=os.getenv("HOST", "0.0.0.0").strip() or "0.0.0.0",
        port=_env_int("PORT", 8000),
    )


def _resolve_path(value: str) -> Path:
    path = Path(value.strip())
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        return int(raw.strip())
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer") from exc


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        return float(raw.strip())
    except ValueError as exc:
        raise ValueError(f"{name} must be a number") from exc
