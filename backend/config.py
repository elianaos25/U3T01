"""Configuración central leída de variables de entorno (.env). Nunca contiene secretos."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

# Dentro de Docker las variables llegan por env_file; fuera de Docker se lee el .env del repo.
load_dotenv(Path(__file__).resolve().parent.parent / ".env", override=False)


def _int(name: str, default: int) -> int:
    return int(os.getenv(name, default))


def _default_db_url() -> str:
    # Fuera de Docker (scripts de evaluation/) se prefiere la URL que apunta a localhost.
    if not Path("/.dockerenv").exists() and os.getenv("DATABASE_URL_HOST"):
        return os.environ["DATABASE_URL_HOST"]
    return os.getenv("DATABASE_URL", "postgresql+psycopg://rag:rag@localhost:5432/ragdb")


@dataclass(frozen=True)
class Settings:
    database_url: str = field(default_factory=_default_db_url)
    redis_url: str = field(default_factory=lambda: os.getenv("REDIS_URL", "redis://localhost:6379/0"))
    queue_name: str = field(default_factory=lambda: os.getenv("QUEUE_NAME", "ingest"))
    upload_dir: Path = field(default_factory=lambda: Path(os.getenv("UPLOAD_DIR", "data/uploads")))

    custom_model_id: str = field(default_factory=lambda: os.getenv("CUSTOM_MODEL_ID", ""))
    custom_model_dim: int = field(default_factory=lambda: _int("CUSTOM_MODEL_DIM", 384))
    symmetric_model_id: str = field(default_factory=lambda: os.getenv(
        "SYMMETRIC_MODEL_ID", "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"))
    symmetric_model_dim: int = field(default_factory=lambda: _int("SYMMETRIC_MODEL_DIM", 384))
    e5_model_id: str = field(default_factory=lambda: os.getenv("E5_MODEL_ID", "intfloat/multilingual-e5-base"))
    e5_model_dim: int = field(default_factory=lambda: _int("E5_MODEL_DIM", 768))
    max_seq_length: int = field(default_factory=lambda: _int("MAX_SEQ_LENGTH", 256))
    embed_batch_size: int = field(default_factory=lambda: _int("EMBED_BATCH_SIZE", 32))

    chunk_size_words: int = field(default_factory=lambda: _int("CHUNK_SIZE_WORDS", 120))
    chunk_overlap_words: int = field(default_factory=lambda: _int("CHUNK_OVERLAP_WORDS", 30))

    openai_base_url: str = field(default_factory=lambda: os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1"))
    openai_api_key: str = field(default_factory=lambda: os.getenv("OPENAI_API_KEY", ""))
    llm_model: str = field(default_factory=lambda: os.getenv("LLM_MODEL", "gpt-4o-mini"))
    inference_provider: str = field(default_factory=lambda: os.getenv("INFERENCE_PROVIDER", "OpenAI"))
    agent_search_model: str = field(default_factory=lambda: os.getenv("AGENT_SEARCH_MODEL", "e5"))


settings = Settings()
