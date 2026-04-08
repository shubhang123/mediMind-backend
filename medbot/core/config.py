"""
Centralized configuration — loaded from .env at the project root.

Every tunable (ports, API keys, model names, chunk sizes, scoring weights)
lives here so you only ever edit **.env** to change behaviour.
"""

import os
from pathlib import Path
from dataclasses import dataclass, field

from dotenv import load_dotenv

# Load .env from the project root (two levels up from this file)
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(_PROJECT_ROOT / ".env")


def _env(key: str, default: str = "") -> str:
    return os.getenv(key, default)


def _env_int(key: str, default: int = 0) -> int:
    return int(os.getenv(key, str(default)))


def _env_float(key: str, default: float = 0.0) -> float:
    return float(os.getenv(key, str(default)))


@dataclass(frozen=True)
class Settings:
    """Immutable application settings — one source of truth."""

    # ── API Keys ─────────────────────────────────────────────────
    GROQ_API_KEY: str = field(default_factory=lambda: _env("GROQ_API_KEY"))

    # ── Server ───────────────────────────────────────────────────
    HOST: str = field(default_factory=lambda: _env("HOST", "0.0.0.0"))
    PORT: int = field(default_factory=lambda: _env_int("PORT", 8000))

    # ── Paths ────────────────────────────────────────────────────
    STORAGE_PATH: str = field(default_factory=lambda: _env("STORAGE_PATH", "./medical_rag_storage"))
    SOURCES_PATH: str = field(default_factory=lambda: _env("SOURCES_PATH", "./sources"))

    # ── Embedding Model ──────────────────────────────────────────
    EMBEDDING_MODEL: str = field(
        default_factory=lambda: _env(
            "EMBEDDING_MODEL",
            "microsoft/BiomedNLP-PubMedBERT-base-uncased-abstract-fulltext",
        )
    )

    # ── SpaCy / Medical NLP ──────────────────────────────────────
    SPACY_MODEL: str = field(default_factory=lambda: _env("SPACY_MODEL", "en_core_sci_md"))

    # ── Text Chunking ────────────────────────────────────────────
    CHUNK_SIZE: int = field(default_factory=lambda: _env_int("CHUNK_SIZE", 512))
    CHUNK_OVERLAP: int = field(default_factory=lambda: _env_int("CHUNK_OVERLAP", 128))

    # ── LLM ──────────────────────────────────────────────────────
    LLM_MODEL: str = field(default_factory=lambda: _env("LLM_MODEL", "llama-3.3-70b-versatile"))
    LLM_MAX_TOKENS: int = field(default_factory=lambda: _env_int("LLM_MAX_TOKENS", 1024))
    LLM_TEMPERATURE: float = field(default_factory=lambda: _env_float("LLM_TEMPERATURE", 0.1))
    LLM_PROMPT_MAX_CHARS: int = field(default_factory=lambda: _env_int("LLM_PROMPT_MAX_CHARS", 24000))

    # ── Search Scoring Weights ───────────────────────────────────
    ENTITY_OVERLAP_WEIGHT: float = field(default_factory=lambda: _env_float("ENTITY_OVERLAP_WEIGHT", 0.3))
    GRAPH_BONUS_WEIGHT: float = field(default_factory=lambda: _env_float("GRAPH_BONUS_WEIGHT", 0.5))
    SIMILARITY_THRESHOLD: float = field(default_factory=lambda: _env_float("SIMILARITY_THRESHOLD", 0.3))

    # ── Hybrid Search / Reranking ────────────────────────────────
    RRF_K: int = field(default_factory=lambda: _env_int("RRF_K", 60))
    VECTOR_WEIGHT: float = field(default_factory=lambda: _env_float("VECTOR_WEIGHT", 0.4))
    BM25_WEIGHT: float = field(default_factory=lambda: _env_float("BM25_WEIGHT", 0.3))
    CROSS_ENCODER_MODEL: str = field(
        default_factory=lambda: _env(
            "CROSS_ENCODER_MODEL",
            "cross-encoder/ms-marco-MiniLM-L-6-v2",
        )
    )
    RERANKER_TOP_N: int = field(default_factory=lambda: _env_int("RERANKER_TOP_N", 10))

    # ── Graph Scoring ────────────────────────────────────────────
    HUB_DEGREE_THRESHOLD: int = field(default_factory=lambda: _env_int("HUB_DEGREE_THRESHOLD", 5000))

    # ── Memgraph ─────────────────────────────────────────────────
    MEMGRAPH_HOST: str = field(default_factory=lambda: _env("MEMGRAPH_HOST", "127.0.0.1"))
    MEMGRAPH_PORT: int = field(default_factory=lambda: _env_int("MEMGRAPH_PORT", 7687))
    MEMGRAPH_USER: str = field(default_factory=lambda: _env("MEMGRAPH_USER", ""))
    MEMGRAPH_PASSWORD: str = field(default_factory=lambda: _env("MEMGRAPH_PASSWORD", ""))


# Singleton — import this everywhere:  from medbot.core.config import settings
settings = Settings()
