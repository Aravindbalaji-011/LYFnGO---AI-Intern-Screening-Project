"""Application configuration.

All settings are read from environment variables (or a local `.env` file) and
validated once at import time, so a misconfigured deployment fails fast at
startup rather than on the first request.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent.parent

LLMProviderName = Literal["nvidia_nim", "openai", "huggingface"]


class Settings(BaseSettings):
    """Typed application settings, sourced from the environment."""

    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # --- Generative AI provider ---------------------------------------------
    llm_provider: LLMProviderName = "nvidia_nim"

    nvidia_api_key: str = ""
    nvidia_model: str = "meta/llama-3.1-8b-instruct"
    nvidia_base_url: str = "https://integrate.api.nvidia.com/v1"

    openai_api_key: str = ""
    openai_model: str = "gpt-4o-mini"

    huggingface_model: str = "Qwen/Qwen2.5-0.5B-Instruct"

    llm_temperature: float = Field(default=0.2, ge=0.0, le=2.0)
    llm_max_tokens: int = Field(default=512, gt=0, le=8192)
    llm_timeout_seconds: int = Field(default=60, gt=0)

    # --- Embeddings ----------------------------------------------------------
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    embedding_dimension: int = Field(default=384, gt=0)
    embedding_batch_size: int = Field(default=32, gt=0)

    # --- Milvus --------------------------------------------------------------
    # NOTE: deliberately *not* named MILVUS_URI. pymilvus reads that exact
    # variable from the OS environment at import time and rejects anything that
    # is not an http(s) URL — so exporting MILVUS_URI=./data/milvus.db would
    # break `import pymilvus` before this application ever runs.
    milvus_uri: str = Field(default="./data/milvus.db", validation_alias="MILVUS_DB_URI")
    milvus_token: str = Field(default="", validation_alias="MILVUS_DB_TOKEN")
    milvus_collection: str = "documents"

    # --- Chunking ------------------------------------------------------------
    chunk_size: int = Field(default=800, gt=0)
    chunk_overlap: int = Field(default=150, ge=0)
    min_chunk_size: int = Field(default=50, ge=0)

    # --- Retrieval -----------------------------------------------------------
    default_top_k: int = Field(default=5, gt=0)
    max_top_k: int = Field(default=20, gt=0)

    # Both score floors default to OFF. They were 0.15 and 0.6, which silently
    # broke any question whose answer is a literal rather than a paraphrase: a
    # resume's contact line scores ~0.01 against "What is the phone number?",
    # so every chunk fell below the floor, retrieval returned nothing, and the
    # user was told the document contained no number. Filtering is now the
    # fused ranking's job, and grounding is the system prompt's. Raise these
    # only if a specific corpus needs a hard relevance gate.
    similarity_threshold: float = Field(default=0.0, ge=0.0, le=1.0)
    # Fraction of the best hit's score a chunk must reach to be kept. Guards
    # against weak matches riding along on a permissive absolute threshold.
    relative_score_floor: float = Field(default=0.0, ge=0.0, le=1.0)

    # --- Hybrid retrieval ----------------------------------------------------
    # Fuse dense vector search with a BM25 keyword index. Set false to fall
    # back to dense-only retrieval.
    hybrid_retrieval: bool = True
    # Candidates drawn from each leg before fusion. Larger widens recall at the
    # cost of a bigger BM25 scan; it does not change how many chunks the LLM sees.
    retrieval_candidates: int = Field(default=30, gt=0)
    # RRF damping constant. Higher flattens the advantage of top ranks.
    rrf_k: int = Field(default=60, gt=0)
    # Ceiling on chunks held in the in-memory lexical index.
    lexical_index_limit: int = Field(default=20_000, gt=0)
    # Store one extra synthetic chunk per source, labelling the contact details
    # and links found in it, so questions about them retrieve.
    entity_card: bool = True

    # --- Ingestion limits ----------------------------------------------------
    max_upload_mb: int = Field(default=20, gt=0)
    url_fetch_timeout: int = Field(default=20, gt=0)
    max_text_length: int = Field(default=1_000_000, gt=0)

    # --- App -----------------------------------------------------------------
    api_host: str = "0.0.0.0"
    api_port: int = 8000
    api_url: str = "http://localhost:8000"
    log_level: str = "INFO"
    cors_origins: str = "*"

    # --- OCR -----------------------------------------------------------------
    tesseract_cmd: str = ""
    ocr_language: str = "eng"

    @field_validator("chunk_overlap")
    @classmethod
    def _overlap_must_be_smaller_than_chunk(cls, v: int, info) -> int:
        chunk_size = info.data.get("chunk_size")
        if chunk_size is not None and v >= chunk_size:
            raise ValueError(
                f"chunk_overlap ({v}) must be smaller than chunk_size ({chunk_size}); "
                "otherwise chunking cannot make forward progress."
            )
        return v

    @field_validator("log_level")
    @classmethod
    def _normalise_log_level(cls, v: str) -> str:
        level = v.upper()
        valid = {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}
        if level not in valid:
            raise ValueError(f"log_level must be one of {sorted(valid)}, got {v!r}")
        return level

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_mb * 1024 * 1024

    @property
    def cors_origin_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]

    @property
    def is_milvus_lite(self) -> bool:
        """True when MILVUS_URI points at a local file rather than a server."""
        return not self.milvus_uri.startswith(("http://", "https://"))

    @property
    def resolved_milvus_uri(self) -> str:
        """Absolute path for Milvus Lite, so the DB location is CWD-independent."""
        if not self.is_milvus_lite:
            return self.milvus_uri
        path = Path(self.milvus_uri)
        if not path.is_absolute():
            path = PROJECT_ROOT / path
        path.parent.mkdir(parents=True, exist_ok=True)
        return str(path)

    def active_model_name(self) -> str:
        """The model ID for the currently selected provider."""
        return {
            "nvidia_nim": self.nvidia_model,
            "openai": self.openai_model,
            "huggingface": self.huggingface_model,
        }[self.llm_provider]

    def missing_credential(self) -> str | None:
        """Name of the required-but-empty credential env var, if any.

        `huggingface` runs locally and needs no credential, which is why it is
        the documented zero-setup fallback.
        """
        if self.llm_provider == "nvidia_nim" and not self.nvidia_api_key:
            return "NVIDIA_API_KEY"
        if self.llm_provider == "openai" and not self.openai_api_key:
            return "OPENAI_API_KEY"
        return None


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the process-wide settings singleton."""
    return Settings()


settings = get_settings()
