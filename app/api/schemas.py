"""Request and response models.

Pydantic owns input validation and the OpenAPI contract, so `/docs` is accurate
by construction and malformed requests are rejected before reaching any
business logic.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from app.config import settings

SourceTypeLiteral = Literal["url", "image", "pdf", "text"]


# --- /load -------------------------------------------------------------------


class LoadResponse(BaseModel):
    """Result of ingesting one source."""

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "doc_id": "3f2a9c1e8b7d4a6f9e0c1b2a3d4e5f60",
                "source": "https://en.wikipedia.org/wiki/Retrieval-augmented_generation",
                "source_type": "url",
                "chunks_created": 14,
                "characters_extracted": 9821,
                "elapsed_ms": 1832,
                "metadata": {"title": "Retrieval-augmented generation - Wikipedia"},
            }
        }
    )

    doc_id: str = Field(description="Identifier for this source; use it to scope or delete it.")
    source: str = Field(description="Resolved URL or filename the text came from.")
    source_type: SourceTypeLiteral
    chunks_created: int = Field(ge=0, description="Number of embedded chunks stored in Milvus.")
    characters_extracted: int = Field(ge=0, description="Characters of text extracted.")
    elapsed_ms: int = Field(ge=0)
    metadata: dict[str, Any] = Field(default_factory=dict)


# --- /query ------------------------------------------------------------------


class QueryRequest(BaseModel):
    """A question to answer over the loaded documents."""

    model_config = ConfigDict(
        json_schema_extra={
            "example": {"query": "What problem does RAG solve?", "top_k": 5}
        }
    )

    query: str = Field(
        min_length=1,
        max_length=2000,
        description="The natural-language question.",
    )
    top_k: int | None = Field(
        default=None,
        ge=1,
        le=settings.max_top_k,
        description=f"Chunks to retrieve (default {settings.default_top_k}).",
    )
    doc_ids: list[str] | None = Field(
        default=None,
        max_length=50,
        description="Restrict retrieval to these doc_ids. Omit to search everything.",
    )
    temperature: float | None = Field(
        default=None, ge=0.0, le=2.0, description="Override the configured temperature."
    )


class SourceChunk(BaseModel):
    """One retrieved chunk, returned so answers are auditable."""

    text: str
    score: float = Field(description="Cosine similarity; higher is more relevant.")
    source: str
    source_type: str
    doc_id: str
    chunk_index: int
    metadata: dict[str, Any] = Field(default_factory=dict)


class QueryResponse(BaseModel):
    """A generated answer plus the passages it was grounded in."""

    query: str
    answer: str
    sources: list[SourceChunk]
    model: str
    provider: str
    elapsed_ms: int
    usage: dict[str, Any] | None = None


# --- management --------------------------------------------------------------


class DocumentSummary(BaseModel):
    doc_id: str
    source: str
    source_type: str
    chunks: int


class StatsResponse(BaseModel):
    collection: str
    exists: bool
    total_chunks: int
    documents: int
    dimension: int | None = None
    metric_type: str | None = None


class DeleteResponse(BaseModel):
    doc_id: str
    chunks_deleted: int
    message: str


class ClearResponse(BaseModel):
    message: str


class ComponentHealth(BaseModel):
    model_config = ConfigDict(extra="allow")


class HealthResponse(BaseModel):
    """Aggregate readiness across Milvus, the embedder and the LLM provider."""

    status: Literal["ok", "degraded"]
    version: str
    milvus: dict[str, Any]
    embedding: dict[str, Any]
    llm: dict[str, Any]
    missing_credential: str | None = Field(
        default=None,
        description="Name of a required-but-unset env var, if the LLM is unusable.",
    )


class ErrorResponse(BaseModel):
    """Uniform error envelope for every failure this API returns."""

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "error": "No readable text found at the URL.",
                "detail": "The page is likely rendered client-side with JavaScript.",
                "type": "extraction_error",
            }
        }
    )

    error: str
    detail: str | None = None
    type: str
