"""RAG orchestration.

The single seam between the API layer and everything underneath it. Routes stay
thin (parse, validate, delegate, serialise) and the pipeline itself is testable
without HTTP.
"""

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from typing import Any

from app.config import settings
from app.core.chunking import TextChunker
from app.core.embeddings import EmbeddingService, get_embedding_service
from app.core.entities import build_entity_card
from app.core.retrieval import HybridRetriever
from app.core.vector_store import MilvusStore, get_vector_store
from app.extractors import SourceType, get_extractor
from app.llm import BaseLLMProvider, get_llm_provider
from app.utils.exceptions import ValidationError
from app.utils.logging import get_logger

logger = get_logger(__name__)


@dataclass(slots=True)
class LoadResult:
    """Outcome of ingesting one source."""

    doc_id: str
    source: str
    source_type: SourceType
    chunks_created: int
    characters_extracted: int
    elapsed_ms: int
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class QueryResult:
    """Outcome of answering one question."""

    query: str
    answer: str
    sources: list[dict[str, Any]]
    model: str
    provider: str
    elapsed_ms: int
    usage: dict[str, Any] | None = None


class RAGService:
    """Ingests sources into Milvus and answers questions grounded in them.

    Dependencies are injected so tests can substitute a temp Milvus database and
    a stub LLM without patching module globals.
    """

    def __init__(
        self,
        vector_store: MilvusStore | None = None,
        embedding_service: EmbeddingService | None = None,
        llm_provider: BaseLLMProvider | None = None,
        chunker: TextChunker | None = None,
    ) -> None:
        self._vector_store = vector_store
        self._embedding_service = embedding_service
        self._llm_provider = llm_provider
        self.chunker = chunker or TextChunker()
        self._retriever: HybridRetriever | None = None

    # Resolved lazily so constructing the service never loads a model or opens
    # a database connection — important for fast test collection and startup.
    @property
    def vector_store(self) -> MilvusStore:
        if self._vector_store is None:
            self._vector_store = get_vector_store()
        return self._vector_store

    @property
    def embedding_service(self) -> EmbeddingService:
        if self._embedding_service is None:
            self._embedding_service = get_embedding_service()
        return self._embedding_service

    @property
    def llm_provider(self) -> BaseLLMProvider:
        if self._llm_provider is None:
            self._llm_provider = get_llm_provider()
        return self._llm_provider

    @property
    def retriever(self) -> HybridRetriever:
        if self._retriever is None:
            self._retriever = HybridRetriever(self.vector_store, self.embedding_service)
        return self._retriever

    # -- ingestion ------------------------------------------------------------

    def load(
        self,
        source: Any,
        source_type: SourceType,
        filename: str | None = None,
    ) -> LoadResult:
        """Extract -> chunk -> embed -> store, for one source.

        Returns:
            LoadResult with the generated `doc_id`, usable to scope later
            queries or to delete this source's chunks.
        """
        started = time.perf_counter()

        extractor = get_extractor(source_type)
        document = extractor.extract(source, filename=filename)

        chunks = self.chunker.chunk(
            document.text,
            metadata={"source_metadata": self._compact(document.metadata)},
        )
        if not chunks:
            raise ValidationError(
                "Extracted text produced no usable chunks.",
                detail=(
                    f"{document.character_count} characters were extracted from "
                    f"{document.source!r}, but all resulting chunks fell below "
                    f"MIN_CHUNK_SIZE ({settings.min_chunk_size})."
                ),
            )

        texts = [chunk.text for chunk in chunks]
        metadatas = [chunk.metadata for chunk in chunks]

        # One extra chunk naming the contact details found anywhere in the
        # document. Without it, values written as bare literals — a phone
        # number, an email — are unreachable by a question that calls them by
        # name. See `app.core.entities` for the measurements behind this.
        card = (
            build_entity_card(document.text, document.source)
            if settings.entity_card
            else None
        )
        if card:
            texts.append(card)
            metadatas.append(
                {
                    "source_metadata": self._compact(document.metadata),
                    "synthetic": "entity_card",
                    "chunk_characters": len(card),
                }
            )

        embeddings = self.embedding_service.embed_texts(texts)

        doc_id = uuid.uuid4().hex[:_DOC_ID_LENGTH]
        records = [
            {
                "doc_id": doc_id,
                "text": text,
                "source": document.source[:_SOURCE_LIMIT],
                "source_type": document.source_type,
                "chunk_index": index,
                "metadata": metadata,
                "embedding": embedding,
            }
            for index, (text, metadata, embedding) in enumerate(
                zip(texts, metadatas, embeddings, strict=True)
            )
        ]

        self.vector_store.insert(records)

        elapsed_ms = int((time.perf_counter() - started) * 1000)
        logger.info(
            "Loaded source",
            extra={
                "doc_id": doc_id,
                "source": document.source,
                "source_type": document.source_type,
                "chunks": len(records),
                "entity_card": bool(card),
                "characters": document.character_count,
                "elapsed_ms": elapsed_ms,
            },
        )

        return LoadResult(
            doc_id=doc_id,
            source=document.source,
            source_type=document.source_type,
            chunks_created=len(records),
            characters_extracted=document.character_count,
            elapsed_ms=elapsed_ms,
            metadata=self._compact(document.metadata),
        )

    # -- retrieval + generation ----------------------------------------------

    def query(
        self,
        question: str,
        top_k: int | None = None,
        doc_ids: list[str] | None = None,
        temperature: float | None = None,
    ) -> QueryResult:
        """Retrieve relevant chunks and generate a grounded answer."""
        started = time.perf_counter()

        question = (question or "").strip()
        if not question:
            raise ValidationError("Query must not be empty.")

        resolved_k = self._resolve_top_k(top_k)
        hits = self.retriever.retrieve(question, top_k=resolved_k, doc_ids=doc_ids)

        if not hits:
            # An honest "nothing indexed matches" beats an ungrounded guess.
            return QueryResult(
                query=question,
                answer=(
                    "I could not find anything relevant in the loaded documents to answer "
                    "that. Load a source with /load first, or try rephrasing the question."
                ),
                sources=[],
                model=self.llm_provider.model_name,
                provider=self.llm_provider.provider_name,
                elapsed_ms=int((time.perf_counter() - started) * 1000),
            )

        response = self.llm_provider.generate(
            question=question,
            context_passages=[hit["text"] for hit in hits],
            temperature=temperature,
        )

        elapsed_ms = int((time.perf_counter() - started) * 1000)
        logger.info(
            "Answered query",
            extra={
                "question_characters": len(question),
                "top_k": resolved_k,
                "sources": len(hits),
                "provider": response.provider,
                "elapsed_ms": elapsed_ms,
            },
        )

        return QueryResult(
            query=question,
            answer=response.text,
            sources=hits,
            model=response.model,
            provider=response.provider,
            elapsed_ms=elapsed_ms,
            usage=response.usage,
        )

    # -- management -----------------------------------------------------------

    def delete_document(self, doc_id: str) -> int:
        return self.vector_store.delete_document(doc_id)

    def clear_all(self) -> None:
        self.vector_store.drop_collection()

    def stats(self) -> dict[str, Any]:
        return self.vector_store.stats()

    def list_documents(self) -> list[dict[str, Any]]:
        return self.vector_store.list_documents()

    def health(self) -> dict[str, Any]:
        """Aggregate health across all three subsystems. Never raises."""
        try:
            llm = self.llm_provider.health()
        except Exception as exc:
            llm = {"provider": settings.llm_provider, "configured": False, "error": str(exc)}

        milvus = self.vector_store.health()
        missing = settings.missing_credential()

        return {
            "status": "ok" if milvus.get("connected") and not missing else "degraded",
            "milvus": milvus,
            "embedding": self.embedding_service.health(),
            "llm": llm,
            "missing_credential": missing,
        }

    # -- internals ------------------------------------------------------------

    @staticmethod
    def _resolve_top_k(top_k: int | None) -> int:
        if top_k is None:
            return settings.default_top_k
        if top_k < 1:
            raise ValidationError(
                "top_k must be at least 1.", detail=f"Received top_k={top_k}."
            )
        if top_k > settings.max_top_k:
            raise ValidationError(
                f"top_k must not exceed {settings.max_top_k}.",
                detail=f"Received top_k={top_k}. Raise MAX_TOP_K to allow more.",
            )
        return top_k

    @staticmethod
    def _compact(metadata: dict[str, Any]) -> dict[str, Any]:
        """Drop empty values so stored JSON stays small and readable."""
        return {k: v for k, v in metadata.items() if v not in (None, "", [], {})}


# Must match the doc_id VARCHAR width in the Milvus schema.
_DOC_ID_LENGTH = 32
_SOURCE_LIMIT = 2048

_service: RAGService | None = None


def get_rag_service() -> RAGService:
    """Return the process-wide RAG service singleton (FastAPI dependency)."""
    global _service
    if _service is None:
        _service = RAGService()
    return _service


def reset_rag_service() -> None:
    """Drop the cached singleton. Used by tests."""
    global _service
    _service = None
