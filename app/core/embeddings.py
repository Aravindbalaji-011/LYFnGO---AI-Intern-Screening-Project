"""Embedding generation via Sentence Transformers.

The model is loaded once and reused: construction costs seconds and ~90 MB, so
loading per-request would dominate latency. `app.main`'s lifespan hook warms it
at startup, keeping the first user request as fast as the rest.
"""

from __future__ import annotations

import threading
import time
from typing import TYPE_CHECKING

from app.config import settings
from app.utils.exceptions import EmbeddingError
from app.utils.logging import get_logger

if TYPE_CHECKING:
    from sentence_transformers import SentenceTransformer

logger = get_logger(__name__)


class EmbeddingService:
    """Thread-safe, lazily-loaded sentence embedding service."""

    def __init__(self, model_name: str | None = None, dimension: int | None = None) -> None:
        self.model_name = model_name or settings.embedding_model
        self.expected_dimension = dimension or settings.embedding_dimension
        self._model: SentenceTransformer | None = None
        self._lock = threading.Lock()

    # -- lifecycle ------------------------------------------------------------

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    def load(self) -> None:
        """Load the model, verifying its dimension matches the Milvus schema.

        Double-checked locking: concurrent first requests would otherwise each
        load their own copy of the model.
        """
        if self._model is not None:
            return

        with self._lock:
            if self._model is not None:
                return

            started = time.perf_counter()
            try:
                # Imported lazily — `sentence_transformers` pulls in torch, which
                # adds seconds to process startup even when unused (e.g. in tests).
                from sentence_transformers import SentenceTransformer

                model = SentenceTransformer(self.model_name)
            except Exception as exc:
                raise EmbeddingError(
                    "Could not load the embedding model.",
                    detail=(
                        f"{self.model_name!r} failed to load: {type(exc).__name__}: {exc}. "
                        "The first run downloads the model, so check network access."
                    ),
                ) from exc

            # Renamed in sentence-transformers 5.x; support both.
            get_dimension = getattr(
                model, "get_embedding_dimension", None
            ) or model.get_sentence_embedding_dimension
            actual = get_dimension()
            if actual != self.expected_dimension:
                raise EmbeddingError(
                    "Embedding dimension mismatch.",
                    detail=(
                        f"{self.model_name!r} produces {actual}-dim vectors but "
                        f"EMBEDDING_DIMENSION is {self.expected_dimension}. "
                        "Update EMBEDDING_DIMENSION in .env and recreate the collection."
                    ),
                )

            self._model = model
            logger.info(
                "Embedding model loaded",
                extra={
                    "model": self.model_name,
                    "dimension": actual,
                    "load_seconds": round(time.perf_counter() - started, 2),
                },
            )

    # -- encoding -------------------------------------------------------------

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Embed a batch of documents. Vectors are L2-normalised for cosine search."""
        if not texts:
            return []

        self.load()
        assert self._model is not None  # load() raises otherwise

        try:
            vectors = self._model.encode(
                texts,
                batch_size=settings.embedding_batch_size,
                convert_to_numpy=True,
                normalize_embeddings=True,
                show_progress_bar=False,
            )
        except Exception as exc:
            raise EmbeddingError(
                "Failed to generate embeddings.",
                detail=f"Encoding {len(texts)} text(s) raised {type(exc).__name__}: {exc}",
            ) from exc

        return [vector.tolist() for vector in vectors]

    def embed_query(self, text: str) -> list[float]:
        """Embed a single search query."""
        if not text or not text.strip():
            raise EmbeddingError("Cannot embed an empty query.")
        return self.embed_texts([text])[0]

    def health(self) -> dict[str, object]:
        return {
            "model": self.model_name,
            "dimension": self.expected_dimension,
            "loaded": self.is_loaded,
        }


_service: EmbeddingService | None = None
_service_lock = threading.Lock()


def get_embedding_service() -> EmbeddingService:
    """Return the process-wide embedding service singleton."""
    global _service
    if _service is None:
        with _service_lock:
            if _service is None:
                _service = EmbeddingService()
    return _service
