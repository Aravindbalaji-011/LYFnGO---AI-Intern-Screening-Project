"""Domain exceptions.

Each error carries the HTTP status the API should return, so route handlers
never have to translate between layers — the exception handler in
`app.main` does it once, uniformly.
"""

from __future__ import annotations


class RAGError(Exception):
    """Base class for every error this application raises deliberately."""

    status_code: int = 500
    error_type: str = "internal_error"

    def __init__(self, message: str, detail: str | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.detail = detail

    def to_dict(self) -> dict[str, str | None]:
        return {"error": self.message, "detail": self.detail, "type": self.error_type}


class ValidationError(RAGError):
    """Caller supplied input the API cannot act on."""

    status_code = 400
    error_type = "validation_error"


class PayloadTooLargeError(RAGError):
    """Upload exceeded the configured size limit."""

    status_code = 413
    error_type = "payload_too_large"


class ExtractionError(RAGError):
    """A source could not be fetched, parsed, or yielded no usable text."""

    status_code = 422
    error_type = "extraction_error"


class UnsupportedSourceError(RAGError):
    """The file type or source kind has no registered extractor."""

    status_code = 415
    error_type = "unsupported_source"


class VectorStoreError(RAGError):
    """Milvus was unreachable or rejected an operation."""

    status_code = 503
    error_type = "vector_store_error"


class EmbeddingError(RAGError):
    """The embedding model failed to load or encode."""

    status_code = 503
    error_type = "embedding_error"


class LLMError(RAGError):
    """The generative AI provider failed or is not configured."""

    status_code = 502
    error_type = "llm_error"


class DocumentNotFoundError(RAGError):
    """No stored document matches the supplied identifier."""

    status_code = 404
    error_type = "not_found"
