"""API routes.

Handlers stay thin: validate the request shape, delegate to `RAGService`, and
serialise the result. Domain errors propagate as exceptions and are converted to
HTTP responses centrally in `app.main`.
"""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, File, Form, UploadFile

from app import __version__
from app.api.schemas import (
    ClearResponse,
    DeleteResponse,
    DocumentSummary,
    ErrorResponse,
    HealthResponse,
    LoadResponse,
    QueryRequest,
    QueryResponse,
    StatsResponse,
)
from app.config import settings
from app.core.rag import RAGService, get_rag_service
from app.extractors import SUPPORTED_FILE_EXTENSIONS, detect_source_type
from app.utils.exceptions import PayloadTooLargeError, ValidationError
from app.utils.logging import get_logger

logger = get_logger(__name__)

router = APIRouter()

ServiceDep = Annotated[RAGService, Depends(get_rag_service)]

_ERROR_RESPONSES: dict[int | str, dict[str, type[ErrorResponse]]] = {
    400: {"model": ErrorResponse},
    413: {"model": ErrorResponse},
    415: {"model": ErrorResponse},
    422: {"model": ErrorResponse},
    502: {"model": ErrorResponse},
    503: {"model": ErrorResponse},
}


@router.post(
    "/load",
    response_model=LoadResponse,
    responses=_ERROR_RESPONSES,
    summary="Load a URL, image, file, or raw text into the vector database",
)
async def load(
    service: ServiceDep,
    url: Annotated[str | None, Form(description="Web page URL to scrape.")] = None,
    text: Annotated[str | None, Form(description="Raw text to index directly.")] = None,
    file: Annotated[
        UploadFile | None,
        File(
            description=(
                "PDF, image, or text file. Supported: "
                + ", ".join(sorted(SUPPORTED_FILE_EXTENSIONS))
            )
        ),
    ] = None,
) -> LoadResponse:
    """Extract text from one source, embed it, and store it in Milvus.

    Send **exactly one** of `url`, `file`, or `text` as multipart form data.
    """
    provided = {
        "url": bool(url and url.strip()),
        "file": file is not None and bool(file.filename),
        "text": bool(text and text.strip()),
    }
    supplied = [name for name, present in provided.items() if present]

    if not supplied:
        raise ValidationError(
            "No source provided.",
            detail=(
                "Send exactly one of `url`, `file`, or `text` as multipart/form-data. "
                "See GET /docs for an interactive form."
            ),
        )
    if len(supplied) > 1:
        raise ValidationError(
            "More than one source provided.",
            detail=f"Received {', '.join(supplied)}. Send exactly one per request.",
        )

    kind = supplied[0]

    if kind == "url":
        result = service.load(source=url.strip(), source_type="url")  # type: ignore[union-attr]
    elif kind == "text":
        result = service.load(source=text, source_type="text", filename="pasted_text")  # type: ignore[arg-type]
    else:
        assert file is not None and file.filename is not None
        source_type = detect_source_type(file.filename)
        contents = await file.read()

        if not contents:
            raise ValidationError(
                "Uploaded file is empty.", detail=f"{file.filename!r} contained 0 bytes."
            )
        if len(contents) > settings.max_upload_bytes:
            raise PayloadTooLargeError(
                "Uploaded file is too large.",
                detail=(
                    f"{file.filename!r} is {len(contents) / 1024 / 1024:.1f} MB; the limit is "
                    f"{settings.max_upload_mb} MB. Raise MAX_UPLOAD_MB to allow more."
                ),
            )

        result = service.load(
            source=contents, source_type=source_type, filename=file.filename
        )

    return LoadResponse(
        doc_id=result.doc_id,
        source=result.source,
        source_type=result.source_type,
        chunks_created=result.chunks_created,
        characters_extracted=result.characters_extracted,
        elapsed_ms=result.elapsed_ms,
        metadata=result.metadata,
    )


@router.post(
    "/query",
    response_model=QueryResponse,
    responses=_ERROR_RESPONSES,
    summary="Ask a question over the loaded documents",
)
async def query(request: QueryRequest, service: ServiceDep) -> QueryResponse:
    """Retrieve the most relevant chunks and generate a grounded answer."""
    result = service.query(
        question=request.query,
        top_k=request.top_k,
        doc_ids=request.doc_ids,
        temperature=request.temperature,
    )
    return QueryResponse(
        query=result.query,
        answer=result.answer,
        sources=result.sources,  # type: ignore[arg-type]
        model=result.model,
        provider=result.provider,
        elapsed_ms=result.elapsed_ms,
        usage=result.usage,
    )


@router.get("/health", response_model=HealthResponse, summary="Service readiness")
async def health(service: ServiceDep) -> HealthResponse:
    """Report the status of Milvus, the embedding model, and the LLM provider."""
    report = service.health()
    return HealthResponse(version=__version__, **report)


@router.get("/stats", response_model=StatsResponse, summary="Vector collection statistics")
async def stats(service: ServiceDep) -> StatsResponse:
    return StatsResponse(**service.stats())


@router.get(
    "/documents",
    response_model=list[DocumentSummary],
    summary="List loaded documents",
)
async def list_documents(service: ServiceDep) -> list[DocumentSummary]:
    return [DocumentSummary(**doc) for doc in service.list_documents()]


@router.delete(
    "/documents/{doc_id}",
    response_model=DeleteResponse,
    responses=_ERROR_RESPONSES,
    summary="Delete one document's chunks",
)
async def delete_document(doc_id: str, service: ServiceDep) -> DeleteResponse:
    deleted = service.delete_document(doc_id)
    return DeleteResponse(
        doc_id=doc_id,
        chunks_deleted=deleted,
        message=(
            f"Deleted {deleted} chunk(s)."
            if deleted
            else "No chunks matched that doc_id; nothing was deleted."
        ),
    )


@router.delete("/documents", response_model=ClearResponse, summary="Delete everything")
async def clear_all(service: ServiceDep) -> ClearResponse:
    """Drop the whole collection. It is recreated on the next /load."""
    service.clear_all()
    return ClearResponse(message="Collection cleared. It will be recreated on the next load.")
