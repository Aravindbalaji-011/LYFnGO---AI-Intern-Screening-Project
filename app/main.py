"""FastAPI application entry point.

Run with:
    uvicorn app.main:app --reload
"""

from __future__ import annotations

import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from app import __version__
from app.api.routes import router
from app.config import settings
from app.core.embeddings import get_embedding_service
from app.core.vector_store import get_vector_store
from app.llm import get_llm_provider
from app.utils.exceptions import RAGError
from app.utils.logging import configure_logging, get_logger

configure_logging(settings.log_level)
logger = get_logger(__name__)

DESCRIPTION = """
A retrieval-augmented generation service over **multiple source types**.

**Pipeline:** extract → chunk → embed → store in Milvus → retrieve → generate.

| Step | Implementation |
|------|----------------|
| Extraction | BeautifulSoup (URLs), Tesseract OCR (images), pdfplumber (PDFs) |
| Embeddings | Sentence Transformers (`all-MiniLM-L6-v2`, 384-dim) |
| Vector DB | Milvus (embedded Milvus Lite, or a Milvus server) |
| Generation | NVIDIA NIM, OpenAI GPT, or local Hugging Face Transformers |

**Getting started:** `POST /load` a source, then `POST /query` to ask about it.

Set `LLM_PROVIDER=huggingface` to run with no API key at all.
"""


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    """Warm up on boot so the first user request is not the slow one.

    The embedding model takes seconds to load; doing it here rather than lazily
    keeps p99 latency off the critical path. Failures are logged, not fatal, so
    the service can still serve /health and report what is broken.

    **Order matters.** Hugging Face model loading forks worker processes, and
    forking a process that already holds live gRPC connections (which the
    Milvus client does) crashes the interpreter outright. So every model is
    warmed *before* Milvus is touched.
    """
    logger.info(
        "Starting RAG pipeline",
        extra={
            "version": __version__,
            "llm_provider": settings.llm_provider,
            "model": settings.active_model_name(),
            "milvus_uri": settings.resolved_milvus_uri,
        },
    )

    if missing := settings.missing_credential():
        logger.warning(
            "LLM credential missing — /query will fail until it is set",
            extra={
                "missing": missing,
                "hint": "Set LLM_PROVIDER=huggingface to run locally with no key.",
            },
        )

    # 1. Embedding model (torch) — must precede any gRPC connection.
    try:
        get_embedding_service().load()
    except Exception as exc:
        logger.error("Embedding model warm-up failed", extra={"error": str(exc)})

    # 2. Local LLM, if one is configured. Hosted providers are HTTP-only and
    #    need no warm-up, so this is skipped for them.
    provider = get_llm_provider()
    if hasattr(provider, "load"):
        try:
            provider.load()
        except Exception as exc:
            logger.error("Local LLM warm-up failed", extra={"error": str(exc)})

    # 3. Milvus last, so nothing forks after its gRPC channel is open.
    try:
        get_vector_store().ensure_collection()
    except Exception as exc:
        logger.error("Milvus initialisation failed", extra={"error": str(exc)})

    yield

    logger.info("Shutting down RAG pipeline")


app = FastAPI(
    title="Multi-Source RAG Pipeline",
    description=DESCRIPTION,
    version=__version__,
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origin_list,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def log_requests(request: Request, call_next):
    """Log every request with its latency, and stamp the duration on the response."""
    started = time.perf_counter()
    response = await call_next(request)
    elapsed_ms = round((time.perf_counter() - started) * 1000, 2)

    logger.info(
        "Request handled",
        extra={
            "method": request.method,
            "path": request.url.path,
            "status": response.status_code,
            "duration_ms": elapsed_ms,
        },
    )
    response.headers["X-Process-Time-Ms"] = str(elapsed_ms)
    return response


# --- Error handling ----------------------------------------------------------
# Every failure leaves through here, so clients get one predictable shape:
#   {"error": ..., "detail": ..., "type": ...}


@app.exception_handler(RAGError)
async def handle_rag_error(_: Request, exc: RAGError) -> JSONResponse:
    logger.warning(
        "Request failed",
        extra={
            "error_type": exc.error_type,
            "error_message": exc.message,
            "error_detail": exc.detail,
        },
    )
    return JSONResponse(status_code=exc.status_code, content=exc.to_dict())


@app.exception_handler(RequestValidationError)
async def handle_validation_error(_: Request, exc: RequestValidationError) -> JSONResponse:
    problems = [
        f"{'.'.join(str(p) for p in err['loc'][1:]) or 'body'}: {err['msg']}"
        for err in exc.errors()
    ]
    return JSONResponse(
        status_code=422,
        content={
            "error": "Request validation failed.",
            "detail": "; ".join(problems),
            "type": "request_validation_error",
        },
    )


@app.exception_handler(StarletteHTTPException)
async def handle_http_exception(_: Request, exc: StarletteHTTPException) -> JSONResponse:
    return JSONResponse(
        status_code=exc.status_code,
        content={
            "error": str(exc.detail),
            "detail": None,
            "type": "http_error",
        },
    )


@app.exception_handler(Exception)
async def handle_unexpected_error(request: Request, exc: Exception) -> JSONResponse:
    # Log the stack trace but never leak internals to the client.
    logger.exception(
        "Unhandled exception",
        extra={"path": request.url.path, "error_type": type(exc).__name__},
    )
    return JSONResponse(
        status_code=500,
        content={
            "error": "An unexpected internal error occurred.",
            "detail": "Check the server logs for the stack trace.",
            "type": "internal_error",
        },
    )


app.include_router(router)


@app.get("/", include_in_schema=False)
async def root() -> dict[str, str]:
    return {
        "name": "Multi-Source RAG Pipeline",
        "version": __version__,
        "docs": "/docs",
        "health": "/health",
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "app.main:app",
        host=settings.api_host,
        port=settings.api_port,
        reload=True,
    )
