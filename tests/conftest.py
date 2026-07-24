"""Shared test fixtures.

Every fixture keeps the suite hermetic: a throwaway Milvus Lite database per
test, a stub LLM so no API key or network is needed, and generated PDFs/images
so no binary files are committed.
"""

from __future__ import annotations

import contextlib
import io
import os
import tempfile
from collections.abc import Iterator
from pathlib import Path
from typing import Any

# The app's lifespan warm-up touches the configured Milvus database directly,
# so this must be set before `app.config` is imported or a test run would write
# into the repository's ./data directory.
os.environ.setdefault(
    "MILVUS_DB_URI", str(Path(tempfile.gettempdir()) / "rag_pipeline_pytest_warmup.db")
)

import pytest  # noqa: E402

from app.core.vector_store import MilvusStore  # noqa: E402
from app.llm.base import BaseLLMProvider, LLMResponse  # noqa: E402


class StubLLMProvider(BaseLLMProvider):
    """Deterministic provider that echoes how many passages it received.

    Lets the tests assert on retrieval and wiring without paying for, or
    depending on, a real model.
    """

    provider_name = "stub"

    def __init__(self, answer: str | None = None) -> None:
        self._answer = answer
        self.calls: list[dict[str, Any]] = []

    @property
    def model_name(self) -> str:
        return "stub-model"

    def generate(
        self,
        question: str,
        context_passages: list[str],
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> LLMResponse:
        self.calls.append(
            {
                "question": question,
                "passages": context_passages,
                "temperature": temperature,
            }
        )
        answer = self._answer or (
            f"Answer to {question!r} based on {len(context_passages)} passage(s)."
        )
        return LLMResponse(
            text=answer,
            model=self.model_name,
            provider=self.provider_name,
            usage={"total_tokens": 42},
        )

    def health(self) -> dict[str, Any]:
        return {"provider": self.provider_name, "model": self.model_name, "configured": True}


@pytest.fixture
def stub_llm() -> StubLLMProvider:
    return StubLLMProvider()


@pytest.fixture
def temp_store(tmp_path) -> Iterator[MilvusStore]:
    """A Milvus Lite store backed by a database file unique to this test."""
    store = MilvusStore(
        uri=str(tmp_path / "test_milvus.db"),
        token="",
        collection="test_documents",
        dimension=384,
    )
    yield store
    # The test may have dropped it already; teardown must not fail the run.
    with contextlib.suppress(Exception):
        store.drop_collection()


@pytest.fixture
def sample_text() -> str:
    return (
        "Milvus is an open-source vector database built for scalable similarity search. "
        "It stores embeddings and supports approximate nearest neighbour indexes.\n\n"
        "Retrieval-augmented generation combines a retriever with a generative model. "
        "The retriever finds relevant passages and the model conditions its answer on them. "
        "This grounds the output and reduces hallucination.\n\n"
        "Sentence Transformers produce dense vector representations of text. "
        "The all-MiniLM-L6-v2 model outputs 384-dimensional embeddings and is small enough "
        "to run comfortably on a CPU."
    )


@pytest.fixture
def sample_pdf_bytes() -> bytes:
    """A two-page PDF generated at test time, so no binary lives in the repo."""
    reportlab = pytest.importorskip("reportlab", reason="reportlab is a dev dependency")
    from reportlab.lib.pagesizes import letter
    from reportlab.pdfgen import canvas

    assert reportlab  # silence unused-import linters

    buffer = io.BytesIO()
    pdf = canvas.Canvas(buffer, pagesize=letter)

    pdf.drawString(72, 720, "Vector Database Report")
    pdf.drawString(72, 700, "Milvus is an open-source vector database.")
    pdf.drawString(72, 680, "It supports similarity search over dense embeddings.")
    pdf.showPage()

    pdf.drawString(72, 720, "Chapter Two")
    pdf.drawString(72, 700, "Retrieval-augmented generation grounds model output.")
    pdf.showPage()

    pdf.save()
    return buffer.getvalue()


@pytest.fixture
def sample_image_bytes() -> bytes:
    """A PNG containing known, high-contrast text for OCR round-trip tests."""
    from PIL import Image, ImageDraw

    image = Image.new("RGB", (1400, 400), color="white")
    draw = ImageDraw.Draw(image)

    # The default bitmap font is tiny, so the text is drawn large by scaling a
    # small render up — this reliably clears Tesseract's resolution threshold.
    small = Image.new("RGB", (350, 100), color="white")
    ImageDraw.Draw(small).text((10, 40), "MILVUS VECTOR DATABASE", fill="black")
    image.paste(small.resize((1400, 400), Image.LANCZOS), (0, 0))

    assert draw  # keep the reference alive for clarity

    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()
