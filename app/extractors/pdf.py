"""PDF extractor — page-aware text extraction with pdfplumber."""

from __future__ import annotations

import io
import re
from pathlib import Path
from typing import Any

import pdfplumber

from app.extractors.base import BaseExtractor, ExtractedDocument
from app.utils.exceptions import ExtractionError
from app.utils.logging import get_logger

logger = get_logger(__name__)

SUPPORTED_EXTENSIONS = frozenset({".pdf"})

# Page markers survive into the chunk text so retrieved answers can cite a page.
_PAGE_MARKER = "[Page {number}]"

# pdfplumber emits `(cid:NNN)` for glyphs whose font carries no usable character
# map — overwhelmingly the icon fonts resumes use for their contact header, which
# turn an email into `(cid:263)name@example.com` and weld a marker onto the phone
# number beside it. The marker stands for a picture, so it is dropped rather than
# replaced with a space: substituting whitespace would split words in the other
# case that produces these codes, ligatures in LaTeX-set documents.
_CID_MARKER = re.compile(r"\(cid:\d+\)")


class PDFExtractor(BaseExtractor):
    """Extract text from PDFs, preserving page boundaries and tables."""

    source_type = "pdf"

    def __init__(self, extract_tables: bool = True) -> None:
        self.extract_tables = extract_tables

    def extract(self, source: Any, **kwargs: Any) -> ExtractedDocument:
        filename = kwargs.get("filename") or self._default_name(source)
        stream = self._to_stream(source, filename)

        pages: list[str] = []
        empty_pages: list[int] = []
        metadata: dict[str, Any] = {}

        try:
            with pdfplumber.open(stream) as pdf:
                if not pdf.pages:
                    raise ExtractionError(
                        "PDF contains no pages.", detail=f"{filename!r} parsed but is empty."
                    )

                metadata = self._document_metadata(pdf, filename)

                for index, page in enumerate(pdf.pages, start=1):
                    content = self._page_text(page)
                    if content:
                        pages.append(f"{_PAGE_MARKER.format(number=index)}\n{content}")
                    else:
                        empty_pages.append(index)
        except ExtractionError:
            raise
        except Exception as exc:  # pdfplumber raises a wide variety of parse errors
            raise ExtractionError(
                "Could not read the PDF.",
                detail=(
                    f"{filename!r}: {type(exc).__name__}: {exc}. "
                    "The file may be corrupt or password-protected."
                ),
            ) from exc

        text = self.normalise(_CID_MARKER.sub("", "\n\n".join(pages)))

        if not text:
            raise ExtractionError(
                "No extractable text found in the PDF.",
                detail=(
                    f"All {metadata.get('page_count', 0)} page(s) of {filename!r} came back empty. "
                    "This is typically a scanned PDF — export its pages as images and upload "
                    "those, so they go through OCR instead."
                ),
            )

        metadata["empty_pages"] = empty_pages
        metadata["pages_with_text"] = metadata.get("page_count", 0) - len(empty_pages)

        logger.info(
            "Extracted text from PDF",
            extra={
                "file": filename,
                "characters": len(text),
                "page_count": metadata.get("page_count"),
                "empty_pages": len(empty_pages),
            },
        )

        return ExtractedDocument(
            text=text, source=filename, source_type="pdf", metadata=metadata
        )

    # -- internals ------------------------------------------------------------

    @staticmethod
    def _default_name(source: Any) -> str:
        if isinstance(source, (str, Path)):
            return Path(source).name
        return "uploaded_document.pdf"

    @staticmethod
    def _to_stream(source: Any, filename: str) -> io.BytesIO | Path:
        if isinstance(source, bytes):
            if not source:
                raise ExtractionError("PDF file is empty.", detail=f"{filename!r} has 0 bytes.")
            return io.BytesIO(source)

        if isinstance(source, (str, Path)):
            path = Path(source)
            if not path.is_file():
                raise ExtractionError("PDF file not found.", detail=f"No file at {path}.")
            return path

        raise ExtractionError(
            "Unsupported PDF input.",
            detail=f"Expected bytes or a path; got {type(source).__name__}.",
        )

    @staticmethod
    def _document_metadata(pdf: pdfplumber.PDF, filename: str) -> dict[str, Any]:
        raw = pdf.metadata or {}
        return {
            "filename": filename,
            "page_count": len(pdf.pages),
            "title": str(raw.get("Title", "") or ""),
            "author": str(raw.get("Author", "") or ""),
            "subject": str(raw.get("Subject", "") or ""),
            "creator": str(raw.get("Creator", "") or ""),
        }

    def _page_text(self, page: Any) -> str:
        """Text for one page, with tables rendered as pipe-delimited rows."""
        parts: list[str] = []

        body = page.extract_text() or ""
        if body.strip():
            parts.append(body.strip())

        if self.extract_tables:
            try:
                for table in page.extract_tables() or []:
                    rendered = self._render_table(table)
                    if rendered:
                        parts.append(rendered)
            except Exception as exc:
                # A single unparseable table must not lose the whole page's text.
                logger.warning(
                    "Skipped an unreadable table",
                    extra={"page": page.page_number, "error": str(exc)},
                )

        return "\n\n".join(parts)

    @staticmethod
    def _render_table(table: list[list[Any]]) -> str:
        rows: list[str] = []
        for row in table:
            cells = [str(cell).replace("\n", " ").strip() if cell else "" for cell in row]
            if any(cells):
                rows.append(" | ".join(cells))
        return "\n".join(rows)
