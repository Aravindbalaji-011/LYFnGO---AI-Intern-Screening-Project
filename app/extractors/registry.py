"""Extractor registry — maps a filename or source kind to its extractor.

Single place to answer "what can this app ingest?", which keeps the API layer
free of file-type knowledge and makes adding a new source type a one-line change.
"""

from __future__ import annotations

from functools import cache
from pathlib import Path

from app.extractors.base import BaseExtractor, SourceType
from app.extractors.image import SUPPORTED_EXTENSIONS as IMAGE_EXTENSIONS
from app.extractors.image import ImageExtractor
from app.extractors.pdf import SUPPORTED_EXTENSIONS as PDF_EXTENSIONS
from app.extractors.pdf import PDFExtractor
from app.extractors.text import SUPPORTED_EXTENSIONS as TEXT_EXTENSIONS
from app.extractors.text import TextExtractor
from app.extractors.url import URLExtractor
from app.utils.exceptions import UnsupportedSourceError

# Extension -> source type. Extended by adding an extractor module above.
_EXTENSION_MAP: dict[str, SourceType] = {
    **dict.fromkeys(PDF_EXTENSIONS, "pdf"),
    **dict.fromkeys(IMAGE_EXTENSIONS, "image"),
    **dict.fromkeys(TEXT_EXTENSIONS, "text"),
}

SUPPORTED_FILE_EXTENSIONS: frozenset[str] = frozenset(_EXTENSION_MAP)


@cache
def get_extractor(source_type: SourceType) -> BaseExtractor:
    """Return the (cached) extractor for a source type.

    Caching matters for ImageExtractor, which configures the Tesseract binary
    path on construction.
    """
    extractors: dict[SourceType, type[BaseExtractor]] = {
        "url": URLExtractor,
        "image": ImageExtractor,
        "pdf": PDFExtractor,
        "text": TextExtractor,
    }
    try:
        return extractors[source_type]()
    except KeyError as exc:
        raise UnsupportedSourceError(
            f"No extractor registered for source type {source_type!r}.",
            detail=f"Supported source types: {', '.join(sorted(extractors))}.",
        ) from exc


def detect_source_type(filename: str) -> SourceType:
    """Infer the source type from a filename's extension.

    Raises:
        UnsupportedSourceError: the extension has no registered extractor.
    """
    suffix = Path(filename).suffix.lower()

    if not suffix:
        raise UnsupportedSourceError(
            "Cannot determine the file type: the filename has no extension.",
            detail=(
                f"Received {filename!r}. Supported extensions: "
                f"{', '.join(sorted(SUPPORTED_FILE_EXTENSIONS))}."
            ),
        )

    source_type = _EXTENSION_MAP.get(suffix)
    if source_type is None:
        raise UnsupportedSourceError(
            f"Unsupported file type {suffix!r}.",
            detail=(
                f"Supported extensions: {', '.join(sorted(SUPPORTED_FILE_EXTENSIONS))}. "
                "Scanned PDFs should be uploaded as images so they go through OCR."
            ),
        )
    return source_type
