"""Plain-text extractor.

Handles both pasted text and uploaded .txt/.md files. Having it behind the same
interface means the ingestion path has no special case for "already text".
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from app.config import settings
from app.extractors.base import BaseExtractor, ExtractedDocument
from app.utils.exceptions import ExtractionError, ValidationError

SUPPORTED_EXTENSIONS = frozenset({".txt", ".md", ".markdown", ".rst", ".log", ".csv"})


class TextExtractor(BaseExtractor):
    """Normalise raw text or a text file into an ExtractedDocument."""

    source_type = "text"

    def extract(self, source: Any, **kwargs: Any) -> ExtractedDocument:
        filename = kwargs.get("filename") or "pasted_text"

        if isinstance(source, bytes):
            raw = self._decode(source, filename)
        elif isinstance(source, Path):
            if not source.is_file():
                raise ExtractionError("Text file not found.", detail=f"No file at {source}.")
            raw = self._decode(source.read_bytes(), source.name)
            filename = kwargs.get("filename") or source.name
        elif isinstance(source, str):
            # A str is literal content unless it happens to name an existing file.
            path = self._as_existing_path(source)
            if path is not None:
                raw = self._decode(path.read_bytes(), path.name)
                filename = kwargs.get("filename") or path.name
            else:
                raw = source
        else:
            raise ExtractionError(
                "Unsupported text input.",
                detail=f"Expected str, bytes, or a path; got {type(source).__name__}.",
            )

        if len(raw) > settings.max_text_length:
            raise ValidationError(
                "Text exceeds the maximum supported length.",
                detail=(
                    f"Received {len(raw):,} characters; the limit is "
                    f"{settings.max_text_length:,}. Split the input and load it in parts."
                ),
            )

        text = self.normalise(raw)
        if not text:
            raise ExtractionError(
                "Text input is empty.", detail=f"{filename!r} contained no non-whitespace content."
            )

        return ExtractedDocument(
            text=text,
            source=filename,
            source_type="text",
            metadata={"filename": filename, "character_count": len(text)},
        )

    @staticmethod
    def _as_existing_path(value: str) -> Path | None:
        """Return `value` as a Path only if it plausibly is one and exists.

        Calling `Path(value).is_file()` on a document-sized string raises
        OSError("File name too long"), so the cheap structural checks come
        first — pasted text is the common case here, not filenames.
        """
        if not value or "\n" in value or "\x00" in value or len(value) > 255:
            return None
        try:
            path = Path(value)
            return path if path.is_file() else None
        except OSError:
            return None

    @staticmethod
    def _decode(data: bytes, filename: str) -> str:
        for encoding in ("utf-8", "utf-16", "latin-1"):
            try:
                return data.decode(encoding)
            except UnicodeDecodeError:
                continue
        raise ExtractionError(
            "Could not decode the text file.",
            detail=f"{filename!r} is not valid UTF-8, UTF-16, or Latin-1.",
        )
