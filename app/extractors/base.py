"""Extractor interface.

Every source type (URL, image, PDF, raw text) implements the same contract, so
the ingestion pipeline in `app.core.rag` never branches on source type — it
asks the registry for an extractor and calls `extract()`.
"""

from __future__ import annotations

import re
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Literal

SourceType = Literal["url", "image", "pdf", "text"]

# Collapse runs of blank lines to one, and runs of spaces/tabs to a single space.
_MULTI_BLANK_LINE = re.compile(r"\n\s*\n\s*\n+")
_HORIZONTAL_SPACE = re.compile(r"[ \t ]+")


@dataclass(slots=True)
class ExtractedDocument:
    """Normalised output of any extractor."""

    text: str
    source: str
    source_type: SourceType
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def character_count(self) -> int:
        return len(self.text)

    def is_empty(self) -> bool:
        return not self.text.strip()


class BaseExtractor(ABC):
    """Base class for source-specific text extractors."""

    source_type: SourceType

    @abstractmethod
    def extract(self, source: Any, **kwargs: Any) -> ExtractedDocument:
        """Pull text out of `source`.

        Raises:
            ExtractionError: the source could not be read, or produced no text.
        """

    @staticmethod
    def normalise(text: str) -> str:
        """Tidy whitespace without destroying paragraph structure.

        Paragraph breaks survive because the chunker uses them as its highest
        priority split point.
        """
        if not text:
            return ""

        # Normalise line endings first so the blank-line regex behaves.
        text = text.replace("\r\n", "\n").replace("\r", "\n")
        text = _HORIZONTAL_SPACE.sub(" ", text)
        text = _MULTI_BLANK_LINE.sub("\n\n", text)

        # Strip trailing spaces per line, then drop leading/trailing blank lines.
        lines = [line.strip() for line in text.split("\n")]
        return "\n".join(lines).strip()
