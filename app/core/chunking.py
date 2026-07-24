"""Text chunking.

Embedding models have a fixed context window (all-MiniLM-L6-v2 truncates at 256
word pieces), so long documents must be split before encoding. Splitting at
natural boundaries keeps each chunk semantically coherent, which directly
improves retrieval quality; overlap stops an answer that straddles a boundary
from being lost.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from app.config import settings
from app.utils.logging import get_logger

logger = get_logger(__name__)

# Separators in descending order of semantic strength. The splitter uses the
# strongest one that actually breaks the text down far enough.
_SEPARATORS: tuple[str, ...] = (
    "\n\n",   # paragraphs
    "\n",     # lines
    ". ",     # sentences
    "; ",
    ", ",
    " ",      # words
    "",       # characters (last resort — only for gapless text)
)

_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")


@dataclass(slots=True)
class Chunk:
    """One embeddable unit of text."""

    text: str
    index: int
    metadata: dict[str, Any]

    @property
    def character_count(self) -> int:
        return len(self.text)


class TextChunker:
    """Recursive character splitter with overlap.

    Mirrors the well-understood LangChain `RecursiveCharacterTextSplitter`
    behaviour, implemented directly to avoid the dependency.
    """

    def __init__(
        self,
        chunk_size: int | None = None,
        chunk_overlap: int | None = None,
        min_chunk_size: int | None = None,
    ) -> None:
        self.chunk_size = chunk_size or settings.chunk_size
        self.chunk_overlap = chunk_overlap if chunk_overlap is not None else settings.chunk_overlap
        self.min_chunk_size = (
            min_chunk_size if min_chunk_size is not None else settings.min_chunk_size
        )

        if self.chunk_overlap >= self.chunk_size:
            raise ValueError(
                f"chunk_overlap ({self.chunk_overlap}) must be smaller than "
                f"chunk_size ({self.chunk_size})."
            )

        # A minimum at or above chunk_size would discard every chunk the
        # splitter produces, silently losing the whole document. Clamp instead.
        if self.min_chunk_size >= self.chunk_size:
            logger.warning(
                "min_chunk_size clamped below chunk_size",
                extra={
                    "requested_min_chunk_size": self.min_chunk_size,
                    "chunk_size": self.chunk_size,
                    "applied_min_chunk_size": self.chunk_size // 2,
                },
            )
            self.min_chunk_size = self.chunk_size // 2

    def chunk(self, text: str, metadata: dict[str, Any] | None = None) -> list[Chunk]:
        """Split `text` into overlapping chunks, each carrying `metadata`."""
        base_metadata = metadata or {}
        text = text.strip()
        if not text:
            return []

        pieces = self._split_recursive(text, list(_SEPARATORS))
        merged = self._merge_with_overlap(pieces)

        chunks: list[Chunk] = []
        for index, body in enumerate(merged):
            body = body.strip()
            # Drop trailing fragments too small to carry meaning — but never
            # drop the only chunk, or short documents would vanish entirely.
            if len(body) < self.min_chunk_size and len(merged) > 1:
                continue
            chunks.append(
                Chunk(
                    text=body,
                    index=index,
                    metadata={**base_metadata, "chunk_characters": len(body)},
                )
            )

        # Re-index after filtering so indices stay contiguous.
        for position, chunk in enumerate(chunks):
            chunk.index = position

        return chunks

    # -- internals ------------------------------------------------------------

    def _split_recursive(self, text: str, separators: list[str]) -> list[str]:
        """Break text into pieces no larger than chunk_size, where possible."""
        if len(text) <= self.chunk_size:
            return [text]

        if not separators:
            return self._hard_split(text)

        separator, *rest = separators

        if separator == "":
            return self._hard_split(text)

        parts = text.split(separator)
        if len(parts) == 1:
            # This separator does not occur; try the next weaker one.
            return self._split_recursive(text, rest)

        results: list[str] = []
        for part in parts:
            candidate = part + separator if separator != " " else part + " "
            if len(candidate) <= self.chunk_size:
                results.append(candidate)
            else:
                results.extend(self._split_recursive(part, rest))
        return [r for r in results if r.strip()]

    def _hard_split(self, text: str) -> list[str]:
        """Fixed-width split for text with no usable separators (e.g. base64)."""
        step = self.chunk_size - self.chunk_overlap
        return [text[i : i + self.chunk_size] for i in range(0, len(text), step)]

    def _merge_with_overlap(self, pieces: list[str]) -> list[str]:
        """Greedily pack pieces up to chunk_size, carrying overlap forward."""
        if not pieces:
            return []

        chunks: list[str] = []
        current: list[str] = []
        current_length = 0

        for piece in pieces:
            piece_length = len(piece)

            if current and current_length + piece_length > self.chunk_size:
                chunks.append("".join(current))
                carry = self._overlap_tail("".join(current))
                current = [carry] if carry else []
                current_length = len(carry)

            current.append(piece)
            current_length += piece_length

        if current:
            tail = "".join(current)
            if tail.strip():
                chunks.append(tail)

        return chunks

    def _overlap_tail(self, text: str) -> str:
        """Last `chunk_overlap` characters, trimmed to a sentence or word start.

        Cutting mid-word produces garbage tokens, so the boundary is nudged
        forward to the nearest clean break.
        """
        if self.chunk_overlap <= 0 or not text:
            return ""

        tail = text[-self.chunk_overlap :]

        # Prefer starting the overlap at a sentence boundary.
        sentences = _SENTENCE_END.split(tail)
        if len(sentences) > 1 and len(" ".join(sentences[1:])) >= self.min_chunk_size:
            return " ".join(sentences[1:])

        # Otherwise start at the next word boundary.
        space = tail.find(" ")
        if 0 <= space < len(tail) - 1:
            return tail[space + 1 :]

        return tail


def chunk_text(text: str, metadata: dict[str, Any] | None = None) -> list[Chunk]:
    """Convenience wrapper using the configured defaults."""
    return TextChunker().chunk(text, metadata)
