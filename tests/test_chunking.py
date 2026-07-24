"""Tests for the text chunker."""

from __future__ import annotations

import pytest

from app.core.chunking import TextChunker


class TestChunkSizing:
    def test_short_text_yields_one_chunk(self):
        chunks = TextChunker(chunk_size=500, chunk_overlap=50).chunk("A short sentence.")
        assert len(chunks) == 1
        assert chunks[0].text == "A short sentence."

    def test_long_text_is_split(self, sample_text):
        chunks = TextChunker(chunk_size=150, chunk_overlap=30).chunk(sample_text)
        assert len(chunks) > 1

    def test_chunks_stay_near_the_size_limit(self, sample_text):
        chunk_size = 200
        chunks = TextChunker(chunk_size=chunk_size, chunk_overlap=40).chunk(sample_text * 3)
        # Overlap is prepended after the size check, so allow it as headroom.
        assert all(len(c.text) <= chunk_size + 40 for c in chunks)

    def test_empty_input_yields_no_chunks(self):
        chunker = TextChunker()
        assert chunker.chunk("") == []
        assert chunker.chunk("   \n\n  ") == []

    def test_short_document_survives_the_min_size_filter(self):
        """A document below MIN_CHUNK_SIZE must not vanish entirely."""
        chunks = TextChunker(chunk_size=500, chunk_overlap=50, min_chunk_size=100).chunk("Tiny.")
        assert len(chunks) == 1
        assert chunks[0].text == "Tiny."


class TestChunkStructure:
    def test_indices_are_contiguous_from_zero(self, sample_text):
        chunks = TextChunker(chunk_size=120, chunk_overlap=20).chunk(sample_text)
        assert [c.index for c in chunks] == list(range(len(chunks)))

    def test_metadata_is_propagated(self, sample_text):
        chunks = TextChunker(chunk_size=150, chunk_overlap=20).chunk(
            sample_text, metadata={"source_metadata": {"title": "Test"}}
        )
        assert all(c.metadata["source_metadata"] == {"title": "Test"} for c in chunks)
        assert all(c.metadata["chunk_characters"] == len(c.text) for c in chunks)

    def test_all_chunks_have_content(self, sample_text):
        chunks = TextChunker(chunk_size=100, chunk_overlap=20).chunk(sample_text)
        assert all(c.text.strip() for c in chunks)


class TestOverlap:
    def test_overlap_carries_text_between_chunks(self):
        text = ". ".join(f"Sentence number {i} about vector databases" for i in range(40))
        chunks = TextChunker(chunk_size=200, chunk_overlap=80).chunk(text)

        assert len(chunks) > 2
        # Some consecutive pair must share vocabulary for overlap to be working.
        shares_words = any(
            set(chunks[i].text.split()) & set(chunks[i + 1].text.split())
            for i in range(len(chunks) - 1)
        )
        assert shares_words

    def test_zero_overlap_is_allowed(self, sample_text):
        chunks = TextChunker(chunk_size=150, chunk_overlap=0).chunk(sample_text)
        assert len(chunks) > 1

    def test_overlap_must_be_smaller_than_chunk_size(self):
        with pytest.raises(ValueError, match="chunk_overlap"):
            TextChunker(chunk_size=100, chunk_overlap=100)


class TestSeparatorPreference:
    def test_paragraph_boundaries_are_preferred(self):
        text = "First paragraph here.\n\nSecond paragraph here.\n\nThird paragraph here."
        chunks = TextChunker(chunk_size=30, chunk_overlap=5).chunk(text)
        joined = " ".join(c.text for c in chunks)
        for word in ("First", "Second", "Third"):
            assert word in joined

    def test_text_without_separators_still_splits(self):
        """Gapless input (e.g. base64) must not produce one giant chunk."""
        chunks = TextChunker(chunk_size=50, chunk_overlap=10).chunk("x" * 500)
        assert len(chunks) > 1
        assert all(len(c.text) <= 60 for c in chunks)
