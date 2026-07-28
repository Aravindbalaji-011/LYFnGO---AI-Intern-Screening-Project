"""Tests for the extractor layer."""

from __future__ import annotations

import shutil

import pytest

from app.extractors import detect_source_type
from app.extractors.base import BaseExtractor
from app.extractors.image import ImageExtractor
from app.extractors.pdf import PDFExtractor
from app.extractors.text import TextExtractor
from app.extractors.url import URLExtractor
from app.utils.exceptions import ExtractionError, UnsupportedSourceError, ValidationError

HAS_TESSERACT = shutil.which("tesseract") is not None


class TestSourceDetection:
    @pytest.mark.parametrize(
        ("filename", "expected"),
        [
            ("report.pdf", "pdf"),
            ("REPORT.PDF", "pdf"),
            ("scan.png", "image"),
            ("photo.jpeg", "image"),
            ("notes.txt", "text"),
            ("readme.md", "text"),
        ],
    )
    def test_extension_maps_to_source_type(self, filename, expected):
        assert detect_source_type(filename) == expected

    def test_unknown_extension_is_rejected(self):
        with pytest.raises(UnsupportedSourceError, match="Unsupported file type"):
            detect_source_type("archive.zip")

    def test_missing_extension_is_rejected(self):
        with pytest.raises(UnsupportedSourceError, match="no extension"):
            detect_source_type("README")


class TestNormalisation:
    def test_collapses_horizontal_whitespace(self):
        assert BaseExtractor.normalise("a    b\t\tc") == "a b c"

    def test_preserves_paragraph_breaks(self):
        assert BaseExtractor.normalise("one\n\n\n\n\ntwo") == "one\n\ntwo"

    def test_normalises_line_endings(self):
        assert BaseExtractor.normalise("a\r\nb") == "a\nb"

    def test_handles_empty_input(self):
        assert BaseExtractor.normalise("") == ""


class TestTextExtractor:
    def test_extracts_raw_string(self):
        doc = TextExtractor().extract("Milvus is a vector database.")
        assert doc.source_type == "text"
        assert "Milvus" in doc.text

    def test_extracts_utf8_bytes(self):
        doc = TextExtractor().extract("Café résumé".encode(), filename="notes.txt")
        assert "Café" in doc.text
        assert doc.source == "notes.txt"

    def test_rejects_empty_input(self):
        with pytest.raises(ExtractionError, match="empty"):
            TextExtractor().extract("   \n  ")


class TestURLExtractor:
    @pytest.mark.parametrize("url", ["", "not-a-url", "ftp://example.com", "http://"])
    def test_rejects_malformed_urls(self, url):
        with pytest.raises(ValidationError):
            URLExtractor().extract(url)

    @pytest.mark.integration
    def test_scrapes_a_live_page(self):
        doc = URLExtractor().extract("https://example.com")
        assert doc.source_type == "url"
        assert len(doc.text) > 20
        assert "example" in doc.text.lower()
        assert doc.metadata["domain"] == "example.com"


class TestPDFExtractor:
    def test_extracts_text_and_page_markers(self, sample_pdf_bytes):
        doc = PDFExtractor().extract(sample_pdf_bytes, filename="report.pdf")

        assert doc.source_type == "pdf"
        assert "Milvus" in doc.text
        assert "[Page 1]" in doc.text
        assert "[Page 2]" in doc.text
        assert doc.metadata["page_count"] == 2

    def test_rejects_empty_bytes(self):
        with pytest.raises(ExtractionError, match="empty"):
            PDFExtractor().extract(b"", filename="empty.pdf")

    def test_rejects_non_pdf_bytes(self):
        with pytest.raises(ExtractionError, match="Could not read the PDF"):
            PDFExtractor().extract(b"this is definitely not a pdf", filename="fake.pdf")

    def test_missing_file_is_reported(self, tmp_path):
        with pytest.raises(ExtractionError, match="not found"):
            PDFExtractor().extract(tmp_path / "nope.pdf")

    def test_unmapped_glyph_markers_are_stripped(self):
        """Icon fonts render as `(cid:NNN)` and weld themselves onto contact details.

        Producing such a PDF from reportlab is not practical, so the substitution
        is exercised directly on the pattern the extractor applies.
        """
        from app.extractors.pdf import _CID_MARKER

        raw = "(cid:263)name@example.com|(cid:294)9342449147"
        assert _CID_MARKER.sub("", raw) == "name@example.com|9342449147"


@pytest.mark.skipif(not HAS_TESSERACT, reason="tesseract binary is not installed")
class TestImageExtractor:
    @pytest.mark.integration
    def test_ocr_round_trips_known_text(self, sample_image_bytes):
        doc = ImageExtractor().extract(sample_image_bytes, filename="scan.png")

        assert doc.source_type == "image"
        # OCR is imperfect on synthetic images, so assert on a distinctive token
        # rather than exact string equality.
        assert "MILVUS" in doc.text.upper()
        assert doc.metadata["ocr_language"] == "eng"

    def test_rejects_non_image_bytes(self):
        with pytest.raises(ExtractionError, match="not a readable image"):
            ImageExtractor().extract(b"not an image at all", filename="fake.png")

    @pytest.mark.integration
    def test_blank_image_reports_no_text(self):
        import io

        from PIL import Image

        buffer = io.BytesIO()
        Image.new("RGB", (600, 400), color="white").save(buffer, format="PNG")

        with pytest.raises(ExtractionError, match="No text detected"):
            ImageExtractor().extract(buffer.getvalue(), filename="blank.png")
