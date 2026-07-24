"""Source-specific text extractors behind one common interface."""

from app.extractors.base import BaseExtractor, ExtractedDocument, SourceType
from app.extractors.image import ImageExtractor
from app.extractors.pdf import PDFExtractor
from app.extractors.registry import (
    SUPPORTED_FILE_EXTENSIONS,
    detect_source_type,
    get_extractor,
)
from app.extractors.text import TextExtractor
from app.extractors.url import URLExtractor

__all__ = [
    "SUPPORTED_FILE_EXTENSIONS",
    "BaseExtractor",
    "ExtractedDocument",
    "ImageExtractor",
    "PDFExtractor",
    "SourceType",
    "TextExtractor",
    "URLExtractor",
    "detect_source_type",
    "get_extractor",
]
