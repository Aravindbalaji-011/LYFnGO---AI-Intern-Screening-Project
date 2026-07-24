"""Image extractor — Tesseract OCR over JPG/PNG and friends."""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any

import pytesseract
from PIL import Image, ImageOps, UnidentifiedImageError

from app.config import settings
from app.extractors.base import BaseExtractor, ExtractedDocument
from app.utils.exceptions import ExtractionError
from app.utils.logging import get_logger

logger = get_logger(__name__)

SUPPORTED_EXTENSIONS = frozenset(
    {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif", ".webp", ".gif"}
)

# Tesseract's models were trained around ~300 DPI; small images OCR poorly
# unless upscaled first.
_MIN_OCR_WIDTH = 1000
_MAX_UPSCALE = 3.0


class ImageExtractor(BaseExtractor):
    """Extract text from images with Tesseract OCR."""

    source_type = "image"

    def __init__(self, language: str | None = None) -> None:
        self.language = language or settings.ocr_language
        if settings.tesseract_cmd:
            pytesseract.pytesseract.tesseract_cmd = settings.tesseract_cmd

    def extract(self, source: Any, **kwargs: Any) -> ExtractedDocument:
        filename = kwargs.get("filename") or self._default_name(source)
        image = self._load_image(source, filename)
        # Capture these before the image is closed below.
        dimensions = {"width": image.width, "height": image.height, "format": image.format}

        try:
            prepared = self._preprocess(image)
            text = pytesseract.image_to_string(prepared, lang=self.language)
            confidence = self._mean_confidence(prepared)
        except pytesseract.TesseractNotFoundError as exc:
            raise ExtractionError(
                "Tesseract OCR is not installed.",
                detail=(
                    "Install it and retry: `brew install tesseract` (macOS) or "
                    "`apt-get install tesseract-ocr` (Debian/Ubuntu). "
                    "If it is installed but not on PATH, set TESSERACT_CMD in .env."
                ),
            ) from exc
        except pytesseract.TesseractError as exc:
            raise ExtractionError(
                "Tesseract failed to process the image.",
                detail=f"{exc}. Check that OCR_LANGUAGE={self.language!r} is installed.",
            ) from exc
        finally:
            image.close()

        text = self.normalise(text)
        if not text:
            raise ExtractionError(
                "No text detected in the image.",
                detail=(
                    f"OCR of {filename!r} returned nothing. The image may contain no text, "
                    "or be too low-resolution or low-contrast to read."
                ),
            )

        logger.info(
            "Extracted text from image",
            extra={"file": filename, "characters": len(text), "ocr_confidence": confidence},
        )

        return ExtractedDocument(
            text=text,
            source=filename,
            source_type="image",
            metadata={
                **dimensions,
                "ocr_language": self.language,
                "ocr_confidence": confidence,
            },
        )

    # -- internals ------------------------------------------------------------

    @staticmethod
    def _default_name(source: Any) -> str:
        if isinstance(source, (str, Path)):
            return Path(source).name
        return "uploaded_image"

    @staticmethod
    def _load_image(source: Any, filename: str) -> Image.Image:
        try:
            if isinstance(source, bytes):
                image = Image.open(io.BytesIO(source))
            elif isinstance(source, (str, Path)):
                path = Path(source)
                if not path.is_file():
                    raise ExtractionError(
                        "Image file not found.", detail=f"No file at {path}."
                    )
                image = Image.open(path)
            elif isinstance(source, Image.Image):
                return source
            else:
                raise ExtractionError(
                    "Unsupported image input.",
                    detail=f"Expected bytes, a path, or a PIL Image; got {type(source).__name__}.",
                )

            # Force a read now so corrupt data fails here, not mid-OCR.
            image.load()
            return image
        except UnidentifiedImageError as exc:
            raise ExtractionError(
                "File is not a readable image.",
                detail=f"{filename!r} could not be decoded. Supported: "
                + ", ".join(sorted(SUPPORTED_EXTENSIONS)),
            ) from exc
        except OSError as exc:
            raise ExtractionError(
                "Could not read the image file.", detail=f"{filename!r}: {exc}"
            ) from exc

    @staticmethod
    def _preprocess(image: Image.Image) -> Image.Image:
        """Grayscale, autocontrast and upscale — cheap wins for OCR accuracy."""
        # Flatten transparency onto white; otherwise alpha becomes black noise.
        if image.mode in ("RGBA", "LA", "P"):
            rgba = image.convert("RGBA")
            background = Image.new("RGB", rgba.size, (255, 255, 255))
            background.paste(rgba, mask=rgba.split()[-1])
            image = background

        gray = ImageOps.autocontrast(image.convert("L"))

        if gray.width < _MIN_OCR_WIDTH:
            scale = min(_MIN_OCR_WIDTH / gray.width, _MAX_UPSCALE)
            new_size = (int(gray.width * scale), int(gray.height * scale))
            gray = gray.resize(new_size, Image.LANCZOS)

        return gray

    def _mean_confidence(self, image: Image.Image) -> float | None:
        """Average Tesseract per-word confidence, useful for surfacing bad scans."""
        try:
            data = pytesseract.image_to_data(
                image, lang=self.language, output_type=pytesseract.Output.DICT
            )
            scores = [float(c) for c in data.get("conf", []) if float(c) >= 0]
            return round(sum(scores) / len(scores), 2) if scores else None
        except (pytesseract.TesseractError, ValueError):
            # Confidence is a nice-to-have; never fail extraction over it.
            return None
