"""URL extractor — fetches a web page and scrapes its readable text."""

from __future__ import annotations

from typing import Any
from urllib.parse import urlparse

import requests
from bs4 import BeautifulSoup

from app.config import settings
from app.extractors.base import BaseExtractor, ExtractedDocument
from app.utils.exceptions import ExtractionError, ValidationError
from app.utils.logging import get_logger

logger = get_logger(__name__)

# Chrome UA: a bare `python-requests` UA is blocked outright by many sites.
_USER_AGENT = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
)

# Structural chrome that adds noise to embeddings without adding meaning.
_NOISE_TAGS = (
    "script", "style", "noscript", "iframe", "svg", "canvas",
    "nav", "header", "footer", "aside", "form", "button",
)

# Common wrapper classes/ids for navigation and boilerplate.
_NOISE_SELECTORS = (
    "[role=navigation]", "[role=banner]", "[role=contentinfo]",
    ".nav", ".navbar", ".menu", ".sidebar", ".footer", ".header",
    ".advertisement", ".ads", ".cookie-banner", ".newsletter",
    "#nav", "#navbar", "#sidebar", "#footer", "#header", "#comments",
)

# Tags whose text is a semantic unit — we join these with blank lines so the
# chunker can split on paragraph boundaries.
_BLOCK_TAGS = ("h1", "h2", "h3", "h4", "h5", "h6", "p", "li", "td", "th", "pre", "blockquote")


class URLExtractor(BaseExtractor):
    """Scrape text content from a web page using BeautifulSoup."""

    source_type = "url"

    def __init__(self, timeout: int | None = None) -> None:
        self.timeout = timeout or settings.url_fetch_timeout

    def extract(self, source: Any, **kwargs: Any) -> ExtractedDocument:
        url = str(source).strip()
        self._validate_url(url)

        html, final_url, content_type = self._fetch(url)
        soup = BeautifulSoup(html, "lxml")

        title = soup.title.get_text(strip=True) if soup.title else ""
        self._strip_noise(soup)
        text = self.normalise(self._collect_text(soup))

        if not text:
            raise ExtractionError(
                "No readable text found at the URL.",
                detail=(
                    f"{url} returned {len(html)} bytes of HTML but no extractable text. "
                    "The page is likely rendered client-side with JavaScript."
                ),
            )

        logger.info(
            "Extracted text from URL",
            extra={"url": url, "characters": len(text), "title": title},
        )

        return ExtractedDocument(
            text=text,
            source=final_url,
            source_type="url",
            metadata={
                "title": title,
                "requested_url": url,
                "final_url": final_url,
                "domain": urlparse(final_url).netloc,
                "content_type": content_type,
            },
        )

    # -- internals ------------------------------------------------------------

    @staticmethod
    def _validate_url(url: str) -> None:
        if not url:
            raise ValidationError("URL must not be empty.")

        parsed = urlparse(url)
        if parsed.scheme not in ("http", "https"):
            raise ValidationError(
                "URL must start with http:// or https://.",
                detail=f"Received scheme {parsed.scheme!r} from {url!r}.",
            )
        if not parsed.netloc:
            raise ValidationError("URL is missing a hostname.", detail=f"Received {url!r}.")

    def _fetch(self, url: str) -> tuple[str, str, str]:
        try:
            response = requests.get(
                url,
                timeout=self.timeout,
                headers={"User-Agent": _USER_AGENT, "Accept-Language": "en-US,en;q=0.9"},
                allow_redirects=True,
            )
            response.raise_for_status()
        except requests.exceptions.Timeout as exc:
            raise ExtractionError(
                "Timed out fetching the URL.",
                detail=f"No response from {url} within {self.timeout}s.",
            ) from exc
        except requests.exceptions.SSLError as exc:
            raise ExtractionError(
                "SSL verification failed for the URL.", detail=str(exc)
            ) from exc
        except requests.exceptions.HTTPError as exc:
            status = exc.response.status_code if exc.response is not None else "unknown"
            raise ExtractionError(
                f"The server returned HTTP {status}.",
                detail=f"Could not fetch {url}.",
            ) from exc
        except requests.exceptions.RequestException as exc:
            raise ExtractionError(
                "Could not fetch the URL.", detail=f"{type(exc).__name__}: {exc}"
            ) from exc

        content_type = response.headers.get("Content-Type", "")
        if "html" not in content_type.lower() and "xml" not in content_type.lower():
            raise ExtractionError(
                "URL did not return an HTML page.",
                detail=(
                    f"Content-Type was {content_type!r}. "
                    "Upload PDFs and images through the file field instead."
                ),
            )

        # `apparent_encoding` beats the header when a site declares the wrong charset.
        if response.encoding is None:
            response.encoding = response.apparent_encoding

        return response.text, response.url, content_type

    @staticmethod
    def _strip_noise(soup: BeautifulSoup) -> None:
        for tag in soup(list(_NOISE_TAGS)):
            tag.decompose()

        for selector in _NOISE_SELECTORS:
            try:
                for tag in soup.select(selector):
                    tag.decompose()
            except (ValueError, NotImplementedError):
                # A malformed selector must never take down an ingestion request.
                continue

    @staticmethod
    def _collect_text(soup: BeautifulSoup) -> str:
        """Prefer the main content region, and keep block-level boundaries."""
        root = soup.find("main") or soup.find("article") or soup.body or soup

        blocks: list[str] = []
        seen: set[str] = set()
        for element in root.find_all(_BLOCK_TAGS):
            content = element.get_text(" ", strip=True)
            # Nested blocks (e.g. <li> inside <li>) repeat their children's text.
            if content and content not in seen:
                seen.add(content)
                blocks.append(content)

        if blocks:
            return "\n\n".join(blocks)

        # Fallback for pages with no semantic block tags at all.
        return root.get_text("\n", strip=True)
