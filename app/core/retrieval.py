"""Hybrid retrieval: dense vectors fused with a lexical BM25 index.

Dense search alone fails on the queries where the answer is a literal token
rather than a paraphrase — an identifier, a version, an acronym, a phone
number. Embeddings compress away exactly the surface detail those questions
turn on, so the passage holding the answer ranks below prose that merely shares
the question's topic.

BM25 has the opposite bias: it matches literals exactly and misses paraphrase.
Running both and fusing the two rankings covers each one's blind spot.

Fusion is Reciprocal Rank Fusion, which combines *ranks* rather than scores.
That matters here because cosine similarity lives in [-1, 1] while BM25 is an
unbounded sum of IDF terms — any attempt to blend the raw numbers needs a
per-corpus normalisation constant that RRF simply does not require.

The lexical index is built in memory from the stored chunks and cached until
the collection changes. That is the right trade for a corpus of this size and
keeps behaviour identical on Milvus Lite and a Milvus server; a deployment
large enough to feel it should switch to Milvus's native BM25 full-text search,
which is why `LEXICAL_INDEX_LIMIT` logs loudly rather than silently truncating.
"""

from __future__ import annotations

import math
import re
import threading
from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Any

from app.config import settings
from app.core.embeddings import EmbeddingService
from app.core.vector_store import MilvusStore
from app.utils.logging import get_logger

logger = get_logger(__name__)

_WORD = re.compile(r"[a-z0-9]+")

# A digit run written with separators, e.g. "+91 93845 01441" or "(555) 123-4567".
_DIGIT_RUN = re.compile(r"\d[\d ().+-]{4,}\d")
_MIN_DIGITS_INDEXED = 7
_NATIONAL_DIGITS = 10


def tokenize(text: str) -> list[str]:
    """Lowercase word/number tokens, plus a normalised form of each digit run.

    The extra token is what lets a search for `9384501441` find a document that
    writes the same number as `+91 93845 01441`; word tokenisation alone would
    split it into three fragments that match nothing.
    """
    lowered = text.lower()
    tokens = _WORD.findall(lowered)

    for run in _DIGIT_RUN.findall(lowered):
        digits = re.sub(r"\D", "", run)
        if len(digits) < _MIN_DIGITS_INDEXED:
            continue
        tokens.append(digits)
        # Also index the national number on its own. People search for the
        # digits they remember, which usually omit the country code the
        # document happens to include.
        if len(digits) > _NATIONAL_DIGITS:
            tokens.append(digits[-_NATIONAL_DIGITS:])

    return tokens


class BM25Index:
    """Okapi BM25 over an in-memory corpus."""

    def __init__(
        self, documents: Sequence[str], k1: float = 1.5, b: float = 0.75
    ) -> None:
        self.k1 = k1
        self.b = b
        self.document_count = len(documents)

        self._lengths: list[int] = []
        self._postings: dict[str, dict[int, int]] = defaultdict(dict)

        for index, document in enumerate(documents):
            tokens = tokenize(document)
            self._lengths.append(len(tokens))

            frequencies: dict[str, int] = defaultdict(int)
            for token in tokens:
                frequencies[token] += 1
            for token, count in frequencies.items():
                self._postings[token][index] = count

        total = sum(self._lengths)
        # Guard the division in the length-normalisation term for an empty corpus.
        self._average_length = (total / self.document_count) if self.document_count else 1.0
        if self._average_length <= 0:
            self._average_length = 1.0

    def search(
        self, query: str, limit: int, allowed: set[int] | None = None
    ) -> list[tuple[int, float]]:
        """Rank documents against `query`, optionally restricted to `allowed`."""
        if not self.document_count:
            return []

        scores: dict[int, float] = defaultdict(float)

        for term in set(tokenize(query)):
            postings = self._postings.get(term)
            if not postings:
                continue

            document_frequency = len(postings)
            idf = math.log(
                1
                + (self.document_count - document_frequency + 0.5)
                / (document_frequency + 0.5)
            )

            for index, frequency in postings.items():
                if allowed is not None and index not in allowed:
                    continue
                normalisation = self.k1 * (
                    1 - self.b + self.b * self._lengths[index] / self._average_length
                )
                scores[index] += idf * frequency * (self.k1 + 1) / (frequency + normalisation)

        ranked = sorted(scores.items(), key=lambda item: (-item[1], item[0]))
        return [(index, score) for index, score in ranked[:limit] if score > 0.0]


def reciprocal_rank_fusion(
    rankings: Iterable[Sequence[Any]], k: int = 60
) -> list[tuple[Any, float]]:
    """Fuse ranked key lists into one, scoring each key by 1 / (k + rank).

    `k` damps the influence of the very top positions, so a key ranked first by
    one retriever cannot alone outweigh a key ranked consistently well by both.
    """
    scores: dict[Any, float] = defaultdict(float)
    first_seen: dict[Any, int] = {}

    for ranking in rankings:
        for rank, key in enumerate(ranking, start=1):
            scores[key] += 1.0 / (k + rank)
            first_seen.setdefault(key, rank)

    # Ties broken by best rank achieved, so fusion is deterministic.
    return sorted(scores.items(), key=lambda item: (-item[1], first_seen[item[0]]))


@dataclass(slots=True)
class _Corpus:
    """A cached snapshot of the collection, and the index built over it."""

    generation: int
    rows: list[dict[str, Any]]
    index: BM25Index


class HybridRetriever:
    """Retrieves chunks by fusing dense vector search with BM25."""

    def __init__(
        self,
        vector_store: MilvusStore,
        embedding_service: EmbeddingService,
    ) -> None:
        self.vector_store = vector_store
        self.embedding_service = embedding_service
        self._corpus: _Corpus | None = None
        self._lock = threading.Lock()

    def retrieve(
        self,
        question: str,
        top_k: int,
        doc_ids: list[str] | None = None,
    ) -> list[dict[str, Any]]:
        """Return up to `top_k` chunks most relevant to `question`."""
        embedding = self.embedding_service.embed_query(question)
        candidates = max(top_k, settings.retrieval_candidates)

        dense = self.vector_store.search(embedding, top_k=candidates, doc_ids=doc_ids)

        if not settings.hybrid_retrieval:
            return dense[:top_k]

        lexical = self._lexical_search(question, candidates, doc_ids)
        if not lexical:
            return dense[:top_k]

        by_key: dict[tuple[str, int], dict[str, Any]] = {}
        for hit in (*dense, *lexical):
            by_key.setdefault(_key(hit), hit)

        fused = reciprocal_rank_fusion(
            ([_key(hit) for hit in dense], [_key(hit) for hit in lexical]),
            k=settings.rrf_k,
        )

        hits = [by_key[key] for key, _ in fused[:top_k] if key in by_key]
        self._backfill_scores(hits, embedding)

        logger.info(
            "Hybrid retrieval complete",
            extra={
                "dense": len(dense),
                "lexical": len(lexical),
                "returned": len(hits),
            },
        )
        return hits

    # -- lexical leg ----------------------------------------------------------

    def _lexical_search(
        self, question: str, limit: int, doc_ids: list[str] | None
    ) -> list[dict[str, Any]]:
        corpus = self._ensure_corpus()
        if not corpus.rows:
            return []

        allowed: set[int] | None = None
        if doc_ids:
            wanted = set(doc_ids)
            allowed = {
                position
                for position, row in enumerate(corpus.rows)
                if row.get("doc_id") in wanted
            }
            if not allowed:
                return []

        results = corpus.index.search(question, limit=limit, allowed=allowed)
        return [dict(corpus.rows[position]) for position, _ in results]

    def _ensure_corpus(self) -> _Corpus:
        """Return the cached corpus, rebuilding it if the collection changed."""
        generation = self.vector_store.generation
        cached = self._corpus
        if cached is not None and cached.generation == generation:
            return cached

        with self._lock:
            # Another thread may have rebuilt it while this one waited.
            cached = self._corpus
            if cached is not None and cached.generation == generation:
                return cached

            rows = self.vector_store.all_chunks(limit=settings.lexical_index_limit)
            corpus = _Corpus(
                generation=generation,
                rows=rows,
                index=BM25Index([row.get("text", "") for row in rows]),
            )
            self._corpus = corpus

            logger.info(
                "Built lexical index", extra={"chunks": len(rows), "generation": generation}
            )
            return corpus

    # -- scoring --------------------------------------------------------------

    def _backfill_scores(
        self, hits: list[dict[str, Any]], embedding: list[float]
    ) -> None:
        """Give lexical-only hits the cosine score the API contract promises.

        A hit surfaced by BM25 alone never went through vector search, so it
        carries no similarity. Re-encoding just those few texts is cheaper than
        storing every chunk's vector in memory, and yields the exact same number
        dense search would have reported.
        """
        missing = [hit for hit in hits if hit.get("score") is None]
        if not missing:
            return

        vectors = self.embedding_service.embed_texts([hit["text"] for hit in missing])
        for hit, vector in zip(missing, vectors, strict=True):
            # Both sides are L2-normalised, so the dot product is the cosine.
            hit["score"] = round(sum(a * b for a, b in zip(vector, embedding, strict=True)), 4)


def _key(hit: dict[str, Any]) -> tuple[str, int]:
    """Identity of a chunk, stable across both retrieval legs."""
    return (str(hit.get("doc_id", "")), int(hit.get("chunk_index", 0) or 0))
