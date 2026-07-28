"""Milvus vector store.

Uses `MilvusClient`, which speaks to embedded **Milvus Lite** when `MILVUS_URI`
is a file path and to a full **Milvus server** when it is an http(s) URL. The
calling code is identical either way, so local development needs no Docker while
production can point at a cluster by changing one env var.
"""

from __future__ import annotations

import threading
from typing import Any

from pymilvus import DataType, MilvusClient

from app.config import settings
from app.utils.exceptions import VectorStoreError
from app.utils.logging import get_logger

logger = get_logger(__name__)

# Milvus caps VARCHAR at 65535 bytes; chunks are far smaller but the headroom
# means an unusual CHUNK_SIZE can never cause an insert to fail.
_MAX_TEXT_LENGTH = 65535
_MAX_SOURCE_LENGTH = 2048
_MAX_DOC_ID_LENGTH = 64
_MAX_SOURCE_TYPE_LENGTH = 16

OUTPUT_FIELDS = ["doc_id", "text", "source", "source_type", "chunk_index", "metadata"]


def _is_released_error(exc: Exception) -> bool:
    """True when Milvus rejected an operation because the collection is unloaded."""
    message = str(exc).lower()
    return "released" in message or "not loaded" in message or "call load()" in message


class MilvusStore:
    """Thin, typed wrapper over the Milvus collection backing retrieval."""

    def __init__(
        self,
        uri: str | None = None,
        token: str | None = None,
        collection: str | None = None,
        dimension: int | None = None,
    ) -> None:
        self.uri = uri or settings.resolved_milvus_uri
        self.token = token if token is not None else settings.milvus_token
        self.collection = collection or settings.milvus_collection
        self.dimension = dimension or settings.embedding_dimension

        self._client: MilvusClient | None = None
        self._lock = threading.Lock()
        self._loaded = False
        # Bumped on every write. Caches derived from the collection — the
        # lexical index in `app.core.retrieval` — watch this to know when the
        # snapshot they were built from went stale.
        self._generation = 0

    # -- lifecycle ------------------------------------------------------------

    @property
    def generation(self) -> int:
        """Monotonic counter identifying the current state of the collection."""
        return self._generation

    @property
    def client(self) -> MilvusClient:
        """Connect on first use, then reuse the connection."""
        if self._client is not None:
            return self._client

        with self._lock:
            if self._client is not None:
                return self._client
            try:
                kwargs: dict[str, Any] = {"uri": self.uri}
                if self.token:
                    kwargs["token"] = self.token
                self._client = MilvusClient(**kwargs)
            except Exception as exc:
                raise VectorStoreError(
                    "Could not connect to Milvus.",
                    detail=f"URI {self.uri!r} raised {type(exc).__name__}: {exc}",
                ) from exc

            logger.info(
                "Connected to Milvus",
                extra={"uri": self.uri, "mode": "lite" if settings.is_milvus_lite else "server"},
            )
            return self._client

    def ensure_collection(self) -> None:
        """Create the collection and its vector index if they do not exist."""
        try:
            if self.client.has_collection(self.collection):
                self._verify_dimension()
                self._ensure_loaded()
                return

            schema = self.client.create_schema(auto_id=True, enable_dynamic_field=False)
            schema.add_field("id", DataType.INT64, is_primary=True, auto_id=True)
            schema.add_field("doc_id", DataType.VARCHAR, max_length=_MAX_DOC_ID_LENGTH)
            schema.add_field("text", DataType.VARCHAR, max_length=_MAX_TEXT_LENGTH)
            schema.add_field("source", DataType.VARCHAR, max_length=_MAX_SOURCE_LENGTH)
            schema.add_field(
                "source_type", DataType.VARCHAR, max_length=_MAX_SOURCE_TYPE_LENGTH
            )
            schema.add_field("chunk_index", DataType.INT64)
            schema.add_field("metadata", DataType.JSON)
            schema.add_field("embedding", DataType.FLOAT_VECTOR, dim=self.dimension)

            index_params = self.client.prepare_index_params()
            # AUTOINDEX lets Milvus pick the best available index for the
            # deployment: FLAT under Milvus Lite, HNSW on a real server.
            index_params.add_index(
                field_name="embedding", index_type="AUTOINDEX", metric_type="COSINE"
            )

            self.client.create_collection(
                collection_name=self.collection, schema=schema, index_params=index_params
            )
            # create_collection with index_params loads the collection for us.
            self._loaded = True
            logger.info(
                "Created Milvus collection",
                extra={"collection": self.collection, "dimension": self.dimension},
            )
        except VectorStoreError:
            raise
        except Exception as exc:
            raise VectorStoreError(
                "Could not initialise the Milvus collection.",
                detail=f"{self.collection!r}: {type(exc).__name__}: {exc}",
            ) from exc

    def _ensure_loaded(self) -> None:
        """Load the collection into memory so it can be searched.

        Milvus keeps collections in a `released` state until loaded, and only
        `create_collection` loads implicitly. A collection that already existed
        — from a previous process, or after a restart — must be loaded
        explicitly or every search fails with "call load() before search".
        """
        if self._loaded:
            return
        try:
            self.client.load_collection(self.collection)
        except Exception as exc:
            raise VectorStoreError(
                "Could not load the Milvus collection into memory.",
                detail=f"{self.collection!r}: {type(exc).__name__}: {exc}",
            ) from exc
        self._loaded = True

    def _reload(self) -> None:
        """Force a reload after another process released the collection."""
        self._loaded = False
        self._ensure_loaded()

    def _verify_dimension(self) -> None:
        """Fail loudly if an existing collection was built for another model."""
        try:
            description = self.client.describe_collection(self.collection)
        except Exception:
            # Description is advisory; never block startup on it.
            return

        for field in description.get("fields", []):
            if field.get("name") == "embedding":
                existing = (field.get("params") or {}).get("dim")
                if existing and int(existing) != self.dimension:
                    raise VectorStoreError(
                        "Existing collection has a different embedding dimension.",
                        detail=(
                            f"Collection {self.collection!r} stores {existing}-dim vectors but "
                            f"EMBEDDING_DIMENSION is {self.dimension}. Either revert "
                            "EMBEDDING_MODEL or drop the collection (DELETE /documents) "
                            "before loading new data."
                        ),
                    )

    # -- writes ---------------------------------------------------------------

    def insert(self, records: list[dict[str, Any]]) -> int:
        """Insert chunk records. Returns the number of rows written."""
        if not records:
            return 0

        self.ensure_collection()
        try:
            result = self.client.insert(collection_name=self.collection, data=records)
            self._flush()
        except Exception as exc:
            raise VectorStoreError(
                "Failed to insert vectors into Milvus.",
                detail=f"{len(records)} record(s) rejected: {type(exc).__name__}: {exc}",
            ) from exc

        count = int(result.get("insert_count", len(records))) if isinstance(result, dict) else len(
            records
        )
        self._generation += 1
        logger.info(
            "Inserted vectors", extra={"collection": self.collection, "count": count}
        )
        return count

    def _flush(self) -> None:
        """Make writes immediately searchable.

        Milvus buffers inserts; without a flush a query issued straight after a
        load can miss the rows the caller just wrote.
        """
        try:
            self.client.flush(self.collection)
        except Exception as exc:
            # Not all backends expose flush; searches still work, just later.
            logger.debug("Flush unavailable", extra={"error": str(exc)})

    def delete_document(self, doc_id: str) -> int:
        """Delete every chunk belonging to one loaded source."""
        self.ensure_collection()
        try:
            existing = self.client.query(
                collection_name=self.collection,
                filter=f'doc_id == "{doc_id}"',
                output_fields=["id"],
            )
            if not existing:
                return 0

            self.client.delete(
                collection_name=self.collection, filter=f'doc_id == "{doc_id}"'
            )
            self._flush()
        except Exception as exc:
            raise VectorStoreError(
                "Failed to delete the document from Milvus.",
                detail=f"doc_id {doc_id!r}: {type(exc).__name__}: {exc}",
            ) from exc

        self._generation += 1
        logger.info("Deleted document", extra={"doc_id": doc_id, "chunks": len(existing)})
        return len(existing)

    def drop_collection(self) -> None:
        """Drop the whole collection — used by the UI's "clear all" action."""
        try:
            if self.client.has_collection(self.collection):
                self.client.drop_collection(self.collection)
                self._loaded = False
                self._generation += 1
                logger.info("Dropped collection", extra={"collection": self.collection})
        except Exception as exc:
            raise VectorStoreError(
                "Failed to drop the Milvus collection.",
                detail=f"{self.collection!r}: {type(exc).__name__}: {exc}",
            ) from exc

    # -- reads ----------------------------------------------------------------

    def search(
        self,
        embedding: list[float],
        top_k: int,
        doc_ids: list[str] | None = None,
        threshold: float | None = None,
        relative_floor: float | None = None,
    ) -> list[dict[str, Any]]:
        """Cosine similarity search, optionally scoped to specific documents.

        Both floors default to the configured values and are disabled out of
        the box; see `Settings.similarity_threshold` for why.
        """
        self.ensure_collection()

        expression = ""
        if doc_ids:
            quoted = ", ".join(f'"{self._escape(d)}"' for d in doc_ids)
            expression = f"doc_id in [{quoted}]"

        def run_search() -> Any:
            return self.client.search(
                collection_name=self.collection,
                data=[embedding],
                limit=top_k,
                filter=expression,
                output_fields=OUTPUT_FIELDS,
                search_params={"metric_type": "COSINE"},
            )

        try:
            raw = run_search()
        except Exception as exc:
            # Another process may have released the collection since we loaded
            # it. Reload once and retry before giving up.
            if not _is_released_error(exc):
                raise VectorStoreError(
                    "Milvus search failed.", detail=f"{type(exc).__name__}: {exc}"
                ) from exc
            logger.warning("Collection was released; reloading and retrying search")
            self._reload()
            try:
                raw = run_search()
            except Exception as retry_exc:
                raise VectorStoreError(
                    "Milvus search failed after reloading the collection.",
                    detail=f"{type(retry_exc).__name__}: {retry_exc}",
                ) from retry_exc

        cutoff = settings.similarity_threshold if threshold is None else threshold
        floor = settings.relative_score_floor if relative_floor is None else relative_floor
        candidates = list(raw[0]) if raw else []

        # Relative cutoff. An absolute floor alone lets weak-but-not-terrible
        # matches through — a page's reference list scoring 0.24 against a
        # question whose best match scores 0.59 is noise, but it clears 0.15.
        # Dropping anything far below the best hit keeps the context clean
        # without needing a threshold tuned per corpus.
        if candidates and floor > 0.0:
            best = max(float(c.get("distance", 0.0)) for c in candidates)
            cutoff = max(cutoff, best * floor)

        hits: list[dict[str, Any]] = []

        for hit in candidates:
            entity = hit.get("entity", hit) or {}
            # With COSINE, Milvus returns similarity directly (higher is better).
            score = float(hit.get("distance", 0.0))
            if score < cutoff:
                continue
            hits.append(
                {
                    "text": entity.get("text", ""),
                    "score": round(score, 4),
                    "source": entity.get("source", ""),
                    "source_type": entity.get("source_type", ""),
                    "doc_id": entity.get("doc_id", ""),
                    "chunk_index": int(entity.get("chunk_index", 0) or 0),
                    "metadata": entity.get("metadata") or {},
                }
            )

        logger.info(
            "Search complete",
            extra={"requested": top_k, "returned": len(hits), "threshold": cutoff},
        )
        return hits

    def all_chunks(self, limit: int) -> list[dict[str, Any]]:
        """Every stored chunk, in the same shape `search` returns.

        Backs the in-memory lexical index. `score` is None because these rows
        were not ranked against any query — the retriever fills it in for the
        handful of chunks that reach the final result.
        """
        try:
            if not self.client.has_collection(self.collection):
                return []

            self._ensure_loaded()
            rows = self.client.query(
                collection_name=self.collection,
                filter="",
                output_fields=OUTPUT_FIELDS,
                limit=limit,
            )
        except Exception as exc:
            raise VectorStoreError(
                "Could not read chunks for the lexical index.",
                detail=f"{type(exc).__name__}: {exc}",
            ) from exc

        if len(rows) >= limit:
            logger.warning(
                "Lexical index truncated; keyword matches beyond the limit are unreachable",
                extra={"limit": limit},
            )

        return [
            {
                "text": row.get("text", ""),
                "score": None,
                "source": row.get("source", ""),
                "source_type": row.get("source_type", ""),
                "doc_id": row.get("doc_id", ""),
                "chunk_index": int(row.get("chunk_index", 0) or 0),
                "metadata": row.get("metadata") or {},
            }
            for row in rows
        ]

    def stats(self) -> dict[str, Any]:
        """Collection statistics for the health/stats endpoints."""
        try:
            if not self.client.has_collection(self.collection):
                return {
                    "collection": self.collection,
                    "exists": False,
                    "total_chunks": 0,
                    "documents": 0,
                }

            raw = self.client.get_collection_stats(self.collection)
            total = int(raw.get("row_count", 0)) if isinstance(raw, dict) else 0

            # Distinct doc_id count. Bounded by `limit` so this stays cheap.
            unique: set[str] = set()
            if total:
                self._ensure_loaded()
                rows = self.client.query(
                    collection_name=self.collection,
                    filter="",
                    output_fields=["doc_id"],
                    limit=min(total, 16384),
                )
                unique = {row.get("doc_id", "") for row in rows if row.get("doc_id")}

            return {
                "collection": self.collection,
                "exists": True,
                "total_chunks": total,
                "documents": len(unique),
                "dimension": self.dimension,
                "metric_type": "COSINE",
            }
        except Exception as exc:
            raise VectorStoreError(
                "Could not read Milvus collection statistics.",
                detail=f"{type(exc).__name__}: {exc}",
            ) from exc

    def list_documents(self, limit: int = 200) -> list[dict[str, Any]]:
        """One row per loaded source, for display in the UI."""
        try:
            if not self.client.has_collection(self.collection):
                return []

            self._ensure_loaded()
            rows = self.client.query(
                collection_name=self.collection,
                filter="",
                output_fields=["doc_id", "source", "source_type"],
                limit=16384,
            )
        except Exception as exc:
            raise VectorStoreError(
                "Could not list documents.", detail=f"{type(exc).__name__}: {exc}"
            ) from exc

        grouped: dict[str, dict[str, Any]] = {}
        for row in rows:
            doc_id = row.get("doc_id", "")
            if not doc_id:
                continue
            entry = grouped.setdefault(
                doc_id,
                {
                    "doc_id": doc_id,
                    "source": row.get("source", ""),
                    "source_type": row.get("source_type", ""),
                    "chunks": 0,
                },
            )
            entry["chunks"] += 1

        return list(grouped.values())[:limit]

    def health(self) -> dict[str, Any]:
        """Non-raising connectivity probe for /health."""
        try:
            stats = self.stats()
            return {
                "connected": True,
                "mode": "lite" if settings.is_milvus_lite else "server",
                "uri": self.uri,
                **stats,
            }
        except VectorStoreError as exc:
            return {
                "connected": False,
                "mode": "lite" if settings.is_milvus_lite else "server",
                "uri": self.uri,
                "error": exc.message,
            }

    @staticmethod
    def _escape(value: str) -> str:
        """Escape quotes so a doc_id can never break out of a filter expression."""
        return value.replace("\\", "\\\\").replace('"', '\\"')


_store: MilvusStore | None = None
_store_lock = threading.Lock()


def get_vector_store() -> MilvusStore:
    """Return the process-wide vector store singleton."""
    global _store
    if _store is None:
        with _store_lock:
            if _store is None:
                _store = MilvusStore()
    return _store


def reset_vector_store() -> None:
    """Drop the cached singleton. Used by tests to swap in a temp database."""
    global _store
    with _store_lock:
        _store = None
