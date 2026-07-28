"""End-to-end API tests.

These exercise the real pipeline — real chunking, real embeddings, real Milvus
Lite — with only the LLM stubbed, so retrieval quality is genuinely covered
while the suite stays offline and free.
"""

from __future__ import annotations

from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient

from app.core.rag import RAGService, get_rag_service
from app.main import app


@pytest.fixture
def client(temp_store, stub_llm) -> Iterator[TestClient]:
    """A TestClient wired to a throwaway Milvus database and a stub LLM."""
    service = RAGService(vector_store=temp_store, llm_provider=stub_llm)
    app.dependency_overrides[get_rag_service] = lambda: service
    with TestClient(app) as test_client:
        yield test_client
    app.dependency_overrides.clear()


class TestHealth:
    def test_health_reports_all_components(self, client):
        response = client.get("/health")
        assert response.status_code == 200

        body = response.json()
        assert body["status"] in {"ok", "degraded"}
        assert body["milvus"]["connected"] is True
        assert "dimension" in body["embedding"]
        assert body["llm"]["provider"] == "stub"

    def test_root_lists_entry_points(self, client):
        body = client.get("/").json()
        assert body["docs"] == "/docs"


class TestLoadValidation:
    def test_no_source_is_rejected(self, client):
        response = client.post("/load", data={})
        assert response.status_code == 400
        assert response.json()["type"] == "validation_error"

    def test_multiple_sources_are_rejected(self, client):
        response = client.post(
            "/load", data={"url": "https://example.com", "text": "hello world"}
        )
        assert response.status_code == 400
        assert "More than one source" in response.json()["error"]

    def test_malformed_url_is_rejected(self, client):
        response = client.post("/load", data={"url": "not-a-url"})
        assert response.status_code == 400

    def test_unsupported_extension_is_rejected(self, client):
        response = client.post(
            "/load", files={"file": ("archive.zip", b"PK\x03\x04binary")}
        )
        assert response.status_code == 415
        assert response.json()["type"] == "unsupported_source"

    def test_empty_upload_is_rejected(self, client):
        response = client.post("/load", files={"file": ("notes.txt", b"")})
        assert response.status_code == 400

    def test_oversized_upload_is_rejected(self, client, monkeypatch):
        from app.config import settings

        monkeypatch.setattr(settings, "max_upload_mb", 0.001)
        response = client.post("/load", files={"file": ("big.txt", b"x" * 50_000)})
        assert response.status_code == 413
        assert response.json()["type"] == "payload_too_large"


class TestLoadAndQuery:
    def test_load_text_then_query_it(self, client, sample_text):
        load = client.post("/load", data={"text": sample_text})
        assert load.status_code == 200

        loaded = load.json()
        assert loaded["source_type"] == "text"
        assert loaded["chunks_created"] > 0
        assert loaded["characters_extracted"] == len(sample_text)
        assert len(loaded["doc_id"]) == 32

        query = client.post(
            "/query", json={"query": "What is Milvus?", "top_k": 3}
        )
        assert query.status_code == 200

        answered = query.json()
        assert answered["answer"]
        assert answered["provider"] == "stub"
        assert 0 < len(answered["sources"]) <= 3

        top = answered["sources"][0]
        assert 0.0 <= top["score"] <= 1.0
        assert top["doc_id"] == loaded["doc_id"]
        assert top["source_type"] == "text"

    def test_retrieval_ranks_the_relevant_chunk_first(self, client):
        client.post(
            "/load",
            data={
                "text": (
                    "Paris is the capital city of France and sits on the river Seine.\n\n"
                    "Photosynthesis is how plants convert sunlight into chemical energy.\n\n"
                    "The Pacific Ocean is the largest ocean on Earth by surface area."
                )
            },
        )

        answered = client.post(
            "/query", json={"query": "How do plants use sunlight?", "top_k": 1}
        ).json()

        assert answered["sources"], "expected at least one retrieved passage"
        assert "Photosynthesis" in answered["sources"][0]["text"]

    def test_load_pdf(self, client, sample_pdf_bytes):
        response = client.post(
            "/load", files={"file": ("report.pdf", sample_pdf_bytes, "application/pdf")}
        )
        assert response.status_code == 200

        body = response.json()
        assert body["source_type"] == "pdf"
        assert body["chunks_created"] > 0
        assert body["metadata"]["page_count"] == 2

    def test_query_scoped_to_one_document(self, client):
        first = client.post(
            "/load", data={"text": "Kubernetes orchestrates containerised workloads."}
        ).json()
        client.post("/load", data={"text": "Redis is an in-memory key-value data store."})

        answered = client.post(
            "/query",
            json={"query": "What stores data in memory?", "doc_ids": [first["doc_id"]]},
        ).json()

        assert all(s["doc_id"] == first["doc_id"] for s in answered["sources"])

    def test_query_with_nothing_loaded_does_not_call_the_llm(self, client, stub_llm):
        answered = client.post("/query", json={"query": "anything at all?"}).json()

        assert answered["sources"] == []
        assert "could not find anything relevant" in answered["answer"].lower()
        assert stub_llm.calls == [], "the LLM must not be called without context"

    def test_empty_query_is_rejected(self, client):
        assert client.post("/query", json={"query": ""}).status_code == 422

    def test_top_k_above_the_limit_is_rejected(self, client):
        assert client.post("/query", json={"query": "hi", "top_k": 999}).status_code == 422


class TestDocumentManagement:
    def test_stats_track_loaded_content(self, client, sample_text):
        assert client.get("/stats").json()["total_chunks"] == 0

        client.post("/load", data={"text": sample_text})

        stats = client.get("/stats").json()
        assert stats["total_chunks"] > 0
        assert stats["documents"] == 1

    def test_documents_are_listed(self, client, sample_text):
        loaded = client.post("/load", data={"text": sample_text}).json()

        documents = client.get("/documents").json()
        assert len(documents) == 1
        assert documents[0]["doc_id"] == loaded["doc_id"]
        assert documents[0]["chunks"] == loaded["chunks_created"]

    def test_delete_removes_only_that_document(self, client):
        first = client.post("/load", data={"text": "Alpha content about databases."}).json()
        client.post("/load", data={"text": "Beta content about networking."})

        deleted = client.delete(f"/documents/{first['doc_id']}").json()
        assert deleted["chunks_deleted"] == first["chunks_created"]

        remaining = client.get("/documents").json()
        assert len(remaining) == 1
        assert remaining[0]["doc_id"] != first["doc_id"]

    def test_deleting_an_unknown_document_is_not_an_error(self, client):
        response = client.delete("/documents/does-not-exist")
        assert response.status_code == 200
        assert response.json()["chunks_deleted"] == 0

    def test_clear_all_empties_the_collection(self, client, sample_text):
        client.post("/load", data={"text": sample_text})
        assert client.delete("/documents").status_code == 200
        assert client.get("/stats").json()["total_chunks"] == 0


class TestErrorContract:
    def test_errors_share_one_envelope(self, client):
        body = client.post("/load", data={}).json()
        assert set(body) == {"error", "detail", "type"}

    def test_unknown_route_returns_the_envelope(self, client):
        body = client.get("/no-such-route").json()
        assert body["type"] == "http_error"


class TestRelevanceFiltering:
    """The score floors are opt-in, and still work when switched on.

    They ship disabled: an absolute floor tuned for prose silently discards
    every chunk of a document whose answer is a literal, which is what broke
    contact-detail lookup. See `TestLiteralAnswerRetrieval`.
    """

    @pytest.fixture
    def strict_floors(self, monkeypatch) -> None:
        # `settings` is a singleton shared by every importer, so patching the
        # attribute reaches the retrieval code under test.
        from app.config import settings

        monkeypatch.setattr(settings, "similarity_threshold", 0.15)
        monkeypatch.setattr(settings, "relative_score_floor", 0.6)

    def test_weak_matches_are_dropped_when_the_floor_is_enabled(
        self, client, strict_floors
    ):
        client.post(
            "/load",
            data={
                "text": (
                    "The engineering team migrated the datastore to Milvus in March. "
                    "Query latency for similarity search dropped from 240ms to 38ms at p95.\n\n"
                    "References: 1 2 3 4 5 6 Retrieved 7 March 2025. ISBN 978-1-4503-8016-4.\n\n"
                    "Banana bread recipes typically call for overripe fruit and baking soda."
                )
            },
        )

        answered = client.post(
            "/query", json={"query": "What was the p95 query latency?", "top_k": 5}
        ).json()

        sources = answered["sources"]
        assert sources, "the relevant chunk must survive filtering"

        best = max(s["score"] for s in sources)
        # Nothing far below the top hit should be passed along as context.
        assert all(s["score"] >= best * 0.6 for s in sources)
        assert any("240ms" in s["text"] or "38ms" in s["text"] for s in sources)

    def test_defaults_do_not_gate_on_score(self, client):
        """The regression: a low-scoring answer must still reach the LLM."""
        client.post("/load", data={"text": "Reachable content about vector databases."})

        answered = client.post(
            "/query", json={"query": "zzz unrelated gibberish query", "top_k": 5}
        ).json()

        assert answered["sources"], "default settings must not filter everything out"


class TestLiteralAnswerRetrieval:
    """Questions whose answer is a literal, not a paraphrase.

    A resume writes `+91 93845 01441`, never "my phone number is ...", so the
    contact line scores ~0.01 cosine against "What is the phone number?" —
    below unrelated prose. Dense-only retrieval ranked it last and the old
    score floor then discarded it, so the pipeline reported that a resume
    containing a phone number contained none.
    """

    RESUME = (
        "ARAVIND BALAJI P\n"
        "Aspiring AI / Machine Learning Engineer\n"
        "+91 93845 01441 | aravindbalaji011@gmail.com | github.com/example\n\n"
        "PROFESSIONAL SUMMARY\n"
        "Final-year Computer Science student with hands-on experience building "
        "end-to-end machine learning systems, from data collection and feature "
        "engineering through model training, evaluation and deployment.\n\n"
        "EXPERIENCE\n"
        "Trained supervised models on real client datasets, owning the workflow "
        "from exploratory analysis to a deployment-ready pipeline. Engineered "
        "predictive features from qualifying positions and lap times, handling "
        "missing values across a high-dimensional dataset."
    )

    @pytest.mark.parametrize(
        "question",
        [
            "What is the phone number?",
            "What is the contact number?",
            "What is the mobile number?",
        ],
    )
    def test_phone_number_is_retrieved(self, client, question):
        client.post("/load", data={"text": self.RESUME})

        answered = client.post("/query", json={"query": question, "top_k": 3}).json()

        context = " ".join(source["text"] for source in answered["sources"])
        assert "93845 01441" in context, f"{question!r} did not retrieve the number"

    def test_email_address_is_retrieved(self, client):
        client.post("/load", data={"text": self.RESUME})

        answered = client.post(
            "/query", json={"query": "What is the email address?", "top_k": 3}
        ).json()

        context = " ".join(source["text"] for source in answered["sources"])
        assert "aravindbalaji011@gmail.com" in context

    def test_searching_the_raw_number_finds_the_document(self, client):
        """The lexical leg matches digits the embedding cannot represent."""
        client.post("/load", data={"text": self.RESUME})

        answered = client.post("/query", json={"query": "9384501441", "top_k": 3}).json()

        context = " ".join(source["text"] for source in answered["sources"])
        assert "93845 01441" in context
