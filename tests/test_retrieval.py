"""Unit tests for the lexical index and rank fusion.

The hybrid retriever itself is covered end-to-end in `test_api.py`, against
real embeddings and a real Milvus Lite database.
"""

from __future__ import annotations

from app.core.retrieval import BM25Index, reciprocal_rank_fusion, tokenize


class TestTokenize:
    def test_words_are_lowercased_and_split(self):
        assert tokenize("Milvus IS a Vector-Database") == [
            "milvus",
            "is",
            "a",
            "vector",
            "database",
        ]

    def test_a_written_phone_number_also_yields_its_bare_digits(self):
        # Word tokenisation alone would leave three fragments matching nothing.
        tokens = tokenize("+91 93845 01441")
        assert "919384501441" in tokens  # as written, with the country code
        assert "9384501441" in tokens  # and the national number people recall

    def test_short_digit_runs_are_not_collapsed(self):
        assert "3840" not in tokenize("384 dimensions in 0 time")


class TestBM25Index:
    CORPUS = [
        "Milvus is an open source vector database for similarity search.",
        "Retrieval augmented generation grounds a language model in documents.",
        "Contact details: phone number +91 93845 01441 and an email address.",
    ]

    def test_the_matching_document_ranks_first(self):
        index = BM25Index(self.CORPUS)
        assert index.search("vector database", limit=3)[0][0] == 0

    def test_a_literal_number_is_matched_across_formatting(self):
        index = BM25Index(self.CORPUS)
        assert index.search("9384501441", limit=3)[0][0] == 2

    def test_terms_absent_from_the_corpus_score_nothing(self):
        index = BM25Index(self.CORPUS)
        assert index.search("kubernetes helm chart", limit=3) == []

    def test_results_are_restricted_to_the_allowed_set(self):
        index = BM25Index(self.CORPUS)
        results = index.search("phone number", limit=3, allowed={0, 1})
        assert all(position in {0, 1} for position, _ in results)

    def test_an_empty_corpus_is_searchable(self):
        assert BM25Index([]).search("anything", limit=5) == []


class TestReciprocalRankFusion:
    def test_consistent_agreement_beats_one_strong_opinion(self):
        # "b" is second on both legs; "a" leads one leg but trails the other.
        # This is the property that makes fusion worth doing.
        fused = reciprocal_rank_fusion(
            [["a", "b", "x", "y", "z"], ["p", "b", "q", "r", "a"]]
        )
        assert fused[0][0] == "b"

    def test_keys_from_either_leg_all_survive(self):
        fused = reciprocal_rank_fusion([["a", "b"], ["c"]])
        assert {key for key, _ in fused} == {"a", "b", "c"}

    def test_ordering_is_deterministic_for_tied_scores(self):
        rankings = [["x", "y"], ["y", "x"]]
        assert reciprocal_rank_fusion(rankings) == reciprocal_rank_fusion(rankings)

    def test_no_rankings_fuse_to_nothing(self):
        assert reciprocal_rank_fusion([]) == []
