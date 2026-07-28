"""Entity detection tests.

The precision cases matter as much as the recall ones: a false positive puts a
wrong value in front of the user under a confident "Phone number:" label.
"""

from __future__ import annotations

import pytest

from app.core.entities import build_entity_card, find_entities


class TestPhoneNumbers:
    @pytest.mark.parametrize(
        "text,expected",
        [
            ("Call +91 93845 01441 today", "+91 93845 01441"),
            ("Mobile: 9342449147", "9342449147"),
            ("Reach me on (555) 123-4567.", "(555) 123-4567"),
            ("Tel +1-415-555-0132", "+1-415-555-0132"),
            ("91 6381307113 | example@mail.com", "91 6381307113"),
        ],
    )
    def test_numbers_are_found(self, text, expected):
        assert find_entities(text).phones == [expected]

    @pytest.mark.parametrize(
        "text",
        [
            "Employed 2022-2026 as an engineer.",  # a year range
            "Served 1,000+ production users.",  # a quantity
            "Improved latency by 20% in 2025.",  # a percentage and a year
            "The all-MiniLM-L6-v2 model outputs 384 dimensions.",  # too short
            "ISBN 978-1-4503-8016-4 covers the topic.",  # an identifier, not a phone
            "Studied 2019-2021-2023 across three programmes.",  # a run of years
        ],
    )
    def test_non_numbers_are_rejected(self, text):
        assert find_entities(text).phones == []

    def test_digits_inside_an_email_are_not_a_phone_number(self):
        entities = find_entities("Write to malishilpa0512345678@gmail.com anytime.")
        assert entities.phones == []
        assert entities.emails == ["malishilpa0512345678@gmail.com"]

    def test_a_number_is_not_welded_across_a_line_break(self):
        # `\s` in the separator class would join these into one 14-digit match.
        assert find_entities("Ext 4567\n8901234567 is the desk line.").phones == [
            "8901234567"
        ]

    def test_duplicates_are_reported_once(self):
        entities = find_entities("Call 9342449147 or 9342449147 again.")
        assert entities.phones == ["9342449147"]


class TestEmailsAndLinks:
    def test_emails_are_found(self):
        entities = find_entities("Contact aravindbalaji011@gmail.com for details.")
        assert entities.emails == ["aravindbalaji011@gmail.com"]

    def test_pipe_separated_links_are_split(self):
        # Resume headers separate links with pipes, not whitespace.
        entities = find_entities(
            "github.com/Yogeshwaran-Projects|linkedin.com/in/yogeshwaran07"
        )
        assert entities.links == [
            "github.com/Yogeshwaran-Projects",
            "linkedin.com/in/yogeshwaran07",
        ]

    def test_sentence_punctuation_is_not_part_of_the_link(self):
        entities = find_entities("See https://example.com/profile.")
        assert entities.links == ["https://example.com/profile"]


class TestEntityCard:
    RESUME_HEADER = (
        "ARAVIND BALAJI P\n+91 93845 01441 | aravindbalaji011@gmail.com | github.com/x"
    )

    def test_card_labels_every_value_it_found(self):
        card = build_entity_card(self.RESUME_HEADER, "resume.pdf")

        assert card is not None
        assert "resume.pdf" in card
        assert "+91 93845 01441" in card
        assert "aravindbalaji011@gmail.com" in card
        assert "github.com/x" in card

    def test_card_carries_the_words_users_search_with(self):
        card = build_entity_card(self.RESUME_HEADER, "resume.pdf").lower()

        # The whole point: supply the vocabulary the document itself lacks.
        for term in ("phone", "mobile", "contact number", "email"):
            assert term in card

    def test_no_card_when_there_is_nothing_to_label(self):
        assert build_entity_card("Milvus is a vector database.", "notes.txt") is None
