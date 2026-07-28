"""Entity detection, and the retrieval anchor built from it.

Dense retrieval is weakest at exactly the facts people ask for most often:
phone numbers, email addresses and profile links. A resume writes
`+91 93845 01441` — never "my phone number is +91 93845 01441" — so a question
containing the word *phone* shares neither vocabulary nor meaning with the
passage that answers it. Measured on real resumes, the contact line scores
~0.01 cosine against "What is the phone number?" while unrelated prose about
machine-learning projects scores ~0.07, so the answer is ranked last and then
filtered out entirely.

Chunking cannot fix this and neither can a keyword index: the query term simply
does not occur in the document. What is missing is the *label*, so this module
supplies one. Every ingested source gets one extra synthetic chunk — an entity
card — that restates the values it found in the words a person would use to ask
for them. It then retrieves on both legs of the hybrid search: densely, because
it reads like the question, and lexically, because it contains the question's
keywords verbatim.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

# Values are matched conservatively. A missed phone number costs one weak
# answer; a false positive puts a wrong number in front of the user under a
# confident "Phone number:" label, which is worse.

_EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9](?:[A-Za-z0-9.-]*[A-Za-z0-9])?\.[A-Za-z]{2,}")

# Resume headers separate links with pipes and commas rather than whitespace, so
# `\S+` would return one welded run of every link on the line.
_URL_BODY = r"[^\s|,;<>\"'()\[\]{}]+"

_URL = re.compile(
    rf"""(?:
        https?://{_URL_BODY}                                   # explicit scheme
      | www\.{_URL_BODY}                                       # bare www host
      | (?:github|linkedin|gitlab|bitbucket|medium)\.com/{_URL_BODY}  # profile hosts
    )""",
    re.IGNORECASE | re.VERBOSE,
)

# Digits, and only the separators that genuinely appear inside written phone
# numbers. A literal space rather than \s keeps a match from spanning a line
# break and welding two unrelated numbers together.
_PHONE_CANDIDATE = re.compile(r"(?<![\w@.])(\+?\(?\d[\d ().+-]{5,20}\d)(?![\w@])")

_YEAR_GROUP = re.compile(r"^(?:19|20)\d{2}$")

# Trailing punctuation that terminates a sentence rather than belonging to a URL.
_TRAILING_PUNCTUATION = ".,;:!?)]}>'\"|"

# A bare national number is 10 digits nearly everywhere; anything shorter
# collides with years, ISBN fragments and figure references. An international
# number carries a `+` to disambiguate, so it may be shorter.
_MIN_NATIONAL_DIGITS = 10
_MIN_INTERNATIONAL_DIGITS = 8
_MAX_DIGITS = 15  # E.164's ceiling.
# Country code, area code, exchange, subscriber — no written phone number needs more.
_MAX_PHONE_GROUPS = 4


@dataclass(slots=True)
class Entities:
    """Contact details and identifiers found in one document."""

    phones: list[str] = field(default_factory=list)
    emails: list[str] = field(default_factory=list)
    links: list[str] = field(default_factory=list)

    def __bool__(self) -> bool:
        return bool(self.phones or self.emails or self.links)


def find_entities(text: str) -> Entities:
    """Detect phone numbers, email addresses and links in `text`."""
    if not text:
        return Entities()

    emails = _unique(_EMAIL.findall(text))
    links = _unique(_strip_trailing(match) for match in _URL.findall(text))

    # Emails contain digit runs that would otherwise read as phone numbers, and
    # links contain them too (`linkedin.com/in/name-123456789`). Blanking both
    # out first is simpler and safer than encoding the exclusions in the phone
    # pattern itself.
    masked = _EMAIL.sub(" ", text)
    masked = _URL.sub(" ", masked)

    phones = _unique(
        candidate.strip()
        for candidate in _PHONE_CANDIDATE.findall(masked)
        if _is_phone_number(candidate)
    )

    return Entities(phones=phones, emails=emails, links=links)


def build_entity_card(text: str, source: str) -> str | None:
    """Render `text`'s entities as a passage that answers questions about them.

    Returns None when nothing was found, so no empty chunk is ever stored.

    The synonyms on each line are deliberate: "phone" and "mobile" and "contact
    number" are the three ways users actually ask, and listing them puts each
    one in reach of both the embedding and the keyword index.
    """
    entities = find_entities(text)
    if not entities:
        return None

    lines = [f"Contact details and identifiers found in {source}."]

    if entities.phones:
        lines.append(
            "Phone number, mobile number, cell number, telephone or contact number: "
            + ", ".join(entities.phones)
        )
    if entities.emails:
        lines.append(
            "Email address, e-mail or contact email: " + ", ".join(entities.emails)
        )
    if entities.links:
        lines.append(
            "Links, website, profile or portfolio URLs: " + ", ".join(entities.links)
        )

    return "\n".join(lines)


# -- internals ----------------------------------------------------------------


def _is_phone_number(candidate: str) -> bool:
    """True when a digit run is plausibly a phone number rather than a date."""
    candidate = candidate.strip()
    digits = re.sub(r"\D", "", candidate)

    minimum = (
        _MIN_INTERNATIONAL_DIGITS if candidate.startswith("+") else _MIN_NATIONAL_DIGITS
    )
    if not minimum <= len(digits) <= _MAX_DIGITS:
        return False

    # "2019-2023-2025" reaches 12 digits but is a run of years, not a number.
    if _looks_like_years(candidate):
        return False

    # Structured identifiers reach the digit count too: ISBN 978-1-4503-8016-4
    # is 13 digits. What separates them is shape — phone numbers are written as
    # a few multi-digit groups, and only the leading one (a country code) may
    # be a single digit.
    groups = _groups(candidate)
    if len(groups) > _MAX_PHONE_GROUPS:
        return False
    return all(len(group) > 1 for group in groups[1:])


def _looks_like_years(candidate: str) -> bool:
    groups = _groups(candidate)
    return len(groups) > 1 and all(_YEAR_GROUP.match(group) for group in groups)


def _groups(candidate: str) -> list[str]:
    """The digit groups a written number is divided into by its separators."""
    return [group for group in re.split(r"[ .()+-]+", candidate) if group]


def _strip_trailing(value: str) -> str:
    return value.rstrip(_TRAILING_PUNCTUATION)


def _unique(values) -> list[str]:
    """De-duplicate while preserving first-seen order."""
    seen: set[str] = set()
    ordered: list[str] = []
    for value in values:
        value = value.strip()
        if value and value not in seen:
            seen.add(value)
            ordered.append(value)
    return ordered
