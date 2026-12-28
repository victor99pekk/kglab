"""Offline reference extraction, and an adapter for composing your own.

``rules`` accepts one English sentence shape and abstains on everything else::

    PERSON "works at" ORG [. or !]      ->  works_at
    PERSON "founded" ORG [. or !]       ->  founded

The statement must be the whole sentence. The original document, not only the
chunk, decides where that sentence starts and ends. An excerpt cut out of "It is
false that Alice works at Acme." therefore yields nothing. Names are runs of
capitalized words separated by single spaces ("St." may open an organization).
Negation, questions, hedges, conjunctions, extra clauses, other tenses,
possessives, lowercase name particles and quoted or listed sentences are all
unsupported and yield no mentions and no candidates.

This is a predictable baseline, not a parser or a named-entity recognizer. Types
follow from the role in the sentence, so "Google founded Alphabet." types Google
as a PERSON. A retraction in a different sentence is not noticed.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Callable, Iterable, Iterator, Mapping
from typing import NamedTuple, Protocol, TypeAlias, cast

from kglab._shared.records import (
    Candidate,
    Chunk,
    Mention,
    make_chunk,
    make_mention,
    validate_extraction_rows,
)
from kglab._shared.text import PARAGRAPH_END, is_abbreviation, matches_language
from kglab._shared.types import Document

#: Change this whenever ``rules`` can return something different for the same input.
RULES_VERSION = "2"

Extracted: TypeAlias = tuple[tuple[Mention, ...], tuple[Candidate, ...]]
EntityCallback: TypeAlias = Callable[[Document, Chunk], Iterable[Mention]]
RelationCallback: TypeAlias = Callable[[Document, Chunk, tuple[Mention, ...]], Iterable[Candidate]]

_PREDICATES = {"works at": "works_at", "founded": "founded"}

_WORD = r"[^\W\d_](?:[\w'’&\u0300-\u036f-]*[\w\u0300-\u036f])?"
_STATEMENT = re.compile(
    rf"(?<![\w'’&-])(?P<subject>{_WORD}(?: {_WORD}){{0,3}})"
    rf" (?P<verb>{'|'.join(_PREDICATES)})"
    rf" (?P<object>(?:St\. )?{_WORD}(?: {_WORD}){{0,5}})[.!]?"
)

# Titles and abbreviations that cannot serve as names on their own.
_NOT_A_NAME_ABBREVIATION = re.compile(
    r"adm|approx|capt|cf|cmdr|col|dr|esp|etc|fr|ft|gen|gov|hon|jr|lt|maj|messrs|mr|mrs|ms|"
    r"mt|prof|rep|rev|sen|sgt|sr|st|vs",
    re.IGNORECASE,
)
# Capitalized words, usually sentence-initial, that make a "name" something else.
_NOT_A_NAME = re.compile(
    r"a|all|allegedly|although|an|and|another|any|anybody|anyone|apparently|as|assume|"
    r"assuming|at|because|before|both|but|did|does|each|either|every|everybody|everyone|"
    r"everything|few|had|has|he|her|hers|him|his|hopefully|however|hypothetically|i|if|"
    r"imagine|in|it|its|later|like|many|maybe|me|might|mine|most|my|neither|never|no|"
    r"nobody|none|nor|not|nothing|now|on|once|one|only|or|other|our|ours|perhaps|possibly|"
    r"presumably|pretend|probably|purportedly|recently|reportedly|rumor|rumour|she|should|"
    r"since|so|some|somebody|someone|something|soon|suppose|supposedly|that|the|their|"
    r"theirs|them|then|there|these|they|this|those|though|today|tomorrow|unless|until|us|"
    r"we|what|whatever|when|whenever|where|whether|which|while|who|whoever|whom|whose|why|"
    r"would|yes|yesterday|yet|you|your|yours",
    re.IGNORECASE,
)
# A subject containing one of these is an organization, so it is not a PERSON.
_ORG_WORD = re.compile(
    r"agency|association|bank|co|college|company|corp|corporation|foundation|gmbh|group|"
    r"inc|institute|laboratories|labs|limited|llc|ltd|ministry|plc|school|society|"
    r"university",
    re.IGNORECASE,
)
_NEGATING_SYMBOLS = frozenset("❌❎❓❔☐☒✖✗✘⛔🚫👎🙅")


class Statement(NamedTuple):
    """One supported sentence, as half-open ``(start, end)`` spans of its text."""

    subject: tuple[int, int]
    predicate: str
    object: tuple[int, int]
    evidence: tuple[int, int]


def _is_name(text: str) -> bool:
    words = text.removeprefix("St. ").split(" ")
    return all(
        word[0].isupper()
        and not word.endswith(("'s", "’s"))
        and not _NOT_A_NAME.fullmatch(word)
        and not _NOT_A_NAME_ABBREVIATION.fullmatch(word)
        for word in words
    )


def _sentence_start(text: str, start: int) -> int | None:
    """Where the sentence opening at *start* begins, or None when it began earlier.

    Isolated leading pictographs ("🎻 Zoë works at Acme.") belong to the sentence.
    """
    begin = start
    while True:
        i = begin
        while i and text[i - 1].isspace():
            i -= 1
        if i == 0 or PARAGRAPH_END.search(text, i, begin):
            return begin
        last = text[i - 1]
        if unicodedata.category(last) != "So" or last in _NEGATING_SYMBOLS:
            break
        begin = i - 1
    if i == begin or last not in ".!?":
        return None
    if last == ".":
        # Rejects ellipses, initials, "e.g." and titles, where the sentence goes on.
        token = re.split(r"[\s(\[\"'“‘]", text[max(0, i - 32) : i - 1])[-1]
        if len(token) < 2 or "." in token or is_abbreviation(token):
            return None
    return begin


def _ends_sentence(text: str, end: int) -> bool:
    following = end
    while following < len(text) and text[following].isspace():
        following += 1
    if following == len(text) or PARAGRAPH_END.search(text, end, following):
        return True
    # A lowercase continuation means the period belonged to an abbreviation.
    return text[end - 1] in ".!" and following > end and not text[following].islower()


def statements(text: str, start: int = 0, end: int | None = None) -> Iterator[Statement]:
    """Yield the supported sentences of *text* that lie entirely within ``[start, end)``."""
    for match in _STATEMENT.finditer(text, start, len(text) if end is None else end):
        subject, obj = match["subject"], match["object"]
        if not (_is_name(subject) and _is_name(obj)):
            continue
        if any(map(_ORG_WORD.fullmatch, subject.split(" "))):
            continue
        begin = _sentence_start(text, match.start())
        if begin is None or begin < start or not _ends_sentence(text, match.end()):
            continue
        yield Statement(
            match.span("subject"),
            _PREDICATES[match["verb"]],
            match.span("object"),
            (begin, match.end()),
        )


def rules(document: Document, chunk: Chunk) -> Extracted:
    """Extract explicit ``works_at`` and ``founded`` statements from an English chunk.

    Every mention is an exact source slice and every candidate cites its whole
    sentence. Anything outside the documented sentence shape is skipped.
    """
    if not matches_language(document.language, "en"):
        raise ValueError(
            f"rules supports only English, but document {document.doc_id!r} has language "
            f"{document.language!r}. Filter it out or use an extractor for that language."
        )
    if chunk != make_chunk(document, chunk.start, chunk.end):
        raise ValueError(f"Chunk {chunk.id!r} is not a slice of document {document.doc_id!r}")
    mentions: list[Mention] = []
    candidates: list[Candidate] = []
    for found in statements(document.content, chunk.start, chunk.end):
        subject = make_mention(document, *found.subject, "PERSON")
        obj = make_mention(document, *found.object, "ORG")
        mentions += subject, obj
        candidates.append(Candidate(subject.id, found.predicate, obj.id, chunk.id, *found.evidence))
    return tuple(mentions), tuple(candidates)


def _records(values: Iterable, kind: type, callback: str) -> tuple:
    if isinstance(values, str | bytes | Mapping) or not isinstance(values, Iterable):
        raise TypeError(f"{callback} must return an iterable of {kind.__name__}, got {values!r}")
    records = tuple(values)
    for value in records:
        if not isinstance(value, kind):
            raise TypeError(f"{callback} must return {kind.__name__} records, got {value!r}")
    return tuple(dict.fromkeys(records))  # One occurrence reported twice is one record.


def _check_mentions(mentions: tuple[Mention, ...], chunk: Chunk) -> None:
    for mention in mentions:
        if mention.doc_id != chunk.doc_id or not (
            chunk.start <= mention.start < mention.end <= chunk.end
        ):
            raise ValueError(f"Invalid mention {mention.id!r} outside chunk {chunk.id!r}")


class _ComposedExtractor(Protocol):
    cache_key: object

    def __call__(self, document: Document, chunk: Chunk) -> Extracted: ...


def compose(entities: EntityCallback, relations: RelationCallback) -> _ComposedExtractor:
    """Join an entity callback and a relation callback into one extractor.

    ``entities(document, chunk)`` returns mentions. ``relations(document, chunk,
    mentions)`` returns candidates whose endpoints are the IDs of those mentions.
    The result has the same signature and records as ``rules`` or any joint
    method, and is checked against the source before it is returned. Models and
    clients belong inside the callbacks::

        def people(document, chunk):
            return [make_mention(document, *span, "PERSON") for span in my_model(chunk.text)]

        extractor = compose(people, my_relations)
    """
    if not callable(entities) or not callable(relations):
        raise TypeError("compose expects two callables: entities and relations")

    def extract(document: Document, chunk: Chunk) -> Extracted:
        mentions = _records(entities(document, chunk), Mention, "entities")
        _check_mentions(mentions, chunk)
        candidates = _records(relations(document, chunk, mentions), Candidate, "relations")
        validate_extraction_rows((document,), (chunk,), mentions, candidates)
        return mentions, candidates

    composed = cast(_ComposedExtractor, extract)
    composed.cache_key = None
    return composed


__all__ = ["RULES_VERSION", "Statement", "compose", "rules", "statements"]
