"""Deterministic chunkers that cite exact spans of the original document."""

from __future__ import annotations

import re

from kglab._shared.records import Chunk, make_chunk
from kglab._shared.types import Document

_WORD = re.compile(r"\S+")
_PARAGRAPH_END = re.compile(r"\n\s*\n|\r\s*\r|\u2029")
_OPENING = "\"'([{“‘«"
_CLOSING = "\"')]}”’»"
# A period after one of these normally does not end the sentence. The first pattern
# covers initials and acronyms, such as J. or U.S., without the last period.
_ABBREVIATION = re.compile(
    r"(?:[^\W\d_]\.)*[^\W\d_]|ph\.d"
    r"|mrs?|ms|dr|prof|st|mt|ft|gen|col|maj|sgt|capt|lt|cmdr|adm|rev|hon|gov|sen|rep|pres"
    r"|vs|cf|al|figs?|eq|vol|pp|approx|ca"
    r"|jan|feb|mar|apr|jun|jul|aug|sept?|oct|nov|dec"
)


def whole(document: Document) -> tuple[Chunk, ...]:
    """Return the whole document as one chunk, or nothing if it is blank."""
    if not document.content.strip():
        return ()
    return (make_chunk(document, 0, len(document.content)),)


def sentences(document: Document, *, max_words: int = 120) -> tuple[Chunk, ...]:
    """Return one chunk for each English sentence, in document order.

    A blank line always ends a sentence. A single line break does not, since it may
    be a hard wrap. Whitespace between sentences belongs to no chunk. A sentence
    longer than *max_words* whitespace-separated words is cut after every
    *max_words* words, without overlap.

    The rules cover common abbreviations and initials. When a period is ambiguous,
    as in "the U.S. Army", the text stays in one chunk so that no name is cut.

    Raises:
        ValueError: If the document is not English. Use :func:`whole` or another
            chunker for other languages.
    """
    if type(max_words) is not int or max_words < 1:
        raise ValueError(f"max_words must be a positive integer, got {max_words!r}")
    if document.language != "en":
        raise ValueError(
            f"sentences() supports 'en', but document {document.doc_id!r} has language "
            f"{document.language!r}. Use whole() or a chunker for that language"
        )
    text = document.content
    words = [match.span() for match in _WORD.finditer(text)]
    chunks = []
    first = 0
    for index, (_, end) in enumerate(words):
        following = words[index + 1] if index + 1 < len(words) else None
        if (
            following is None
            or index + 1 - first == max_words
            or _PARAGRAPH_END.search(text, end, following[0])
            or _ends_sentence(text[slice(*words[index])], text[slice(*following)])
        ):
            chunks.append(make_chunk(document, words[first][0], end))
            first = index + 1
    return tuple(chunks)


def _ends_sentence(word: str, following: str) -> bool:
    word = word.rstrip(_CLOSING)
    if not word.endswith((".", "!", "?", "…")):
        return False
    start = following.lstrip(_OPENING)[:1]
    if start.islower():
        return False
    if not word.endswith(".") or word.endswith(".."):
        return True
    stem = word[:-1].lstrip(_OPENING).casefold()
    if stem == "no":
        return not start.isdigit()
    return not _ABBREVIATION.fullmatch(stem)
