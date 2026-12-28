"""Shared language tags and English boundaries for chunking and extraction."""

import re


def matches_language(language: str, accepted: str) -> bool:
    """Compare tags without changing source spelling. An en filter also accepts en-GB."""
    tag = language.casefold()
    code = accepted.casefold()
    return tag == code or tag.startswith(code + "-")


PARAGRAPH_END = re.compile(r"\n\s*\n|\r\s*\r|\u2029")
# A period after one of these normally does not end the sentence. The first pattern
# covers initials and acronyms, such as J. or U.S., without the last period.
_ABBREVIATION = re.compile(
    r"(?:[^\W\d_]\.)*[^\W\d_]|ph\.d"
    r"|mrs?|ms|dr|prof|st|mt|ft|gen|col|maj|sgt|capt|lt|cmdr|adm|rev|hon|gov|sen|rep|pres"
    r"|esp|etc|fr|jr|messrs|sr|vs|cf|al|figs?|eq|vol|pp|approx|ca"
    r"|jan|feb|mar|apr|jun|jul|aug|sept?|oct|nov|dec"
)


def is_abbreviation(stem: str) -> bool:
    """Check the token before a possible sentence-final period."""
    return _ABBREVIATION.fullmatch(stem.casefold()) is not None
