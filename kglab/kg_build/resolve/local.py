"""Deterministic occurrence resolution, independent of the legacy greedy resolver."""

from __future__ import annotations

import unicodedata

from kglab._shared.identity import entity_id
from kglab._shared.records import Mention


def normalized_type(mention: Mention) -> str:
    """Check that the occurrence can participate in a domain entity."""
    if not isinstance(mention, Mention):
        raise TypeError("Expected a Mention for entity resolution")
    kind = " ".join(unicodedata.normalize("NFKC", mention.type).split()).casefold()
    if not kind or kind in {"chunk", "document"}:
        raise ValueError(f"Invalid entity type {mention.type!r} for {mention.id!r}")
    return kind


def exact(mentions: tuple[Mention, ...]) -> dict[str, str]:
    """Group by case-sensitive external ID when supplied, otherwise normalized type/name.

    Unidentified namesakes remain separate from identified ones. Repeated sightings
    of the same typed occurrence must agree, including its external ID.
    """
    seen: dict[str, Mention] = {}
    membership = {}
    types: dict[str, str] = {}
    for mention in mentions:
        kind = normalized_type(mention)
        if seen.setdefault(mention.id, mention) != mention:
            raise ValueError(f"Conflicting mention records for {mention.id!r}")
        if mention.external_id is None:
            target = entity_id(mention.type, mention.name)
        else:
            target = f"entity:external:{mention.external_id}"
        if types.setdefault(target, kind) != kind:
            raise ValueError(f"Conflicting types for entity {target!r}")
        membership[mention.id] = target
    return dict(sorted(membership.items()))
