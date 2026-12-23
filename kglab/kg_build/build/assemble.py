"""Build a canonical snapshot directly from typed source occurrences."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping
from dataclasses import replace

from kglab._shared.records import (
    Entity,
    Evidence,
    Extraction,
    Fact,
    Mention,
    Snapshot,
    validate,
)
from kglab.kg_build.resolve.local import normalized_type


def _entity(target: str, members: list[Mention]) -> Entity:
    if len({normalized_type(m) for m in members}) != 1:
        raise ValueError(f"Conflicting types for entity {target!r}")
    # Prefer the longest attested spelling, breaking ties by original text and type.
    label = min(members, key=lambda m: (-len(m.name), m.name, m.type))
    aliases = {m.name for m in members} - {label.name}
    return Entity(target, label.name, label.type, tuple(aliases))


def assemble(extraction: Extraction, membership: Mapping[str, str]) -> Snapshot:
    """Resolve each candidate once and union citations by directed triple.

    A shared passage in overlapping chunks has one occurrence per typed span
    and a separate citation for each supporting chunk. Self-merges are unsupported.
    """
    # Collapse only identical sightings. Conflicting records still reach validation.
    extraction = replace(
        extraction,
        mentions=tuple(dict.fromkeys(extraction.mentions)),
        candidates=tuple(dict.fromkeys(extraction.candidates)),
    )
    validate(extraction)
    if not isinstance(membership, Mapping):
        raise TypeError("Resolver must return a mapping from mention IDs to entity IDs")
    assignments = dict(membership)
    if assignments.keys() != {m.id for m in extraction.mentions}:
        raise ValueError("Membership must cover exactly the mention IDs")

    groups: dict[str, list[Mention]] = defaultdict(list)
    external_targets: dict[str, str] = {}
    for mention in extraction.mentions:
        target = assignments[mention.id]
        if not isinstance(target, str) or not target.strip():
            raise ValueError(f"Expected one nonempty entity ID for {mention.id!r}")
        external = mention.external_id
        if external is not None and external_targets.setdefault(external, target) != target:
            raise ValueError(f"Multiple entities assigned to external ID {external!r}")
        groups[target].append(mention)
    entities = tuple(_entity(target, members) for target, members in groups.items())

    sources = {chunk.id: chunk.doc_id for chunk in extraction.chunks}
    citations: dict[tuple[str, str, str], set[Evidence]] = defaultdict(set)
    for candidate in extraction.candidates:
        subject = assignments[candidate.subject]
        obj = assignments[candidate.object]
        if subject == obj:
            raise ValueError(f"Unsupported self-merge for candidate {candidate!r}")
        citations[subject, candidate.predicate, obj].add(
            Evidence(
                sources[candidate.chunk_id], candidate.chunk_id, candidate.start, candidate.end
            )
        )
    facts = tuple(Fact(*key, tuple(evidence)) for key, evidence in citations.items())
    snapshot = Snapshot(extraction, assignments, entities, facts)
    validate(snapshot)
    return snapshot
