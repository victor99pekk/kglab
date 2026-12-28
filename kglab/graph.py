"""Read and extend a validated graph without changing its source snapshot."""

from __future__ import annotations

from collections.abc import Iterable
from copy import copy
from dataclasses import replace
from os import PathLike
from pathlib import Path
from typing import Protocol

import networkx as nx

from kglab._shared.identity import exact_digest
from kglab._shared.records import (
    Candidate,
    Chunk,
    Entity,
    Evidence,
    Extraction,
    Fact,
    Mention,
    Snapshot,
    revision,
    source_key,
    validate,
)
from kglab.kg_export.snapshot import export_graphml, load_json, save_json, to_networkx

__all__ = ["Graph", "combine_extractions", "restore_manual"]


class _Store(Protocol):
    def save(self, snapshot: Snapshot, *, overwrite: bool = False) -> object: ...
    def load(self) -> Snapshot: ...


class Graph:
    """A snapshot with independent read views and explicit persistence.

    Snapshot construction copies membership and each document, including nested
    metadata. The other records are frozen and contain only immutable values.
    """

    def __init__(self, snapshot: Snapshot):
        if not isinstance(snapshot, Snapshot):
            raise TypeError("Expected a Snapshot")
        self._snapshot = replace(snapshot)
        self.validate()

    @property
    def snapshot(self) -> Snapshot:
        """Return a detached snapshot suitable for further processing."""
        return replace(self._snapshot)

    @property
    def facts(self) -> tuple[Fact, ...]:
        return self._snapshot.facts

    @property
    def entities(self) -> tuple[Entity, ...]:
        return self._snapshot.entities

    def validate(self) -> None:
        validate(self._snapshot)

    def to_networkx(self) -> nx.DiGraph:
        """Build a fresh traversal view, including structural links."""
        return to_networkx(self._snapshot)

    def save(self, target: str | PathLike[str] | _Store, *, overwrite: bool = False) -> object:
        """Save to a JSON path or an injected store and return the writer's result."""
        if isinstance(target, str | PathLike):
            return save_json(self._snapshot, Path(target), overwrite=overwrite)
        if not callable(getattr(target, "save", None)):
            raise TypeError("Expected a JSON path or a store with save(snapshot, overwrite=...).")
        return target.save(self.snapshot, overwrite=overwrite)

    @classmethod
    def load(cls, target: str | PathLike[str] | _Store) -> Graph:
        """Read a complete snapshot from a JSON path or an injected store."""
        if isinstance(target, str | PathLike):
            return cls(load_json(Path(target)))
        if not callable(getattr(target, "load", None)):
            raise TypeError("Expected a JSON path or a store with load().")
        return cls(target.load())

    def export(self, path: str | PathLike[str], *, overwrite: bool = False) -> Path:
        """Write the traversal view as GraphML."""
        return export_graphml(self._snapshot, Path(path), overwrite=overwrite)

    def add_facts(self, facts: Iterable[Fact], *, entities: Iterable[Entity] = ()) -> Graph:
        """Return a graph with reviewed assertions, each citing a manual source.

        An endpoint must already exist or be supplied explicitly. Text evidence
        comes from extraction and survives reviews of the same directed fact.
        """
        nodes = {e.id: e for e in self.entities}
        for entity in entities:
            if not isinstance(entity, Entity):
                raise TypeError("Expected an Entity for each supplied endpoint")
            if nodes.setdefault(entity.id, entity) != entity:
                raise ValueError(f"Conflicting entity definition for {entity.id!r}")

        merged = {(f.subject, f.predicate, f.object): f for f in self.facts}
        updates: dict[tuple[str, str, str], set[Evidence]] = {}
        for fact in facts:
            if not isinstance(fact, Fact):
                raise TypeError("Expected a Fact for each manual assertion")
            key = fact.subject, fact.predicate, fact.object
            if not fact.evidence:
                raise ValueError(f"Missing manual evidence source for {key!r}")
            for citation in fact.evidence:
                if not isinstance(citation, Evidence):
                    raise TypeError("Expected an Evidence record for each manual source")
                if not isinstance(citation.source, str) or not citation.source.strip():
                    raise ValueError(f"Missing manual evidence source for {key!r}")
                if citation.chunk_id is not None:
                    raise ValueError(f"Expected manual evidence without a chunk for {key!r}")
                if citation.start is not None or citation.end is not None:
                    raise ValueError(f"Manual evidence cannot have offsets for {key!r}")
            updates.setdefault(key, set()).update(fact.evidence)

        for key, evidence in updates.items():
            if key in merged:
                evidence.update(merged[key].evidence)
            merged[key] = Fact(*key, tuple(evidence))
        # Snapshot replacement already detaches all mutable records.
        updated = copy(self)
        updated._snapshot = replace(
            self._snapshot, entities=tuple(nodes.values()), facts=tuple(merged.values())
        )
        updated.validate()
        return updated


def _replayed_records(
    extraction: Extraction, ids: set[str]
) -> dict[str, list[Chunk | Mention | Candidate]]:
    """Collect canonical upstream records only for the documents present in both inputs."""
    rows: dict[str, list[Chunk | Mention | Candidate]] = {key: [] for key in ids}
    sources = {}
    for chunk in extraction.chunks:
        if chunk.doc_id in ids:
            rows[chunk.doc_id].append(chunk)
            sources[chunk.id] = chunk.doc_id
    for mention in extraction.mentions:
        if mention.doc_id in ids:
            rows[mention.doc_id].append(mention)
    for candidate in extraction.candidates:
        if candidate.chunk_id in sources:
            rows[sources[candidate.chunk_id]].append(candidate)
    return rows


def combine_extractions(old: Extraction, new: Extraction) -> Extraction:
    """Union compatible upstream records for a full resolution pass.

    A repeated ID must denote the same source and produce the same records.
    Keep its original operational metadata on replay. Distinct IDs retain
    distinct citations even for equal text.
    """
    if not isinstance(old, Extraction) or not isinstance(new, Extraction):
        raise TypeError("Expected two Extractions")
    if old.fingerprint is None or new.fingerprint is None:
        raise ValueError("Unknown preparation fingerprint. Declare stage cache keys or rebuild")
    if old.fingerprint != new.fingerprint:
        raise ValueError("Incompatible preparation fingerprints. Rebuild with the same stages")
    validate(old)
    validate(new)
    documents = {doc.doc_id: doc for doc in old.documents}
    replayed = set()
    for doc in new.documents:
        previous = documents.get(doc.doc_id)
        if previous is None:
            documents[doc.doc_id] = doc
        elif revision(previous) != revision(doc):
            raise ValueError(f"Conflicting text revision for document {doc.doc_id!r}")
        elif exact_digest(source_key(previous)) != exact_digest(source_key(doc)):
            raise ValueError(
                f"Conflicting source, language or metadata for document {doc.doc_id!r}"
            )
        else:
            replayed.add(doc.doc_id)

    chunks, mentions, candidates = new.chunks, new.mentions, new.candidates
    if replayed:
        prior = _replayed_records(old, replayed)
        incoming = _replayed_records(new, replayed)
        for key in sorted(replayed):
            if prior[key] != incoming[key]:
                raise ValueError(f"Conflicting extraction records for document {key!r}")
        chunks = tuple(c for c in new.chunks if c.doc_id not in replayed)
        mentions = tuple(m for m in new.mentions if m.doc_id not in replayed)
        kept = {c.id for c in chunks}
        candidates = tuple(c for c in new.candidates if c.chunk_id in kept)

    # Extraction canonicalizes the three record sequences.
    combined = Extraction(
        tuple(documents[key] for key in sorted(documents)),
        old.chunks + chunks,
        old.mentions + mentions,
        old.candidates + candidates,
        old.fingerprint,
    )
    validate(combined)
    return combined


def restore_manual(previous: Graph, rebuilt: Graph) -> Graph:
    """Replay only the manual part of a graph after resolving its full extraction.

    Preserve standalone entities. A reviewed text endpoint can gain new
    occurrences, but its assignments among old occurrences must be unchanged.
    A custom resolver may otherwise have reused its ID for a different group.
    """
    reviews = []
    endpoints: set[str] = set()
    for fact in previous.facts:
        manual = tuple(e for e in fact.evidence if e.chunk_id is None)
        if manual:
            reviews.append(replace(fact, evidence=manual))
            endpoints.update((fact.subject, fact.object))

    old = previous._snapshot.membership
    current = rebuilt._snapshot.membership
    resolved = set(old.values())
    standalone = tuple(e for e in previous.entities if e.id not in resolved)
    if not standalone and not reviews:
        return rebuilt
    if standalone:
        collisions = {e.id for e in standalone}.intersection(current.values())
        if collisions:
            raise ValueError(f"Resolver reused manual entity ID {min(collisions)!r}")
    for mention, endpoint in old.items():
        target = current.get(mention)
        if target != endpoint and (endpoint in endpoints or target in endpoints):
            raise ValueError(
                f"Resolver changed reviewed endpoint for {mention!r} from {endpoint!r} to {target!r}"
            )
    return rebuilt.add_facts(reviews, entities=standalone)
