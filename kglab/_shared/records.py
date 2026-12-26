"""Version 1 source records, canonical graph snapshots and JSON conversions.

Extraction preserves request order for input_digest. Snapshot sorts documents by
ID after preparation; the original request digest belongs in the run manifest.
Operational metadata is retained on disk and in input digests, but ignored in
semantic comparisons. A document's source (including a URL) is always semantic.
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterable
from copy import deepcopy
from dataclasses import asdict, dataclass, field, replace
from operator import attrgetter
from typing import Any

from kglab._shared.identity import exact_digest
from kglab._shared.types import Document

SCHEMA_VERSION = 1
_STRUCTURAL = {"part_of", "next", "appears_in"}
_OPERATIONAL = {"duration", "duration_seconds", "run_duration_seconds", "timestamp", "machine_path"}


def _semantic(metadata: dict) -> dict:
    return {k: v for k, v in metadata.items() if k not in _OPERATIONAL}


def source_key(doc: Document) -> tuple:
    """Compare replayed inputs and snapshot sources using the same semantic fields."""
    return doc.doc_id, doc.content, doc.source, doc.language, _semantic(doc.metadata)


def _sources(documents: Iterable[Document]) -> tuple:
    return tuple(map(source_key, documents))


def _required(value: str, field_name: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must be a nonempty string")


def _span(start: int | None, end: int | None, lower: int, upper: int) -> None:
    if type(start) is not int or type(end) is not int or not lower <= start < end <= upper:
        raise ValueError(f"Invalid span [{start}, {end}) within [{lower}, {upper})")


def revision(document: Document) -> str:
    """SHA-256 of the original UTF-8 bytes, without Unicode or case normalization."""
    return document.content_revision


def input_digest(documents: Iterable[Document]) -> str:
    """Bind the complete ordered input, independently of the preparation method."""
    return exact_digest([asdict(doc) for doc in documents])


@dataclass(frozen=True)
class Chunk:
    id: str
    doc_id: str
    start: int
    end: int
    text: str


@dataclass(frozen=True)
class Mention:
    id: str
    doc_id: str
    start: int
    end: int
    name: str
    type: str
    external_id: str | None = None


def make_chunk(document: Document, start: int, end: int) -> Chunk:
    _required(document.doc_id, "document ID")
    _span(start, end, 0, len(document.content))
    key = exact_digest([document.doc_id, revision(document), start, end])
    return Chunk(f"chunk:{key}", document.doc_id, start, end, document.content[start:end])


def make_mention(
    document: Document, start: int, end: int, type: str, external_id: str | None = None
) -> Mention:
    """Identify a typed occurrence independently of its chunk or resolution."""
    _required(document.doc_id, "document ID")
    _required(type, "mention type")
    if external_id is not None:
        _required(external_id, "external ID")
    _span(start, end, 0, len(document.content))
    key = exact_digest([document.doc_id, revision(document), start, end, type])
    return Mention(
        f"mention:{key}",
        document.doc_id,
        start,
        end,
        document.content[start:end],
        type,
        external_id,
    )


@dataclass(frozen=True, order=True)
class Candidate:
    subject: str
    predicate: str
    object: str
    chunk_id: str
    start: int
    end: int


@dataclass(frozen=True, eq=False)
class Extraction:
    """The fingerprint is exact_digest of declared preparation settings and versions.

    Include transforms in order, chunker, extractor and effective options. Exclude
    corpus, resolver and store. None marks a producer ineligible for automatic reuse.
    """

    documents: tuple[Document, ...]
    chunks: tuple[Chunk, ...]
    mentions: tuple[Mention, ...]
    candidates: tuple[Candidate, ...]
    fingerprint: str | None

    def __post_init__(self):
        position = attrgetter("doc_id", "start", "end", "id")
        object.__setattr__(self, "documents", tuple(replace(d) for d in self.documents))
        object.__setattr__(self, "chunks", tuple(sorted(self.chunks, key=position)))
        object.__setattr__(self, "mentions", tuple(sorted(self.mentions, key=position)))
        object.__setattr__(self, "candidates", tuple(sorted(self.candidates)))

    def __eq__(self, other):
        if not isinstance(other, Extraction):
            return NotImplemented
        return (
            _sources(self.documents) == _sources(other.documents)
            and self.chunks == other.chunks
            and self.mentions == other.mentions
            and self.candidates == other.candidates
            and self.fingerprint == other.fingerprint
        )


@dataclass(frozen=True)
class Entity:
    id: str
    name: str
    type: str
    aliases: tuple[str, ...] = ()

    def __post_init__(self):
        if isinstance(self.aliases, str):
            raise ValueError("aliases must be a sequence of names")
        object.__setattr__(self, "aliases", tuple(sorted(self.aliases)))


@dataclass(frozen=True)
class Evidence:
    source: str
    chunk_id: str | None = None
    start: int | None = None
    end: int | None = None


@dataclass(frozen=True)
class Fact:
    subject: str
    predicate: str
    object: str
    evidence: tuple[Evidence, ...]

    def __post_init__(self):
        def key(e: Evidence):
            return e.source, e.chunk_id or "", e.start, e.end

        object.__setattr__(self, "evidence", tuple(sorted(self.evidence, key=key)))


@dataclass(frozen=True)
class Snapshot:
    extraction: Extraction
    membership: dict[str, str]
    entities: tuple[Entity, ...]
    facts: tuple[Fact, ...]
    schema_version: int = SCHEMA_VERSION

    def __post_init__(self):
        docs = sorted(self.extraction.documents, key=attrgetter("doc_id"))
        object.__setattr__(self, "extraction", replace(self.extraction, documents=docs))
        object.__setattr__(self, "membership", dict(sorted(self.membership.items())))
        object.__setattr__(self, "entities", tuple(sorted(self.entities, key=attrgetter("id"))))
        triple = attrgetter("subject", "predicate", "object")
        object.__setattr__(self, "facts", tuple(sorted(self.facts, key=triple)))


def _triple(subject: str, predicate: str, obj: str) -> None:
    _required(subject, "subject")
    _required(predicate, "predicate")
    _required(obj, "object")
    if predicate.strip().casefold() in _STRUCTURAL:
        raise ValueError(f"Structural predicate {predicate!r} cannot be a domain fact")


def _unique(values: tuple, name: str) -> None:
    if len(set(values)) != len(values):
        raise ValueError(f"Duplicate {name}")


@dataclass(frozen=True)
class Labels:
    facts: tuple[tuple[str, str, str], ...]
    clusters: dict[str, str]

    def __post_init__(self):
        triples = []
        for fact in self.facts:
            if isinstance(fact, str) or len(fact) != 3:
                raise ValueError("Expected a directed triple")
            _triple(*fact)
            triples.append(tuple(fact))
        _unique(tuple(triples), "label triple")
        for occurrence, key in self.clusters.items():
            _required(occurrence, "occurrence ID")
            _required(key, "reference key")
        object.__setattr__(self, "facts", tuple(sorted(triples)))
        object.__setattr__(self, "clusters", dict(sorted(self.clusters.items())))


@dataclass(frozen=True, eq=False)
class Dataset:
    documents: tuple[Document, ...]
    labels: Labels | None = None
    more_documents: tuple[Document, ...] = ()
    metadata: dict = field(default_factory=dict)

    def __post_init__(self):
        object.__setattr__(self, "documents", tuple(replace(d) for d in self.documents))
        object.__setattr__(self, "more_documents", tuple(replace(d) for d in self.more_documents))
        object.__setattr__(self, "labels", deepcopy(self.labels))
        if not isinstance(self.metadata, dict):
            raise ValueError("Dataset metadata must be a mapping")
        _metadata(self.metadata)
        object.__setattr__(self, "metadata", deepcopy(self.metadata))

    def __eq__(self, other):
        if not isinstance(other, Dataset):
            return NotImplemented
        return (
            _sources(self.documents) == _sources(other.documents)
            and _sources(self.more_documents) == _sources(other.more_documents)
            and self.labels == other.labels
            and _semantic(self.metadata) == _semantic(other.metadata)
        )


def _index(rows, field_name: str, kind: str) -> dict:
    index = {}
    for row in rows:
        key = getattr(row, field_name)
        _required(key, f"{kind} ID")
        if key in index:
            raise ValueError(f"Duplicate or conflicting {kind} ID {key!r}")
        index[key] = row
    return index


def _version(version: object) -> None:
    if type(version) is not int or version != SCHEMA_VERSION:
        raise ValueError(f"Unsupported schema version {version!r}")


def _location(chunks: dict[str, Chunk], chunk_id: str, start: int | None, end: int | None) -> Chunk:
    _required(chunk_id, "chunk ID")
    if chunk_id not in chunks:
        raise ValueError(f"Unknown chunk {chunk_id!r}")
    chunk = chunks[chunk_id]
    _span(start, end, chunk.start, chunk.end)
    return chunk


def _metadata(value: Any) -> None:
    """Reject lossy JSON conversions such as integer keys and NaN."""
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                raise ValueError("Metadata keys must be strings")
            _metadata(item)
    elif isinstance(value, list):
        for item in value:
            _metadata(item)
    elif isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("Metadata numbers must be finite")
    elif value is not None and not isinstance(value, (str, bool, int)):
        raise ValueError("Metadata must contain JSON values")


def validate_document(doc: Document) -> None:
    """Check a source record without constructing a temporary extraction."""
    _required(doc.doc_id, "document ID")
    if not all(isinstance(s, str) for s in (doc.content, doc.source, doc.language)):
        raise ValueError(f"Invalid document fields for {doc.doc_id!r}")
    if not isinstance(doc.metadata, dict):
        raise ValueError("Document metadata must be a mapping")
    _metadata(doc.metadata)


def validate_extraction_rows(
    documents: tuple[Document, ...],
    source_chunks: tuple[Chunk, ...],
    occurrences: tuple[Mention, ...],
    candidates: tuple[Candidate, ...],
) -> tuple[dict[str, Document], dict[str, Chunk], dict[str, Mention]]:
    """Check a full extraction or a single callback result without copying its documents."""
    docs = _index(documents, "doc_id", "document")
    chunks = _index(source_chunks, "id", "chunk")
    mentions = _index(occurrences, "id", "mention")
    if docs.keys() & chunks.keys():
        raise ValueError("Document and chunk IDs collide")
    for doc in documents:
        validate_document(doc)
    for chunk in source_chunks:
        parent = docs.get(chunk.doc_id)
        if parent is None or chunk != make_chunk(parent, chunk.start, chunk.end):
            raise ValueError(f"Invalid chunk ID, document or text for {chunk.id!r}")
    for m in occurrences:
        parent = docs.get(m.doc_id)
        if parent is None or m != make_mention(parent, m.start, m.end, m.type, m.external_id):
            raise ValueError(f"Invalid mention ID, document or name for {m.id!r}")
    _unique(candidates, "candidate")
    for c in candidates:
        _triple(c.subject, c.predicate, c.object)
        chunk = _location(chunks, c.chunk_id, c.start, c.end)
        for key in (c.subject, c.object):
            endpoint = mentions.get(key)
            if endpoint is None or endpoint.doc_id != chunk.doc_id:
                raise ValueError(f"Unknown candidate endpoint {key!r} in {chunk.doc_id!r}")
            _span(endpoint.start, endpoint.end, chunk.start, chunk.end)

    return docs, chunks, mentions


def validate(snapshot: Snapshot | Extraction) -> None:
    """Validate identities, source locations and references before export or reuse."""
    if isinstance(snapshot, Snapshot):
        _version(snapshot.schema_version)
        ext = snapshot.extraction
    elif isinstance(snapshot, Extraction):
        ext = snapshot
    else:
        raise TypeError("Expected Snapshot or Extraction")

    if ext.fingerprint is not None:
        _required(ext.fingerprint, "preparation fingerprint")
    docs, chunks, mentions = validate_extraction_rows(
        ext.documents, ext.chunks, ext.mentions, ext.candidates
    )
    if isinstance(snapshot, Extraction):
        return
    entities = _index(snapshot.entities, "id", "entity")
    if entities.keys() & (docs.keys() | chunks.keys()):
        raise ValueError("Entity and source node IDs collide")
    if snapshot.membership.keys() != mentions.keys():
        raise ValueError("Membership must cover exactly the mention IDs")
    external_ids: dict[str, str] = {}
    external_targets: dict[str, str] = {}
    for key, target in snapshot.membership.items():
        _required(target, "membership target")
        if target not in entities:
            raise ValueError(f"Unknown membership target {target!r}")
        external = mentions[key].external_id
        if external is not None:
            if external_ids.setdefault(target, external) != external:
                raise ValueError(f"Conflicting external IDs for entity {target!r}")
            if external_targets.setdefault(external, target) != target:
                raise ValueError(f"Multiple entities assigned to external ID {external!r}")
    for entity in snapshot.entities:
        _required(entity.name, "entity name")
        _required(entity.type, "entity type")
        _unique(entity.aliases, "alias")
        for alias in entity.aliases:
            _required(alias, "alias")
    seen = set()
    for fact in snapshot.facts:
        triple = (fact.subject, fact.predicate, fact.object)
        _triple(*triple)
        if triple in seen:
            raise ValueError(f"Duplicate fact {triple!r}")
        seen.add(triple)
        if fact.subject not in entities or fact.object not in entities:
            raise ValueError(f"Unknown fact endpoint in {triple!r}")
        if not fact.evidence:
            raise ValueError(f"Missing evidence for {triple!r}")
        _unique(fact.evidence, "evidence")
        for e in fact.evidence:
            _required(e.source, "evidence source")
            if e.chunk_id is None:
                if e.start is not None or e.end is not None:
                    raise ValueError("Manual evidence cannot have offsets")
            elif _location(chunks, e.chunk_id, e.start, e.end).doc_id != e.source:
                raise ValueError("Evidence source must be the chunk's document ID")


def to_record(value: Snapshot | Extraction) -> dict[str, Any]:
    """Encode validated data as plain JSON objects, including nested extraction integrity."""
    validate(value)
    data = asdict(value)
    ext = data["extraction"] if isinstance(value, Snapshot) else data
    ext["schema_version"] = SCHEMA_VERSION
    ext["input_digest"] = exact_digest(ext["documents"])
    # Convert tuples to JSON arrays and return independent, plain containers.
    record: dict[str, Any] = json.loads(json.dumps(data, ensure_ascii=False, allow_nan=False))
    return record


def unique_fields(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    """JSON object hook to reject duplicate fields before one value overwrites another."""
    fields = {}
    for key, value in pairs:
        if key in fields:
            raise ValueError(f"Duplicate JSON field {key!r}")
        fields[key] = value
    return fields


def _arrays(data: dict, *names: str) -> None:
    for name in names:
        if not isinstance(data[name], list):
            raise ValueError(f"{name} must be a JSON array")


def _read_extraction(data: dict) -> Extraction:
    _version(data.get("schema_version"))
    fields = {"documents", "chunks", "mentions", "candidates", "fingerprint"}
    if data.keys() != fields | {"schema_version", "input_digest"}:
        raise ValueError("Invalid extraction fields")
    _arrays(data, "documents", "chunks", "mentions", "candidates")
    ext = Extraction(
        documents=tuple(Document(**d) for d in data["documents"]),
        chunks=tuple(Chunk(**c) for c in data["chunks"]),
        mentions=tuple(Mention(**m) for m in data["mentions"]),
        candidates=tuple(Candidate(**c) for c in data["candidates"]),
        fingerprint=data["fingerprint"],
    )
    if input_digest(ext.documents) != data["input_digest"]:
        raise ValueError("Extraction input digest mismatch")
    return ext


def from_record(cls: type[Snapshot] | type[Extraction], data: dict) -> Snapshot | Extraction:
    """Decode only the two supported schemas. No dynamic class or code loading."""
    if cls is not Snapshot and cls is not Extraction:
        raise TypeError("Expected Snapshot or Extraction")
    result: Snapshot | Extraction
    try:
        if cls is Extraction:
            result = _read_extraction(data)
        else:
            _version(data.get("schema_version"))
            if data.keys() != {"schema_version", "extraction", "membership", "entities", "facts"}:
                raise ValueError("Invalid snapshot fields")
            _arrays(data, "entities", "facts")
            for entity in data["entities"]:
                _arrays(entity, "aliases")
            facts = []
            for row in data["facts"]:
                _arrays(row, "evidence")
                fields = dict(row)
                evidence = tuple(Evidence(**e) for e in fields.pop("evidence"))
                facts.append(Fact(**fields, evidence=evidence))
            result = Snapshot(
                extraction=_read_extraction(data["extraction"]),
                membership=data["membership"],
                entities=tuple(Entity(**e) for e in data["entities"]),
                facts=tuple(facts),
            )
        validate(result)
        return result
    except (AttributeError, TypeError, KeyError) as exc:
        raise ValueError(f"Invalid {cls.__name__} record: {exc}") from exc
