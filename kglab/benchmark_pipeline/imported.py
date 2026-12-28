"""Review and compare saved predictions of another system, such as KGGen.

KGGen returns a set of entity names and a set of directed ``(subject, predicate, object)``
tuples. It does not say where in the text they came from. ``load_predictions`` reads such a
result from one JSON object::

    {
      "schema_version": 1,
      "run": {"id": "2026-12-01-a", "system": "kggen", "model": "..."},
      "corpus_digest": "<kglab._shared.records.input_digest(documents)>",
      "entities": ["Acme", "Alice"],
      "relations": [["Alice", "is employed by", "Acme"]]
    }

These fields are required. ``run`` needs ``id`` and ``system`` and can hold any other
detail. ``edges``, the set of predicates, is optional. All strings are kept as they are.

**Descriptive review** works for every loaded file. ``describe()`` counts what is there and
lists what is missing. It never contains a score.

**Comparison as a graph** also needs proof of where each prediction came from. Add these
fields, from the run itself or a documented alignment step::

      "mentions": [{"entity": "Alice", "doc_id": "A", "start": 0, "end": 5,
                    "type": "PERSON", "text": "Alice"}],
      "evidence": [{"relation": ["Alice", "is employed by", "Acme"],
                    "doc_id": "A", "start": 0, "end": 20}],
      "predicates": {"is employed by": "works_at"}

``text`` can be omitted if it equals the entity name. ``predicates`` maps every native
predicate to the vocabulary of the labels. An unchanged name must also be listed. Then::

    pipeline = load_predictions("kggen.json").as_pipeline()
    graph = pipeline.build(dataset.documents)

``as_pipeline`` refuses incomplete or synthetic files and lists the reasons. ``build``
refuses other documents than those of the run, and offsets that do not match the text.
Nothing is ever guessed: no name is searched for in the text, and no evidence, type,
mapping or label is made up.

**For callers.** The pipeline has only ``build(documents) -> Graph``, like any other
whole-pipeline object, so a paired comparison can include it. It has no stage callables or
preparation key, hence stage benchmarks report it as unsupported. Labels come from the
``Dataset`` and are never read from the file.

**Known limitations.**

* The digest proves which documents were used, including their order, sources and metadata.
  It cannot prove that the named system produced the predictions. Everything in ``run`` is
  a claim made by the file.
* ``build`` replays saved results. Its duration says nothing about the speed or cost of the
  original system.
* A cited passage must contain a mention of the subject and of the object. A relation that
  is only supported across sentences needs a passage that covers both.
* The original chunks are unknown, so each document is one chunk in the graph.
* Two native predicates that map to one name become one fact with the evidence of both.
  The native predicates remain in ``relations``.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Mapping
from copy import deepcopy
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, TypeAlias

from kglab._shared.identity import exact_digest
from kglab._shared.records import (
    Candidate,
    Extraction,
    Mention,
    _required,
    _span,
    _unique,
    input_digest,
    make_mention,
)
from kglab._shared.types import Document
from kglab.data.local import _object
from kglab.graph import Graph
from kglab.kg_build.build.assemble import assemble
from kglab.preprocess.local import whole

SCHEMA_VERSION = 1

Relation: TypeAlias = tuple[str, str, str]

_REQUIRED = ("schema_version", "run", "corpus_digest", "entities", "relations")
_OPTIONAL = ("edges", "mentions", "evidence", "predicates", "synthetic", "notice")


@dataclass(frozen=True)
class EntitySpan:
    """Where the file says that an entity is mentioned. ``text`` is the expected slice."""

    entity: str
    doc_id: str
    start: int
    end: int
    type: str | None = None
    text: str | None = None


@dataclass(frozen=True)
class RelationSpan:
    """The passage that the file cites for one native relation."""

    relation: Relation
    doc_id: str
    start: int
    end: int


@dataclass(frozen=True)
class Predictions:
    """One saved run, exactly as the file states it. Create it with :func:`load_predictions`."""

    run: dict[str, Any]
    corpus_digest: str
    entities: tuple[str, ...]
    relations: tuple[Relation, ...]
    mentions: tuple[EntitySpan, ...] = ()
    evidence: tuple[RelationSpan, ...] = ()
    predicates: Mapping[str, str] | None = None
    synthetic: bool = False
    notice: str | None = None
    ignored: tuple[str, ...] = ()
    """Names of other fields in the file, such as scores or labels. They are not used."""

    def missing(self) -> dict[str, list[Any]]:
        """List the predictions that lack a span, type, passage or predicate mapping."""
        spans = {m.entity for m in self.mentions}
        cited = {e.relation for e in self.evidence}
        native = dict.fromkeys(predicate for _, predicate, _ in self.relations)
        return {
            "entity_spans": [name for name in self.entities if name not in spans],
            "entity_types": list(dict.fromkeys(m.entity for m in self.mentions if m.type is None)),
            "relation_evidence": [list(r) for r in self.relations if r not in cited],
            "predicate_mappings": [p for p in native if p not in (self.predicates or {})],
        }

    def describe(self) -> dict[str, Any]:
        """Summarize the file for review, as JSON-safe data without any score."""
        reasons = self._obstacles()
        return {
            "status": "descriptive_only" if reasons else "complete",
            "reasons": reasons,
            "run": deepcopy(self.run),
            "corpus_digest": self.corpus_digest,
            "synthetic": self.synthetic,
            "notice": self.notice,
            "counts": {
                "entities": len(self.entities),
                "relations": len(self.relations),
                "predicates": len({predicate for _, predicate, _ in self.relations}),
                "mentions": len(self.mentions),
                "evidence": len(self.evidence),
            },
            "relations": [list(relation) for relation in self.relations],
            "predicates": None if self.predicates is None else dict(self.predicates),
            "missing": self.missing(),
            "labels": None,
            "ignored_fields": list(self.ignored),
        }

    def as_pipeline(self) -> ImportedPipeline:
        """Return an object with ``build(documents)``.

        Raises:
            ValueError: If the file is synthetic, or lacks a span, type, passage or
                predicate mapping. The message lists what is missing.
        """
        return ImportedPipeline(self)

    def _obstacles(self) -> list[str]:
        reasons = ["the file is marked as synthetic"] if self.synthetic else []
        if not self.entities:
            reasons.append("there are no entities")
        for kind, items in self.missing().items():
            if items:
                more = f" and {len(items) - 3} more" if len(items) > 3 else ""
                shown = ", ".join(map(repr, items[:3]))
                reasons.append(f"missing {kind.replace('_', ' ')} for {shown}{more}")
        loops = [list(r) for r in self.relations if r[0] == r[2]]
        if loops:
            reasons.append(f"a graph cannot relate an entity to itself: {loops[0]!r}")
        return reasons


@dataclass(frozen=True)
class ImportedPipeline:
    """Saved predictions that can take part in a comparison of whole pipelines."""

    predictions: Predictions

    def __post_init__(self) -> None:
        reasons = self.predictions._obstacles()
        if reasons:
            raise ValueError(
                f"Run {self.predictions.run['id']!r} can only be described, not built: "
                + "; ".join(reasons)
            )

    def build(self, documents: Iterable[Document]) -> Graph:
        """Return the saved predictions as a graph of the documents they were made from.

        Raises:
            ValueError: If the documents are not the exact input of the run, or a span
                does not have the stated text.
        """
        saved = self.predictions
        documents = tuple(documents)
        digest = input_digest(documents)
        if digest != saved.corpus_digest:
            raise ValueError(
                f"Run {saved.run['id']!r} used other documents (corpus digest "
                f"{saved.corpus_digest[:12]}, got {digest[:12]}). Text, IDs, order, sources "
                "and metadata must all be equal"
            )
        by_id = {document.doc_id: document for document in documents}
        chunks = {document.doc_id: whole(document) for document in documents}

        mentions: dict[str, Mention] = {}
        owners: dict[str, str] = {}
        located: dict[tuple[str, str], list[Mention]] = defaultdict(list)
        for span in saved.mentions:
            document = _document(by_id, span.doc_id)
            assert span.type is not None  # checked in __post_init__
            mention = make_mention(document, span.start, span.end, span.type)
            expected = span.entity if span.text is None else span.text
            if mention.name != expected:
                raise ValueError(
                    f"Document {span.doc_id!r} has {mention.name!r} at "
                    f"[{span.start}:{span.end}], not {expected!r}"
                )
            if owners.setdefault(mention.id, span.entity) != span.entity:
                raise ValueError(
                    f"{owners[mention.id]!r} and {span.entity!r} claim the same mention at "
                    f"{span.doc_id}[{span.start}:{span.end}]"
                )
            mentions[mention.id] = mention
            located[span.entity, span.doc_id].append(mention)

        assert saved.predicates is not None  # checked in __post_init__
        candidates = []
        for passage in saved.evidence:
            subject, predicate, obj = passage.relation
            document = _document(by_id, passage.doc_id)
            _span(passage.start, passage.end, 0, len(document.content))
            endpoints = []
            for name in (subject, obj):
                inside = [
                    m
                    for m in located[name, passage.doc_id]
                    if passage.start <= m.start and m.end <= passage.end
                ]
                if not inside:
                    raise ValueError(
                        f"The passage {passage.doc_id}[{passage.start}:{passage.end}] cited for "
                        f"{list(passage.relation)!r} has no mention of {name!r}"
                    )
                endpoints.append(min(inside, key=lambda m: (m.start, m.end)).id)
            candidates.append(
                Candidate(
                    endpoints[0],
                    saved.predicates[predicate],
                    endpoints[1],
                    chunks[passage.doc_id][0].id,
                    passage.start,
                    passage.end,
                )
            )

        ids = {name: f"entity:imported:{exact_digest(name)}" for name in saved.entities}
        extraction = Extraction(
            documents,
            tuple(chunk for parts in chunks.values() for chunk in parts),
            tuple(mentions.values()),
            tuple(candidates),
            None,
        )
        snapshot = assemble(extraction, {key: ids[name] for key, name in owners.items()})
        names = {target: name for name, target in ids.items()}
        entities = tuple(
            replace(
                entity,
                name=names[entity.id],
                aliases=tuple({entity.name, *entity.aliases} - {names[entity.id]}),
            )
            for entity in snapshot.entities
        )
        return Graph(replace(snapshot, entities=entities))


def _document(documents: Mapping[str, Document], doc_id: str) -> Document:
    if doc_id not in documents:
        raise ValueError(f"The file cites an unknown document {doc_id!r}")
    return documents[doc_id]


# ── Reading ─────────────────────────────────────────────────────


def load_predictions(path: str | Path) -> Predictions:
    """Read one saved run without changing any name, predicate or direction.

    Raises:
        FileNotFoundError: If *path* does not exist.
        ValueError: If the file is not a JSON object, lacks its run identity, corpus digest
            or schema version, or contradicts itself.
    """
    path = Path(path)
    data = _object(path.read_bytes(), str(path))
    try:
        return _read(data)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{path}: cannot import these predictions: {exc}") from exc


def _read(data: dict[str, Any]) -> Predictions:
    absent = [key for key in _REQUIRED if key not in data]
    if absent:
        raise ValueError(f"missing required fields: {', '.join(absent)}")
    version = data["schema_version"]
    if type(version) is not int or version != SCHEMA_VERSION:
        raise ValueError(f"unsupported schema version {version!r}, expected {SCHEMA_VERSION}")
    run = data["run"]
    if not isinstance(run, dict):
        raise ValueError("run must be an object with 'id' and 'system'")
    for key in ("id", "system"):
        _required(run.get(key, ""), f"run {key}")
    digest = data["corpus_digest"]
    if not isinstance(digest, str) or len(digest) != 64 or set(digest) - set("0123456789abcdef"):
        raise ValueError("corpus_digest must be the SHA-256 returned by input_digest(documents)")

    entities = tuple(_array(data, "entities"))
    for name in entities:
        _required(name, "entity name")
    _unique(entities, "entity name")
    relations = tuple(_relation(row) for row in _array(data, "relations"))
    _unique(relations, "relation")
    known = set(entities)
    for relation in relations:
        for name in (relation[0], relation[2]):
            if name not in known:
                raise ValueError(f"relation {list(relation)!r} uses {name!r}, not an entity")
    native = {predicate for _, predicate, _ in relations}
    if "edges" in data and not native <= set(_array(data, "edges")):
        raise ValueError("edges must list every predicate that a relation uses")

    mentions = tuple(EntitySpan(**_row(row, "mentions")) for row in _array(data, "mentions"))
    for mention in mentions:
        _location(mention)
        if mention.entity not in known:
            raise ValueError(f"mentions refer to {mention.entity!r}, not an entity")
        for value in (mention.type, mention.text):
            if value is not None:
                _required(value, "mention type and text")
    evidence = []
    claimed = set(relations)
    for row in _array(data, "evidence"):
        fields = _row(row, "evidence")
        passage = RelationSpan(**fields | {"relation": _relation(fields.get("relation"))})
        _location(passage)
        if passage.relation not in claimed:
            raise ValueError(f"evidence refers to {list(passage.relation)!r}, not a relation")
        evidence.append(passage)

    predicates = data.get("predicates")
    if predicates is not None:
        if not isinstance(predicates, dict):
            raise ValueError("predicates must map native predicates to label predicates")
        for target in predicates.values():
            _required(target, "mapped predicate")
    if not isinstance(data.get("synthetic", False), bool):
        raise ValueError("synthetic must be true or false")
    return Predictions(
        run=deepcopy(run),
        corpus_digest=digest,
        entities=entities,
        relations=relations,
        mentions=mentions,
        evidence=tuple(evidence),
        predicates=None if predicates is None else dict(predicates),
        synthetic=data.get("synthetic", False),
        notice=data.get("notice"),
        ignored=tuple(sorted(data.keys() - {*_REQUIRED, *_OPTIONAL})),
    )


def _array(data: dict[str, Any], key: str) -> list[Any]:
    value = data.get(key, [])
    if not isinstance(value, list):
        raise ValueError(f"{key} must be a JSON array")
    return value


def _row(row: Any, key: str) -> dict[str, Any]:
    if not isinstance(row, dict):
        raise ValueError(f"every item of {key} must be an object")
    return row


def _relation(row: Any) -> Relation:
    if not isinstance(row, list) or len(row) != 3:
        raise ValueError(f"expected [subject, predicate, object], got {row!r}")
    for value, name in zip(row, ("subject", "predicate", "object"), strict=True):
        _required(value, name)
    return row[0], row[1], row[2]


def _location(span: EntitySpan | RelationSpan) -> None:
    _required(span.doc_id, "document ID")
    if type(span.start) is not int or type(span.end) is not int or not 0 <= span.start < span.end:
        raise ValueError(f"invalid span [{span.start}, {span.end}) in {span.doc_id!r}")


__all__ = [
    "EntitySpan",
    "ImportedPipeline",
    "Predictions",
    "RelationSpan",
    "load_predictions",
]
