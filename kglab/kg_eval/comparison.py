"""Score a snapshot against labels, and explain what changed between two snapshots.

Entities are compared by the source occurrences they contain, never by their IDs or
names. An occurrence is one typed span of one document revision (its mention ID).
Results are plain JSON-safe dictionaries in source order.

How :func:`score` counts:

- Labels are treated as complete for the scored snapshot. Every domain entity and
  fact is therefore in scope, including those from manual evidence or from documents
  without labels. Score the graph of the labeled documents only.
- Predicted entities and reference keys are paired one to one, maximizing the number
  of shared labeled occurrences. On a tie, pairs whose first shared occurrence comes
  earlier in the sources are preferred. Unpaired entities are extra, unpaired keys missing.
- A label whose occurrence was not predicted is missing. This includes a predicted
  span with other boundaries or another type: it earns no partial credit, so it
  counts once as missing and once as unlabeled. ``mentions["ambiguous"]`` is the number
  of predicted occurrences that overlap another one. Each is still judged on its own.
- A reference key that is used by a labeled fact but has no labeled occurrence cannot
  be aligned. It is listed under ``entities["unsupported"]`` and counts as missing,
  as does its fact.
- Facts are a set of directed triples with verbatim predicates. More evidence for a
  fact never earns more credit. Structural links are not facts.
- Resolution compares pairs of labeled occurrences. A pair that cannot be formed since
  an occurrence was not extracted is a false negative, also reported as
  ``not_extracted``. Pairs with an unlabeled occurrence are not eligible.

Every scored section has a ``status``. Undefined rates are None, not zero:

- ``no_labels``: descriptive results only.
- ``no_predictions``: nothing predicted against nonempty labels. Recall and F1 are 0.
- ``no_reference``: something predicted, but the labels contain nothing to find.
- ``nothing_to_score``, or ``no_eligible_pairs`` for resolution: both sides are empty.
- ``scored``: both sides are nonempty.

Known limitations:

- Because labels are treated as complete, correct entities and facts from unlabeled
  documents count as errors and lower precision.
- Matching slows down when a resolver is very noisy, because entities then overlap in
  large tangled groups. With 2,000 documents and half of the mentions reassigned at
  random, :func:`score` took 1.3 s and :func:`differences` 1.8 s, against 0.03 s and
  0.06 s with none reassigned.
- If the text of a document changed under the same ID, :func:`differences` pairs its
  occurrences by name and order. The affected records are marked ambiguous.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Hashable, Iterable, Iterator, Mapping
from math import comb
from typing import Any

import networkx as nx

from kglab._shared.records import (
    Evidence,
    Fact,
    Labels,
    Mention,
    Snapshot,
    revision,
    validate,
)

__all__ = ["score", "differences"]

_KINDS = (
    "document_changed",
    "source_changed",
    "span_changed",
    "merge",
    "split",
    "endpoints_changed",
    "fact_lost",
    "fact_gained",
    "evidence_changed",
    "entity_lost",
    "entity_gained",
)


class _View:
    """Lookups over one validated snapshot, ordered by source position instead of ID."""

    def __init__(self, snapshot: Snapshot):
        if not isinstance(snapshot, Snapshot):
            raise TypeError(f"Expected a Snapshot, got {type(snapshot).__name__}")
        validate(snapshot)
        self.snapshot = snapshot
        self.documents = {doc.doc_id: doc for doc in snapshot.extraction.documents}
        self.entities = {entity.id: entity for entity in snapshot.entities}
        self.members: dict[str, list[Mention]] = defaultdict(list)
        for mention in snapshot.extraction.mentions:
            self.members[snapshot.membership[mention.id]].append(mention)
        manual = sorted(
            (entity.name, entity.type, entity.id)
            for entity in snapshot.entities
            if entity.id not in self.members
        )
        self.rank = {key: i for i, key in enumerate([*self.members, *(m[2] for m in manual)])}
        self.facts = sorted(
            snapshot.facts, key=lambda f: (self.rank[f.subject], self.rank[f.object], f.predicate)
        )

    def entity(self, key: str) -> dict[str, Any]:
        entity = self.entities[key]
        return {"id": key, "name": entity.name, "type": entity.type}

    def fact(self, fact: Fact) -> dict[str, Any]:
        return {
            "subject": self.entity(fact.subject),
            "predicate": fact.predicate,
            "object": self.entity(fact.object),
        }

    def citations(self, evidence: Iterable[Evidence]) -> list[dict[str, Any]]:
        """Distinct cited passages. Overlapping chunks can cite the same passage twice."""
        return [
            {
                "source": source,
                "start": start,
                "end": end,
                "text": None if start is None else self.documents[source].content[start:end],
            }
            for source, start, end in dict.fromkeys((e.source, e.start, e.end) for e in evidence)
        ]


def _occurrence(mention: Mention) -> dict[str, Any]:
    return {
        "source": mention.doc_id,
        "start": mention.start,
        "end": mention.end,
        "text": mention.name,
        "type": mention.type,
    }


def _pair_up(overlap: Mapping[tuple[Any, Any], int]) -> dict[Any, Any]:
    """Pair left and right keys one to one with maximum total overlap.

    Among equally good pairings, edges listed earlier in *overlap* are preferred. Keys
    are replaced by their order of appearance, so their values never affect the result.
    """
    lefts = list(dict.fromkeys(left for left, _ in overlap))
    rights = list(dict.fromkeys(right for _, right in overlap))
    left_number = {key: i for i, key in enumerate(lefts)}
    right_number = {key: -i - 1 for i, key in enumerate(rights)}
    graph = nx.Graph()
    graph.add_edges_from((left_number[left], right_number[right]) for left, right in overlap)
    component = {
        node: i for i, nodes in enumerate(nx.connected_components(graph)) for node in nodes
    }
    groups: dict[int, list[tuple[int, int, int]]] = defaultdict(list)
    for (left, right), size in overlap.items():
        node = left_number[left]
        groups[component[node]].append((node, right_number[right], size))

    pairs = {}
    for edges in groups.values():
        if len({e[0] for e in edges}) == 1 or len({e[1] for e in edges}) == 1:
            matching = [max(edges, key=lambda e: e[2])[:2]]
        else:
            # All preferences together weigh less than one overlap. Squares favor taking the
            # first and last of four edges over the middle two, which plain ranks would tie.
            count = len(edges)
            weighted = nx.Graph()
            weighted.add_weighted_edges_from(
                (left, right, size * (count**3 + 1) + (count - i) ** 2)
                for i, (left, right, size) in enumerate(edges)
            )
            matching = nx.max_weight_matching(weighted)
        for pair in matching:
            right, left = sorted(pair)
            pairs[lefts[left]] = rights[-right - 1]
    return pairs


# ── Scoring ─────────────────────────────────────────────────────


def _rates(tp: int, fp: int, fn: int, empty: str = "nothing_to_score") -> dict[str, Any]:
    predicted, reference = tp + fp, tp + fn
    if predicted and reference:
        status = "scored"
    elif reference:
        status = "no_predictions"
    else:
        status = "no_reference" if predicted else empty
    return {
        "status": status,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": tp / predicted if predicted else None,
        "recall": tp / reference if reference else None,
        "f1": 2 * tp / (predicted + reference) if predicted or reference else None,
    }


def _unlabeled() -> dict[str, Any]:
    return {**dict.fromkeys(_rates(0, 0, 0)), "status": "no_labels"}


def _overlapping(mentions: tuple[Mention, ...]) -> int:
    """Count occurrences that share text with another, given mentions in source order."""
    count = 0
    doc_id, reach = None, 0
    for i, mention in enumerate(mentions):
        if mention.doc_id != doc_id:
            doc_id, reach = mention.doc_id, 0
        following = mentions[i + 1] if i + 1 < len(mentions) else None
        count += mention.start < reach or (
            following is not None and following.doc_id == doc_id and following.start < mention.end
        )
        reach = max(reach, mention.end)
    return count


def _describe(view: _View) -> dict[str, Any]:
    """Counts and structural facts about the graph. None of these measure correctness."""
    snapshot, ext = view.snapshot, view.snapshot.extraction
    links = nx.Graph()
    links.add_nodes_from(view.entities)
    links.add_edges_from((f.subject, f.object) for f in snapshot.facts)
    return {
        "counts": {
            "documents": len(ext.documents),
            "chunks": len(ext.chunks),
            "mentions": len(ext.mentions),
            "entities": len(snapshot.entities),
            "facts": len(snapshot.facts),
            "evidence": sum(len(f.evidence) for f in snapshot.facts),
            "evidence_spans": sum(
                len({(e.source, e.start, e.end) for e in f.evidence}) for f in snapshot.facts
            ),
        },
        "structure": {
            "documents_without_mentions": len(ext.documents)
            - len({m.doc_id for m in ext.mentions}),
            "entities_without_mentions": len(view.entities) - len(view.members),
            "entities_without_facts": nx.number_of_isolates(links),
            "facts_with_manual_evidence": sum(
                any(e.chunk_id is None for e in f.evidence) for f in snapshot.facts
            ),
            "connected_components": nx.number_connected_components(links),
        },
    }


def score(snapshot: Snapshot, labels: Labels | None = None) -> dict[str, Any]:
    """Describe a snapshot and, given labels, score its mentions, entities, facts and merges.

    ``counts`` and ``structure`` are always present and descriptive. ``evidence`` counts
    citations and ``evidence_spans`` ignores repeats of a passage in overlapping chunks.
    The sections ``mentions``, ``entities``, ``facts`` and ``resolution`` always have
    ``status, tp, fp, fn, precision, recall, f1``. With labels they also list the errors
    behind the numbers. There is deliberately no overall score. See the module
    documentation for the counting rules.
    """
    if labels is not None and not isinstance(labels, Labels):
        raise TypeError(f"Expected Labels or None, got {type(labels).__name__}")
    view = _View(snapshot)
    result = _describe(view)
    if labels is None:
        return result | {
            name: _unlabeled() for name in ("mentions", "entities", "facts", "resolution")
        }

    mentions = snapshot.extraction.mentions
    membership = snapshot.membership
    # Occurrences shared by each (entity, reference key), in source order.
    shared: dict[tuple[str, str], list[Mention]] = defaultdict(list)
    for mention in mentions:
        if mention.id in labels.clusters:
            shared[membership[mention.id], labels.clusters[mention.id]].append(mention)
    missed = [
        {"occurrence": occurrence, "reference": key}
        for occurrence, key in labels.clusters.items()
        if occurrence not in membership
    ]
    found = len(labels.clusters) - len(missed)
    result["mentions"] = _rates(found, len(mentions) - found, len(missed)) | {
        "missing": missed,
        "ambiguous": _overlapping(mentions),
    }

    aligned = _pair_up({pair: len(members) for pair, members in shared.items()})
    supported = set(labels.clusters.values())
    unsupported = {key for s, _, o in labels.facts for key in (s, o)} - supported
    references = supported | unsupported
    result["entities"] = _rates(
        len(aligned), len(view.entities) - len(aligned), len(references) - len(aligned)
    ) | {
        "aligned": [
            {"entity": view.entity(key), "reference": aligned[key]}
            for key in view.rank
            if key in aligned
        ],
        "extra": [view.entity(key) for key in view.rank if key not in aligned],
        "missing": sorted(references - set(aligned.values())),
        "unsupported": sorted(unsupported),
    }

    # The one-to-one alignment keeps distinct predicted triples distinct.
    gold = set(labels.facts)
    correct, extra = set(), []
    for fact in view.facts:
        triple = (aligned.get(fact.subject), fact.predicate, aligned.get(fact.object))
        if triple in gold:
            correct.add(triple)
        else:
            extra.append(
                view.fact(fact)
                | {"reference": list(triple), "evidence": view.citations(fact.evidence)}
            )
    result["facts"] = _rates(len(correct), len(extra), len(gold) - len(correct)) | {
        "extra": extra,
        "missing": [list(triple) for triple in labels.facts if triple not in correct],
    }
    result["resolution"] = _resolution(view, labels, shared)
    return result


def _resolution(
    view: _View, labels: Labels, shared: Mapping[tuple[str, str], list[Mention]]
) -> dict[str, Any]:
    """Count occurrence pairs from cluster sizes, without enumerating the pairs."""
    by_entity: dict[str, list[tuple[str, list[Mention]]]] = defaultdict(list)
    by_key: dict[str, list[tuple[str, list[Mention]]]] = defaultdict(list)
    for (entity, key), members in shared.items():
        by_entity[entity].append((key, members))
        by_key[key].append((entity, members))

    def within(groups: Mapping[str, list[tuple[str, list[Mention]]]]) -> int:
        return sum(comb(sum(len(m) for _, m in parts), 2) for parts in groups.values())

    tp = sum(comb(len(members), 2) for members in shared.values())
    reference = sum(comb(n, 2) for n in Counter(labels.clusters.values()).values())
    return _rates(tp, within(by_entity) - tp, reference - tp, "no_eligible_pairs") | {
        "not_extracted": reference - within(by_key),
        "merges": [
            {
                "entity": view.entity(entity),
                "references": [
                    {"reference": key, "occurrences": [_occurrence(m) for m in members]}
                    for key, members in parts
                ],
            }
            for entity, parts in by_entity.items()
            if len(parts) > 1
        ],
        "splits": [
            {
                "reference": key,
                "entities": [
                    {
                        "entity": view.entity(entity),
                        "occurrences": [_occurrence(m) for m in members],
                    }
                    for entity, members in parts
                ],
            }
            for key, parts in by_key.items()
            if len(parts) > 1
        ],
    }


# ── Differences ─────────────────────────────────────────────────

# A cited passage: its source with offsets, or with its text if the document changed.
_Passage = tuple[Hashable, ...]


def _overlaps(left: Iterable[tuple], right: Iterable[tuple]) -> Iterator[tuple[tuple, tuple, int]]:
    """Yield overlapping ``(document, start, end, ...)`` items and their shared length."""
    events = [(item, 0) for item in left] + [(item, 1) for item in right]
    active: tuple[list[tuple], list[tuple]] = ([], [])
    for item, side in sorted(events):
        doc_id, start, end = item[:3]
        others = active[1 - side]
        others[:] = [other for other in others if other[0] == doc_id and other[2] > start]
        for other in others:
            pair = (other, item) if side else (item, other)
            yield *pair, min(end, other[2]) - start
        active[side].append(item)


class _Alignment:
    """Correspondence between the occurrences, entities and passages of two snapshots."""

    def __init__(self, before: _View, after: _View):
        self.before, self.after = before, after
        self.changed = {
            key
            for key in before.documents.keys() & after.documents.keys()
            if revision(before.documents[key]) != revision(after.documents[key])
        }
        self.moved = self._moved_mentions()
        links = self._links()
        self.entities = _pair_up({pair: weight for pair, (weight, _) in links.items()})
        self.links = {pair: exact for pair, (_, exact) in links.items()}
        self.targets: dict[str, list[str]] = defaultdict(list)
        self.origins: dict[str, list[str]] = defaultdict(list)
        for old, new in self.links:
            self.targets[old].append(new)
            self.origins[new].append(old)
        # Entities known only through a changed span, or by name for manual ones.
        self.unsure_before = set(self.targets) - {old for (old, _), ok in self.links.items() if ok}
        self.unsure_after = set(self.origins) - {new for (_, new), ok in self.links.items() if ok}

    def _moved_mentions(self) -> dict[str, str]:
        """Pair remaining occurrences whose span, type or document text changed."""
        mentions: list[dict[str, Mention]] = []
        for view, other in ((self.before, self.after), (self.after, self.before)):
            known = other.snapshot.membership
            rest = (m for m in view.snapshot.extraction.mentions if m.id not in known)
            mentions.append({m.id: m for m in rest})
        # Offsets of different texts are not comparable. Pair the n-th equal name instead.
        named: list[dict[tuple, list[str]]] = [defaultdict(list), defaultdict(list)]
        spans: list[list[tuple]] = [[], []]
        for side, rows in enumerate(mentions):
            for m in rows.values():
                if m.doc_id in self.changed:
                    named[side][m.doc_id, m.type, m.name].append(m.id)
                else:
                    spans[side].append((m.doc_id, m.start, m.end, m.id))
        moved = _pair_up({(a[3], b[3]): size for a, b, size in _overlaps(*spans)})
        for key, ids in named[0].items():
            moved.update(zip(ids, named[1].get(key, ()), strict=False))
        return {key: moved[key] for key in mentions[0] if key in moved}

    def _links(self) -> dict[tuple[str, str], tuple[int, bool]]:
        """Weigh each entity pair, and tell whether an unchanged occurrence supports it."""
        old, new = self.before.snapshot, self.after.snapshot
        exact: Counter[tuple[str, str]] = Counter()
        inexact: Counter[tuple[str, str]] = Counter()
        pairs: dict[tuple[str, str], None] = {}
        for mention in old.extraction.mentions:
            target = mention.id if mention.id in new.membership else self.moved.get(mention.id)
            if target is None:
                continue
            pair = old.membership[mention.id], new.membership[target]
            pairs[pair] = None
            (exact if target == mention.id else inexact)[pair] += 1
        # Any number of changed spans weighs less than one unchanged occurrence.
        unit = len(old.extraction.mentions) + 1
        links = {p: (exact[p] * unit + inexact[p], exact[p] > 0) for p in pairs}
        links.update(dict.fromkeys(self._manual_links(pairs), (1, False)))
        return links

    def _manual_links(self, pairs: Iterable[tuple[str, str]]) -> Iterator[tuple[str, str]]:
        """Pair entities without occurrences by type and name, if that is unambiguous."""
        linked = [set(side) for side in zip(*pairs, strict=True)] or [set(), set()]
        named: list[dict[tuple[str, str], list[str]]] = [defaultdict(list), defaultdict(list)]
        for side, view in enumerate((self.before, self.after)):
            for key in view.rank:
                if key not in linked[side]:
                    entity = view.entities[key]
                    named[side][entity.type, entity.name].append(key)
        for name, old in named[0].items():
            new = named[1].get(name, [])
            if len(old) == len(new) == 1:
                candidates = [(old[0], new[0])]
            else:
                kept = set(new)
                candidates = [(key, key) for key in old if key in kept]
            for left, right in candidates:
                # Two sets of occurrences with nothing in common are not one entity.
                if left not in self.before.members or right not in self.after.members:
                    yield left, right

    def passages(self, view: _View, fact: Fact) -> dict[_Passage, Evidence]:
        """Index evidence by cited passage, ignoring which chunk it was read from."""
        found: dict[_Passage, Evidence] = {}
        # Chunk IDs do not define passage order. Count repeated identical text once
        # per distinct span, even when overlapping chunks cite the same occurrence.
        changed: dict[tuple[str, int, int], Evidence] = {}
        for e in fact.evidence:
            if e.start is not None and e.end is not None and e.source in self.changed:
                changed.setdefault((e.source, e.start, e.end), e)
            else:
                found.setdefault((e.source, e.start, e.end), e)
        occurrences: Counter[tuple[str, str]] = Counter()
        for (source, start, end), citation in sorted(changed.items()):
            text = view.documents[source].content[start:end]
            key = (source, text)
            found[source, text, occurrences[key]] = citation
            occurrences[key] += 1
        return found


def _where(occurrences: list[dict[str, Any]]) -> str:
    first = occurrences[0]
    more = f" and {len(occurrences) - 1} more" if len(occurrences) > 1 else ""
    span = "" if first["start"] is None else f"[{first['start']}:{first['end']}]"
    return f"{first['source']}{span}{more}"


def _phrase(fact: dict[str, Any]) -> str:
    return f"{fact['subject']['name']} {fact['predicate']} {fact['object']['name']}"


def _record(kind: str, ambiguous: bool, summary: str, before: Any, after: Any, **extra: Any):
    return {
        "kind": kind,
        "ambiguous": ambiguous,
        "summary": summary,
        "before": before,
        "after": after,
        **extra,
    }


def differences(before: Snapshot, after: Snapshot) -> list[dict[str, Any]]:
    """Explain how *after* differs from *before*, aligned by source occurrences.

    Each record has ``kind``, ``ambiguous``, a one-line ``summary``, ``before`` and
    ``after``. Offsets refer to the snapshot of that side. The kinds, in output order:

    - ``document_changed``: one ID has different text. ``before`` and ``after`` are revisions.
    - ``source_changed`` lists which source fields changed without copying their values.
    - ``span_changed``: an occurrence has other boundaries or another type.
    - ``merge`` and ``split``: entities that share occurrences with several entities on
      the other side. The parts list the occurrences that moved.
    - ``endpoints_changed``: a passage supports the same predicate with other entities,
      due to a merge, a split, a replaced endpoint or a reversed direction. ``changed``
      names the endpoints and ``evidence`` lists the shared passages in *after*.
    - ``fact_lost`` and ``fact_gained``, with their ``evidence``.
    - ``evidence_changed``: passages ``lost`` and ``gained`` by a fact that remains,
      apart from those that only moved with a merge or split.
    - ``entity_lost`` and ``entity_gained``, with their ``occurrences``.

    ``ambiguous`` is True where the alignment is a guess: spans, types or document text
    changed, or an entity without occurrences was matched by name. Renamed entity IDs
    and other chunks around the same passage are not differences.
    """
    old, new = _View(before), _View(after)
    alignment = _Alignment(old, new)
    records = [
        *_source_changes(alignment),
        *_cluster_changes(alignment),
        *_fact_changes(alignment),
    ]
    order = {kind: i for i, kind in enumerate(_KINDS)}
    return sorted(records, key=lambda record: order[record["kind"]])


def _source_changes(alignment: _Alignment) -> Iterator[dict[str, Any]]:
    old, new = alignment.before, alignment.after
    for key, previous in old.documents.items():
        current = new.documents.get(key)
        if current is None:
            continue
        fields = []
        if previous.source != current.source:
            fields.append("source")
        if previous.metadata.get("url") != current.metadata.get("url"):
            fields.append("url")
        if fields:
            yield _record(
                "source_changed",
                False,
                f"Source details changed for document {key} ({', '.join(fields)})",
                {"source": key},
                {"source": key},
                changed=fields,
            )
    for key in sorted(alignment.changed):
        yield _record(
            "document_changed",
            True,
            f"The text of document {key} changed",
            {"source": key, "revision": revision(old.documents[key])},
            {"source": key, "revision": revision(new.documents[key])},
        )
    mentions = {m.id: m for m in new.snapshot.extraction.mentions}
    for mention in old.snapshot.extraction.mentions:
        if mention.id in alignment.moved and mention.doc_id not in alignment.changed:
            left = _occurrence(mention)
            right = _occurrence(mentions[alignment.moved[mention.id]])
            yield _record(
                "span_changed",
                True,
                f"{left['text']!r} ({left['type']}) at {_where([left])} became "
                f"{right['text']!r} ({right['type']}) at {_where([right])}",
                left,
                right,
            )


def _cluster_changes(alignment: _Alignment) -> Iterator[dict[str, Any]]:
    old, new = alignment.before, alignment.after
    # Occurrences behind each link, with the offsets of the side that has several parts.
    moved: dict[tuple[str, str], list[tuple[str, str]]] = defaultdict(list)
    for key, owner in old.snapshot.membership.items():
        target = key if key in new.snapshot.membership else alignment.moved.get(key)
        if target is not None:
            moved[owner, new.snapshot.membership[target]].append((key, target))

    for kind, whole, parts, groups in (
        ("merge", new, old, alignment.origins),
        ("split", old, new, alignment.targets),
    ):
        side = 0 if kind == "merge" else 1
        mentions = {m.id: m for m in parts.snapshot.extraction.mentions}
        for key in whole.rank:
            sources = sorted(groups.get(key, ()), key=parts.rank.__getitem__)
            if len(sources) < 2:
                continue
            pairs = [(part, key) if kind == "merge" else (key, part) for part in sources]
            pieces = []
            for part, pair in zip(sources, pairs, strict=True):
                rows = sorted(
                    (mentions[ids[side]] for ids in moved[pair]),
                    key=lambda m: (m.doc_id, m.start, m.end, m.type),
                )
                pieces.append(parts.entity(part) | {"occurrences": [_occurrence(m) for m in rows]})
            joined = whole.entity(key)
            names = ", ".join(f"{p['name']!r} ({_where(p['occurrences'])})" for p in pieces)
            ambiguous = not all(alignment.links[pair] for pair in pairs)
            if kind == "merge":
                summary = f"{names} became one entity {joined['name']!r}"
                yield _record(kind, ambiguous, summary, pieces, [joined])
            else:
                summary = f"{joined['name']!r} became {len(pieces)} entities: {names}"
                yield _record(kind, ambiguous, summary, [joined], pieces)

    for kind, view, linked in (
        ("entity_lost", old, alignment.targets),
        ("entity_gained", new, alignment.origins),
    ):
        for key in view.rank:
            if key in linked:
                continue
            entity = view.entity(key)
            occurrences = [_occurrence(m) for m in view.members.get(key, ())]
            place = _where(occurrences) if occurrences else "no source occurrence"
            summary = f"{'Lost' if view is old else 'Gained'} entity {entity['name']!r} ({place})"
            sides = (entity, None) if view is old else (None, entity)
            yield _record(kind, False, summary, *sides, occurrences=occurrences)


def _fact_changes(alignment: _Alignment) -> Iterator[dict[str, Any]]:
    old, new = alignment.before, alignment.after
    aligned, links = alignment.entities, alignment.links
    old_facts, new_facts = old.facts, new.facts
    old_cited = [alignment.passages(old, f) for f in old_facts]
    new_cited = [alignment.passages(new, f) for f in new_facts]

    # Facts are referred to by their position in source order from here on.
    position = {(f.subject, f.predicate, f.object): j for j, f in enumerate(new_facts)}
    same = {}
    for i, fact in enumerate(old_facts):
        triple = (aligned.get(fact.subject), fact.predicate, aligned.get(fact.object))
        if triple in position:
            same[i] = position[triple]
    kept = set(same.values())

    def index(facts: list[Fact], cited: list[dict[_Passage, Evidence]], keep: Iterable[int]):
        found: dict[tuple[str, _Passage], list[int]] = defaultdict(list)
        for i in keep:
            for passage in cited[i]:
                found[facts[i].predicate, passage].append(i)
        return found

    def linked(i: int, j: int) -> bool:
        a, b = old_facts[i], new_facts[j]
        return (a.subject, b.subject) in links and (a.object, b.object) in links

    # 1. A merge or split carried the claim to another entity. Several facts can meet in one.
    by_old = index(old_facts, old_cited, range(len(old_facts)))
    by_new = index(new_facts, new_cited, range(len(new_facts)))
    carried: set[tuple[int, int]] = set()
    for i, fact in enumerate(old_facts):
        if i not in same:
            for passage in old_cited[i]:
                near = by_new.get((fact.predicate, passage), ())
                carried.update((i, j) for j in near if linked(i, j))
    for j, fact in enumerate(new_facts):
        if j not in kept:
            for passage in new_cited[j]:
                near = by_old.get((fact.predicate, passage), ())
                carried.update((i, j) for i in near if linked(i, j))
    done_old = same.keys() | {i for i, _ in carried}
    done_new = kept | {j for _, j in carried}

    # 2. The same passage now names one other entity, or the opposite direction.
    by_new = index(new_facts, new_cited, (j for j in range(len(new_facts)) if j not in done_new))
    for i, fact in enumerate(old_facts):
        if i in done_old:
            continue
        subject, obj = aligned.get(fact.subject), aligned.get(fact.object)
        best = None
        for passage in old_cited[i]:
            for j in by_new.get((fact.predicate, passage), ()):
                if j in done_new:
                    continue
                other = new_facts[j]
                swapped = (obj, subject) == (other.subject, other.object)
                if swapped or subject == other.subject or obj == other.object:
                    rank = (not swapped, j)
                    best = rank if best is None else min(best, rank)
        if best is not None:
            carried.add((i, best[1]))
            done_old.add(i)
            done_new.add(best[1])

    def unsure(view: _View, fact: Fact, evidence: Iterable[Evidence]) -> bool:
        guesses = alignment.unsure_before if view is old else alignment.unsure_after
        return (
            fact.subject in guesses
            or fact.object in guesses
            or any(e.chunk_id is not None and e.source in alignment.changed for e in evidence)
        )

    lost = [set(cited) for cited in old_cited]
    gained = [set(cited) for cited in new_cited]
    moves = sorted(carried)
    shared = {}
    for i, j in [*same.items(), *moves]:
        # Scan the smaller side. One merged fact can correspond to thousands of others.
        few, many = sorted((old_cited[i], new_cited[j]), key=len)
        shared[i, j] = [passage for passage in few if passage in many]
        lost[i].difference_update(shared[i, j])
        gained[j].difference_update(shared[i, j])

    for i, j in moves:
        a, b = old_facts[i], new_facts[j]
        left, right = old.fact(a), new.fact(b)
        ends = (("subject", a.subject, b.subject), ("object", a.object, b.object))
        cited = [new_cited[j][passage] for passage in shared[i, j]]
        evidence = new.citations(cited)
        yield _record(
            "endpoints_changed",
            unsure(old, a, cited) or unsure(new, b, cited),
            f"{_phrase(left)} became {_phrase(right)} ({_where(evidence)})",
            left,
            right,
            changed=[name for name, x, y in ends if aligned.get(x) != y],
            evidence=evidence,
        )

    # 3. What remains has no counterpart. Shifted passages make that uncertain.
    gone = [i for i in range(len(old_facts)) if i not in done_old]
    fresh = [j for j in range(len(new_facts)) if j not in done_new]

    def spans(facts: list[Fact], keep: Iterable[int]) -> set[tuple]:
        return {
            (e.source, e.start, e.end, facts[i].predicate)
            for i in keep
            for e in facts[i].evidence
            if e.chunk_id is not None and e.source not in alignment.changed
        }

    shifted_old, shifted_new = set(), set()
    for x, y, _ in _overlaps(spans(old_facts, gone), spans(new_facts, fresh)):
        if x[3] == y[3] and x != y:
            shifted_old.add(x)
            shifted_new.add(y)
    for kind, view, facts, keep, shifted in (
        ("fact_lost", old, old_facts, gone, shifted_old),
        ("fact_gained", new, new_facts, fresh, shifted_new),
    ):
        for i in keep:
            fact = facts[i]
            described = view.fact(fact)
            evidence = view.citations(fact.evidence)
            verb = "Lost" if view is old else "Gained"
            yield _record(
                kind,
                unsure(view, fact, fact.evidence) or not shifted.isdisjoint(spans(facts, [i])),
                f"{verb} fact {_phrase(described)} ({_where(evidence)})",
                *((described, None) if view is old else (None, described)),
                evidence=evidence,
            )

    # 4. Report each remaining change of support once, preferring the same fact.
    for i, j in [*same.items(), *moves]:
        if not lost[i] and not gained[j]:
            continue
        away = [e for passage, e in old_cited[i].items() if passage in lost[i]]
        added = [e for passage, e in new_cited[j].items() if passage in gained[j]]
        lost[i], gained[j] = set(), set()
        overlap = _overlaps(
            *([(e.source, e.start, e.end) for e in es if e.chunk_id] for es in (away, added))
        )
        left, right = old.fact(old_facts[i]), new.fact(new_facts[j])
        yield _record(
            "evidence_changed",
            unsure(old, old_facts[i], away) or unsure(new, new_facts[j], added) or any(overlap),
            f"Evidence for {_phrase(right)}: {len(away)} lost, {len(added)} gained",
            left,
            right,
            lost=old.citations(away),
            gained=new.citations(added),
        )
