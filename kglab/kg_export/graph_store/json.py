"""Read versioned snapshots and unambiguous historical node-link exports."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any, cast

import networkx as nx

from kglab._shared.records import Snapshot, from_record, unique_fields
from kglab.kg_export.graph_store.networkx import NetworkXGraphStore, _embedded_snapshot
from kglab.kg_export.snapshot import to_networkx

Row = dict[str, Any]
_STRUCTURAL = {
    "appears_in": ("Entity", "Chunk"),
    "part_of": ("Chunk", "Document"),
    "next": ("Chunk", "Chunk"),
}


def _required(value: Any, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Missing or invalid {field}")
    return value


def _predicate(value: Any) -> str:
    name = _required(value, "predicate")
    return name.lower() if name.lower() in _STRUCTURAL else name


def _rows(data: Row, key: str) -> list:
    rows = data.get(key, [])
    if not isinstance(rows, list):
        raise ValueError(f"Expected a list for {key}")
    return rows


def _nodes(rows: list) -> dict[str, Row]:
    result: dict[str, Row] = {}
    for row in rows:
        key = _required(row.get("id"), "node ID")
        if key in result:
            raise ValueError(f"Duplicate node ID {key!r}")
        result[key] = row
    return result


def _triple(row: Any) -> tuple[str, str, Row]:
    if isinstance(row, list | tuple) and 3 <= len(row) <= 7:
        fields = (
            "subject",
            "predicate",
            "object",
            "evidence_sentence",
            "source_chunk_id",
            "description",
            "confidenceScore",
        )
        row = dict(zip(fields, row, strict=False))
    if not isinstance(row, dict):
        raise ValueError("Expected a triple object or 3 to 7 fields")
    relation = dict(row)
    for key, alias in (("subject", "source"), ("object", "target"), ("predicate", "type")):
        if alias in relation:
            value = relation.pop(alias)
            if relation.setdefault(key, value) != value:
                raise ValueError(f"Conflicting {key} and {alias}")
    return relation.pop("subject", None), relation.pop("object", None), relation


def _merge_relations(relations: list[Row], triples: list[Row]) -> list[Row]:
    """Accept shorter triple projections without losing spans or manual sources."""
    if not relations:
        return triples

    def key(row: Row) -> tuple[str, str, str]:
        return (
            _predicate(row["predicate"]),
            row.get("evidence_sentence", ""),
            row.get("source_chunk_id", ""),
        )

    result = list(relations)
    existing = {key(r) for r in relations}
    detailed = {p for p, text, chunk in existing if text or chunk}

    def citation(row: Row) -> str | None:
        fields = ("chunk_id", "start", "end", "source_chunk_ids", "source_texts")
        extra = {k: row[k] for k in fields if k in row}
        if "evidence_source" in row or "source" in row:
            extra["source"] = row.get("evidence_source", row.get("source"))
        return json.dumps(extra, sort_keys=True) if extra else None

    citations = {(key(row), citation(row)) for row in relations}
    for record in triples:
        predicate, text, chunk = key(record)
        if predicate in detailed and (text or chunk) and key(record) not in existing:
            raise ValueError("Graph and triple evidence disagree")
        extra = citation(record)
        if extra:
            if (key(record), extra) not in citations:
                result.append(record)
        elif key(record) not in existing and (text or chunk or predicate not in detailed):
            result.append(record)
    return result


def _legacy_graph(data: Row) -> nx.DiGraph:
    """Check both representations before NetworkX can manufacture missing nodes."""
    raw = data if "nodes" in data else data.get("graph", data)
    if "nodes" not in raw and "entities" not in data:
        raise ValueError("Missing node records")
    if raw.get("directed") is False or ("edges" in raw and "links" in raw):
        raise ValueError("Expected one directed edge list")
    graph = nx.DiGraph()
    if "nodes" in raw:
        graph.graph.update(raw.get("graph", {}))
    nodes = _nodes(_rows(raw, "nodes"))
    for key, entity in _nodes(_rows(data, "entities")).items():
        if "nodes" in raw and key not in nodes:
            raise ValueError(f"Entity {key!r} missing from graph")
        node = nodes.get(key, {})
        if "type" in node and "type" in entity and node["type"] != entity["type"]:
            raise ValueError(f"Conflicting types for {key!r}")
        if "snapshot" in graph.graph and any(node.get(k) != v for k, v in entity.items()):
            raise ValueError(f"Conflicting snapshot node {key!r}")
        nodes[key] = {**node, **entity}
        if "importanceScore" in node:
            nodes[key]["importanceScore"] = node["importanceScore"]
    graph.add_nodes_from(nodes.items())

    def endpoints(source: str, target: str) -> tuple[str, str]:
        for key in (source, target):
            if _required(key, "endpoint ID") not in nodes:
                raise ValueError(f"Unknown endpoint {key!r}")
        return source, target

    triples: dict[tuple[str, str], list[Row]] = defaultdict(list)
    for triple in _rows(data, "triples"):
        source, target, relation = _triple(triple)
        triples[endpoints(source, target)].append(relation)

    for edge in _rows(raw, "links" if "links" in raw else "edges"):
        pair = endpoints(edge.get("source"), edge.get("target"))
        attrs = {k: v for k, v in edge.items() if k not in ("source", "target")}
        relations = _rows(edge, "relations")
        predicates = _rows(edge, "predicates") or [r.get("predicate") for r in relations]
        if not predicates:
            predicates = [edge.get("predicate", edge.get("type"))]
        names = {_predicate(p) for p in predicates}
        if not {_predicate(r.get("predicate")) for r in relations} <= names:
            raise ValueError("Predicates and relations disagree")
        if graph.has_edge(*pair):
            raise ValueError(
                f"Duplicate edge {pair!r}. Group predicates and relations by endpoint pair"
            )
        attrs.update(predicates=list(dict.fromkeys(predicates)), relations=relations)
        graph.add_edge(*pair, **attrs)

    if triples and ("edges" in raw or "links" in raw) and triples.keys() != set(graph.edges):
        raise ValueError("Graph and triple endpoints disagree")
    for pair, records in triples.items():
        predicates = list(dict.fromkeys(_predicate(r.get("predicate")) for r in records))
        if not graph.has_edge(*pair):
            graph.add_edge(*pair, predicates=predicates, relations=[])
        edge = graph.edges[pair]
        if set(predicates) != {_predicate(p) for p in edge["predicates"]}:
            raise ValueError("Graph and triple predicates disagree")
        edge["relations"] = _merge_relations(edge["relations"], records)

    for source, target, attrs in graph.edges(data=True):
        known = {_predicate(r["predicate"]) for r in attrs["relations"]}
        missing = [p for p in attrs["predicates"] if _predicate(p) not in known]
        if missing:
            attrs["relations"] = [*attrs["relations"], *({"predicate": p} for p in missing)]
        if len(attrs["predicates"]) > 1:
            # Reject unassigned summaries instead of inventing a citation for
            # every predicate on a grouped edge.
            for field, single in (
                ("source_chunk_ids", "source_chunk_id"),
                ("source_texts", "evidence_sentence"),
            ):
                if not attrs.get(field):
                    continue
                attributed = {r.get(single) for r in attrs["relations"]}
                if set(attrs[field]) - attributed:
                    raise ValueError(f"Ambiguous {field} across multiple predicates")
        if "snapshot" in graph.graph:
            # The canonical view checks types by role, including entities
            # whose domain type happens to be named Document or Chunk.
            continue
        for p in attrs["predicates"]:
            expected = _STRUCTURAL.get(_predicate(p))
            if expected:
                left, right = (nodes[k].get("type", "Entity") for k in (source, target))
                kind = left if left in ("Document", "Chunk") else "Entity"
                if (kind, right) != expected:
                    raise ValueError(
                        f"Invalid {p}: expected {expected[0]}->{expected[1]}, got {left}->{right}"
                    )
    return graph


def _read_graph(data: Row) -> tuple[nx.DiGraph, Snapshot | None]:
    if not isinstance(data, dict):
        raise ValueError("Expected a graph JSON object")
    if "schema_version" in data:
        snapshot = cast(Snapshot, from_record(Snapshot, data))
        return to_networkx(snapshot), snapshot
    try:
        if "extraction" in data or "facts" in data or "membership" in data:
            raise ValueError("Missing snapshot schema_version")
        graph = _legacy_graph(data)
        return graph, _embedded_snapshot(graph)
    except (ValueError, KeyError, TypeError, AttributeError) as exc:
        raise ValueError(
            f"Legacy migration required: {exc}. Re-export the complete graph."
        ) from exc


class JSONGraphStore(NetworkXGraphStore):
    """Lazy traversal view for legacy exports and standalone or embedded snapshots."""

    def __init__(self, path: str | Path) -> None:
        self._path = Path(path)
        self._raw: Row = {}
        super().__init__(loader=self._load)

    def _load(self) -> nx.DiGraph:
        with self._path.open(encoding="utf-8") as fh:
            data = json.load(fh, object_pairs_hook=unique_fields)
        graph, self._snapshot = _read_graph(data)
        self._raw = data if "schema_version" not in data else {}
        return graph

    @property
    def metadata(self) -> Row:
        _ = self.graph
        return cast(Row, self._raw.get("metadata", {}))

    @property
    def entities(self) -> list[Row]:
        graph = self.graph
        if not self._raw and self._snapshot is not None:
            return [dict(graph.nodes[e.id]) for e in self._snapshot.entities]
        return cast(list[Row], self._raw.get("entities", []))

    @property
    def triples(self) -> list[Row]:
        graph = self.graph
        if not self._raw and self._snapshot is not None:
            return [
                {"subject": a, "object": b, **r}
                for a, b, attrs in graph.edges(data=True)
                for r in attrs["relations"]
            ]
        return cast(list[Row], self._raw.get("triples", []))


class GraphMLGraphStore(NetworkXGraphStore):
    """Read a GraphML visualization lazily."""

    def __init__(self, path: str | Path) -> None:
        self._path = Path(path)
        super().__init__(loader=self._load)

    def _load(self) -> Any:
        return nx.read_graphml(self._path)


__all__ = ["GraphMLGraphStore", "JSONGraphStore"]
