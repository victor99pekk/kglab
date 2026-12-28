"""Lossless v1 snapshot files and derived, independently mutable graph views."""

from __future__ import annotations

import json
import os
import re
from bisect import bisect_left
from collections import defaultdict
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict
from operator import attrgetter
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any, cast

import networkx as nx

from kglab._shared.records import Mention, Snapshot, from_record, to_record, unique_fields, validate

__all__ = ["save_json", "load_json", "to_networkx", "export_graphml"]


def _check_format(path: Path, expected: str) -> None:
    """Reject misleading known extensions. The caller still selects the writer."""
    suffix = path.suffix.lower()
    if suffix in {".db", ".sqlite", ".sqlite3"}:
        if expected != ".db":
            raise ValueError(
                f"{path}: use {expected} for this output. For SQLite use SQLiteStore(path)."
            )
    elif suffix in {".json", ".jsonl", ".graphml", ".csv"} and suffix != expected:
        raise ValueError(f"{path}: use {expected} for this output.")


@contextmanager
def _atomic_output(path: Path, overwrite: bool) -> Iterator[Path]:
    """Publish only a closed, complete file, even if another writer races us."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, suffix=path.suffix, delete=False) as handle:
        temp = Path(handle.name)
    try:
        yield temp
        if overwrite:
            os.replace(temp, path)
        else:
            # Checking exists() before replace() would leave a race.
            try:
                os.link(temp, path)
            except FileExistsError as exc:
                raise FileExistsError(
                    f"{path} already exists. Choose a new path or pass overwrite=True."
                ) from exc
    finally:
        temp.unlink(missing_ok=True)


def _write_json(data: dict, path: Path, *, overwrite: bool) -> Path:
    _check_format(path, ".json")
    with _atomic_output(path, overwrite) as temp, temp.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, ensure_ascii=False, allow_nan=False, indent=2)
    return path


def save_json(snapshot: Snapshot, path: str | Path, *, overwrite: bool = False) -> Path:
    """Validate and atomically save a complete snapshot, including its extraction."""
    if not isinstance(snapshot, Snapshot):
        raise TypeError("Expected a Snapshot")
    return _write_json(to_record(snapshot), Path(path), overwrite=overwrite)


def load_json(path: str | Path) -> Snapshot:
    """Load a snapshot directly or from a matching file-based experiment export."""
    path = Path(path)
    try:
        with path.open("rb") as handle:
            if handle.peek(16).startswith(b"SQLite format 3\x00"):
                raise ValueError(
                    f"{path}: SQLite database. Use Graph.load(SQLiteStore(path)) in Python."
                )
            data = json.load(handle, object_pairs_hook=unique_fields)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        if path.suffix.lower() == ".graphml":
            raise ValueError(
                f"{path}: GraphML is a view. Load the original JSON snapshot."
            ) from exc
        raise ValueError(f"{path}: expected a KGLab JSON snapshot. {exc}") from exc
    if isinstance(data, dict) and "schema_version" not in data and "graph" in data:
        # The node-link reader also uses to_networkx from this module.
        from kglab.kg_export.graph_store.json import _read_graph

        _, snapshot = _read_graph(data)
        if snapshot is not None:
            return snapshot
        raise ValueError(
            "Legacy graph JSON requires migration. It has no snapshot with original "
            "extraction records. Rebuild from source documents "
            "or use JSONGraphStore for legacy read access."
        )
    if not isinstance(data, dict) or "schema_version" not in data:
        raise ValueError(f"{path}: expected a KGLab JSON snapshot. Build one from documents first.")
    return cast(Snapshot, from_record(Snapshot, data))


def _structural(graph: nx.DiGraph, subject: str, predicate: str, target: str) -> None:
    graph.add_edge(
        subject, target, predicates=[predicate], weight=1, relations=[{"predicate": predicate}]
    )


def to_networkx(snapshot: Snapshot) -> nx.DiGraph:
    """Derive a directed traversal view with one relation record per fact citation.

    Structural edges connect sources and entities. A mention belongs to every
    chunk that fully contains it, even when it participates in no domain fact.
    """
    validate(snapshot)
    graph = nx.DiGraph()
    ext = snapshot.extraction
    documents = {doc.doc_id: doc for doc in ext.documents}
    for doc in ext.documents:
        graph.add_node(doc.doc_id, id=doc.doc_id, name=doc.doc_id, type="Document", **asdict(doc))
    for entity in snapshot.entities:
        graph.add_node(
            entity.id,
            id=entity.id,
            name=entity.name,
            type=entity.type,
            aliases=list(entity.aliases),
            source_chunk_ids=[],
        )

    # A02 orders chunks and occurrences by document and source position.
    mentions: dict[str, list[Mention]] = defaultdict(list)
    for mention in ext.mentions:
        mentions[mention.doc_id].append(mention)
    previous = None
    for chunk in ext.chunks:
        graph.add_node(chunk.id, type="Chunk", **asdict(chunk))
        _structural(graph, chunk.id, "part_of", chunk.doc_id)
        if previous is not None and previous.doc_id == chunk.doc_id:
            _structural(graph, previous.id, "next", chunk.id)
        previous = chunk

        rows = mentions[chunk.doc_id]
        i = bisect_left(rows, chunk.start, key=attrgetter("start"))
        while i < len(rows) and rows[i].start < chunk.end:
            mention = rows[i]
            i += 1
            entity_id = snapshot.membership[mention.id]
            if mention.end <= chunk.end and not graph.has_edge(entity_id, chunk.id):
                _structural(graph, entity_id, "appears_in", chunk.id)
                graph.nodes[entity_id]["source_chunk_ids"].append(chunk.id)

    for fact in snapshot.facts:
        pair = fact.subject, fact.object
        if not graph.has_edge(*pair):
            graph.add_edge(*pair, predicates=[], relations=[], source_texts=[], source_chunk_ids=[])
        edge = graph.edges[pair]
        edge["predicates"].append(fact.predicate)
        edge["weight"] = len(edge["predicates"])
        for citation in fact.evidence:
            text = ""
            if citation.chunk_id is not None:
                text = documents[citation.source].content[citation.start : citation.end]
                edge["source_texts"].append(text)
                edge["source_chunk_ids"].append(citation.chunk_id)
            edge["relations"].append(
                {
                    "predicate": fact.predicate,
                    **asdict(citation),
                    "source_chunk_id": citation.chunk_id or "",
                    "evidence_sentence": text,
                }
            )
    # Preserve citation order without scanning an ever-growing list for each citation.
    for _, _, attrs in graph.edges(data=True):
        if "source_texts" in attrs:
            for field in ("source_texts", "source_chunk_ids"):
                attrs[field] = list(dict.fromkeys(attrs[field]))
    return graph


# ElementTree can emit invalid XML silently for these characters.
_INVALID_XML = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\ud800-\udfff\ufffe\uffff]")


def _encode_properties(data: dict[str, Any], *, graph: bool = False) -> None:
    for key, value in data.items():
        if graph and key in {"node_default", "edge_default"}:
            # NetworkX expects these GraphML defaults to remain mappings.
            continue
        if isinstance(value, str) and _INVALID_XML.search(value):
            raise ValueError(f"Property {key!r} contains characters forbidden in GraphML")
        if not isinstance(value, str | int | float | bool):
            data[key] = json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False)


def _write_graphml(graph: nx.DiGraph, path: Path, *, overwrite: bool) -> Path:
    _check_format(path, ".graphml")
    view = graph.copy()
    _encode_properties(view.graph, graph=True)
    for _, attributes in view.nodes(data=True):
        _encode_properties(attributes)
    for _, _, attributes in view.edges(data=True):
        _encode_properties(attributes)
    with _atomic_output(path, overwrite) as temp:
        nx.write_graphml(view, temp)
    return path


def export_graphml(snapshot: Snapshot, path: str | Path, *, overwrite: bool = False) -> Path:
    """Export the traversal view for visualization. Use JSON for snapshot recovery.

    IDs, scalar properties and directed edges are native GraphML values. Lists,
    mappings and nulls are JSON strings, including aliases, metadata, predicates
    and evidence-bearing relations. Extraction candidates and individual mention
    identities are omitted. Empty strings may be absent on GraphML readback.
    Scalar text containing characters forbidden by XML 1.0 is rejected.
    """
    return _write_graphml(to_networkx(snapshot), Path(path), overwrite=overwrite)
