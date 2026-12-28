"""Contract checks use real local repositories and driver-free upload validation."""

import json

import networkx as nx
import pytest

from kglab._shared.records import Evidence, Fact, to_record
from kglab._shared.types import Document
from kglab.graph import Graph
from kglab.kg_build.build.assemble import assemble
from kglab.kg_build.extract.local import rules
from kglab.kg_build.resolve.local import exact
from kglab.kg_export.graph_store import JSONGraphStore, NetworkXGraphStore
from kglab.kg_export.json.exporter import GraphExporter
from kglab.kg_export.neo4j import upload
from kglab.kg_export.sqlite_store import SQLiteStore
from kglab.pipelines.checkpoint import extract
from kglab.preprocess.local import sentences


def _snapshot(count=2):
    docs = [
        Document(
            "Alice works at Acme. Alice works at Acme.",
            "wikipedia",
            f"A{i}",
            metadata={"url": f"https://example.org/{i}", "license": "CC", "title": "A"},
        )
        for i in range(count)
    ]
    ext = extract(docs, chunker=sentences, extractor=rules)
    return assemble(ext, exact(ext.mentions))


def test_repositories_and_normalized_upload_agree(tmp_path):
    base = _snapshot()
    (fact,) = base.facts
    graph = Graph(base).add_facts(
        [
            Fact(fact.subject, p, fact.object, (Evidence("editor"),))
            for p in ("works_at", "works-at")
        ]
    )
    path = graph.save(tmp_path / "graph.json")
    db = tmp_path / "graph.db"
    graph.save(SQLiteStore(db))
    expected = graph.snapshot
    payload = to_record(expected)
    store = JSONGraphStore(path)
    for reader in (store, NetworkXGraphStore(expected), SQLiteStore(db)):
        read = Graph.load(reader).snapshot
        assert to_record(read) == payload
        read.membership.clear()
        assert reader.load().membership == expected.membership

    assert nx.utils.graphs_equal(store.graph, graph.to_networkx())
    assert {node["id"] for node in store.entities} == {e.id for e in expected.entities}
    assert {r["source"] for r in store.triples if r["predicate"] == "works_at"} == {
        "A0",
        "A1",
        "editor",
    }

    nodes, relations = upload.validate_upload(payload)
    categorized = upload._categorize_nodes(nodes)
    assert {m: n["id"] for n in nodes for m in n.get("mentionIds", [])} == expected.membership
    doc = categorized["Document"][0]
    assert doc["source"] == "wikipedia"
    assert doc["provenance"]["url"] == "https://example.org/0"
    assert doc["provenance"]["license"] == "CC"
    assert doc["provenance"]["title"] == "A"
    assert {r["predicate"] for r in relations} == {
        "appears_in",
        "next",
        "part_of",
        "works-at",
        "works_at",
    }
    labels = {row["id"]: label for label, rows in categorized.items() for row in rows}
    buckets = upload._relationship_buckets(relations, labels)
    for f in expected.facts:
        (row,) = buckets["Entity", "Entity", f.predicate]
        assert (row["source"], row["predicate"], row["target"]) == (
            f.subject,
            f.predicate,
            f.object,
        )
        assert {
            (r["source"], r["chunk_id"], r["start"], r["end"])
            for r in map(json.loads, row["evidence"])
        } == {(e.source, e.chunk_id, e.start, e.end) for e in f.evidence}


def test_source_summaries_do_not_repeat_per_citation():
    snapshot = _snapshot(20)
    view = Graph(snapshot).to_networkx()
    count = len(snapshot.facts[0].evidence)
    assert count == 40
    for data in (to_record(snapshot), {"graph": nx.node_link_data(view)}):
        _, relations = upload.validate_upload(data)
        rows = [r for r in relations if r["predicate"] == "works_at"]
        assert len(rows) == count
        assert sum(len(row.get("source_chunk_ids", [])) for row in rows) <= count
        assert sum(len(row.get("source_texts", [])) for row in rows) <= 1


@pytest.mark.parametrize("edges", ["edges", "links"])
def test_legacy_graph_preserves_all_citations_and_case(tmp_path, edges):
    records = [
        {"predicate": "knows", "source_chunk_id": key, "evidence_sentence": key}
        for key in ("first", "second")
    ]
    edge = {
        "source": "a",
        "target": "A",
        "predicates": ["knows", "knows", "mentors"],
        "relations": [*records, {"predicate": "mentors", "source_chunk_id": "third"}],
    }
    data = {
        "graph": {"nodes": [{"id": "a"}, {"id": "A"}], edges: [edge]},
        "triples": [["a", "knows", "A", "first", "first"], ["a", "mentors", "A", "", "third"]],
    }
    path = tmp_path / "legacy.json"
    path.write_text(json.dumps(data))
    store = JSONGraphStore(path)
    assert store.get_edge("a", "A")["predicates"] == ["knows", "mentors"]
    _, rows = upload.validate_upload(data)
    assert [(r["predicate"], r["source_chunk_id"]) for r in rows] == [
        ("knows", "first"),
        ("knows", "second"),
        ("mentors", "third"),
    ]
    with pytest.raises(ValueError, match="migration"):
        store.load()


@pytest.mark.parametrize(
    "problem",
    [
        "duplicate",
        "missing",
        "version",
        "stale",
        "extra",
        "unknown",
        "blank",
        "conflict",
        "legacy_version",
    ],
)
def test_bad_files_are_rejected_before_connection(tmp_path, monkeypatch, problem):
    data = to_record(_snapshot())
    if problem == "duplicate":
        data["facts"].append(data["facts"][0])
    elif problem == "missing":
        data["facts"][0]["object"] = "absent"
    elif problem == "version":
        data["schema_version"] = 2
    else:
        edge = {"source": "a", "target": "b", "predicates": ["knows", "mentors"]}
        graph = {"nodes": [{"id": "a"}, {"id": "b"}], "edges": [edge]}
        data = {"graph": graph}
        if problem == "stale":
            data["triples"] = [["a", "knows", "b"]]
        elif problem == "extra":
            data["triples"] = [["b", "knows", "a"]]
        elif problem == "unknown":
            edge["target"] = "absent"
        elif problem == "blank":
            graph["nodes"].append({"id": ""})
        elif problem == "conflict":
            graph["nodes"].append({"id": "b"})
        elif problem == "legacy_version":
            data["schema_version"] = 99
    path = tmp_path / "bad.json"
    path.write_text(json.dumps(data))
    monkeypatch.setattr(upload, "_get_connection", lambda **kwargs: pytest.fail("connected"))
    message = "migration" if "schema_version" not in data else "version|fact"
    with pytest.raises(ValueError, match=message):
        JSONGraphStore(path).number_of_nodes()
    with pytest.raises(ValueError, match=message):
        upload.upload_graph(path)


def test_baseline_export_and_snapshot_have_identical_upload_rows(tmp_path):
    base = _snapshot()
    (fact,) = base.facts
    snapshot = (
        Graph(base)
        .add_facts([Fact(fact.subject, fact.predicate, fact.object, (Evidence("editor"),))])
        .snapshot
    )
    graph = Graph(snapshot).to_networkx()
    assert NetworkXGraphStore(graph).snapshot is None
    graph.graph["snapshot"] = to_record(snapshot)
    entities = [dict(attrs, id=key) for key, attrs in graph.nodes(data=True)]
    triples = [
        (a, r["predicate"], b, r.get("evidence_sentence", ""), r.get("source_chunk_id", ""))
        for a, b, attrs in graph.edges(data=True)
        for r in attrs["relations"]
    ]
    path = GraphExporter.to_json(
        graph, entities, triples, tmp_path / "legacy.json", metadata={"test": True}
    )
    data = json.loads(path.read_text())
    assert upload.validate_upload(data) == upload.validate_upload(to_record(snapshot))
    store = JSONGraphStore(path)
    assert store.metadata == {"test": True}
    assert store.triples == data["triples"]
    for reader in (store, NetworkXGraphStore(graph), NetworkXGraphStore(snapshot)):
        independent = reader.snapshot
        assert independent == snapshot
        independent.membership.clear()
        assert reader.load() == snapshot


@pytest.mark.parametrize("problem", ["node", "evidence", "version"])
def test_stale_embedded_snapshot_never_connects(tmp_path, monkeypatch, problem):
    snapshot = _snapshot()
    graph = Graph(snapshot).to_networkx()
    graph.graph["snapshot"] = to_record(snapshot)
    if problem == "node":
        graph.nodes["A0"]["content"] = "stale"
    elif problem == "evidence":
        fact = snapshot.facts[0]
        graph.edges[fact.subject, fact.object]["relations"].pop()
    else:
        graph.graph["snapshot"]["schema_version"] = 2
    with pytest.raises(ValueError):
        NetworkXGraphStore(graph).load()
    path = tmp_path / "stale.json"
    path.write_text(json.dumps({"graph": nx.node_link_data(graph)}))
    monkeypatch.setattr(upload, "_get_connection", lambda **kwargs: pytest.fail("connected"))
    with pytest.raises(ValueError, match="migration"):
        upload.upload_graph(path)


@pytest.mark.parametrize("kind", ["json", "embedded", "networkx", "snapshot"])
def test_snapshot_rejects_modified_traversal_view(tmp_path, kind):
    snapshot = _snapshot()
    view = Graph(snapshot).to_networkx()
    view.graph["snapshot"] = to_record(snapshot)
    if kind == "json":
        store = JSONGraphStore(Graph(snapshot).save(tmp_path / "view.json"))
    elif kind == "embedded":
        path = GraphExporter.to_json(view, [], [], tmp_path / "legacy.json")
        store = JSONGraphStore(path)
    elif kind == "networkx":
        store = NetworkXGraphStore(nx.node_link_graph(nx.node_link_data(view)))
    else:
        store = NetworkXGraphStore(snapshot)
    assert store.snapshot == snapshot
    store.graph.add_node("stale")
    with pytest.raises(ValueError, match="disagrees"):
        store.load()


def test_legacy_triples_can_supply_additional_manual_citations():
    data = {
        "graph": {
            "nodes": [{"id": "a"}, {"id": "b"}],
            "links": [
                {
                    "source": "a",
                    "target": "b",
                    "relations": [{"predicate": "knows", "source": "first"}],
                }
            ],
        },
        "triples": [
            {"subject": "a", "object": "b", "predicate": "knows", "evidence_source": source}
            for source in ("first", "second")
        ],
    }
    _, rows = upload.validate_upload(data)
    assert [row["evidence_source"] for row in rows] == ["first", "second"]
