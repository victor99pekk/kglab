"""Round trips using A02 records directly, independent of resolution and assembly."""

import json
import os
from dataclasses import replace

import networkx as nx
import pytest

from kglab._shared.identity import entity_id
from kglab._shared.records import (
    Candidate,
    Entity,
    Evidence,
    Extraction,
    Fact,
    Snapshot,
    make_chunk,
    make_mention,
    to_record,
)
from kglab._shared.types import Document
from kglab.kg_export import GraphExporter, create_graph_store, exporter
from kglab.kg_export.graphml.exporter import GraphExporter as GraphMLExporter
from kglab.kg_export.rdf.exporter import GraphExporter as RDFExporter
from kglab.kg_export.snapshot import export_graphml, load_json, save_json, to_networkx


@pytest.fixture
def snapshot():
    first = Document(
        "🌱 Zoë works at Acme. Zoë!",
        "https://example/A",
        "A",
        metadata={"tags": ["α", None], "timestamp": 47},
    )
    other = Document("Zoë works at Acme.", "https://example/a", "a")
    whole = make_chunk(first, 0, len(first.content))
    shorter = make_chunk(first, 2, 20)
    last = make_chunk(other, 0, len(other.content))
    zoe, org = make_mention(first, 2, 5, "PERSON"), make_mention(first, 15, 19, "ORG")
    again = make_mention(first, 21, 24, "PERSON")
    zoe2, org2 = make_mention(other, 0, 3, "PERSON"), make_mention(other, 13, 17, "ORG")
    candidates = (
        Candidate(zoe.id, "works_at", org.id, whole.id, 2, 20),
        Candidate(zoe2.id, "works_at", org2.id, last.id, 0, 18),
    )
    ext = Extraction(
        (other, first), (last, shorter, whole), (zoe, org, again, zoe2, org2), candidates, "p1"
    )
    membership = {m.id: "z" if m.type == "PERSON" else "o" for m in ext.mentions}
    entities = (Entity("z", "Zoë", "PERSON", ("Z",)), Entity("o", "Acme", "ORG"))
    sources = (Evidence("A", whole.id, 2, 20), Evidence("a", last.id, 0, 18))
    facts = (
        Fact("z", "works_at", "o", sources),
        Fact("z", "founded", "o", (Evidence("reviewer"),)),
    )
    return Snapshot(ext, membership, entities, facts)


def test_json_is_the_complete_validated_record(snapshot, tmp_path):
    path = tmp_path / "nested path" / "dữ liệu.json"
    assert save_json(snapshot, str(path)) == path
    record = to_record(snapshot)
    assert json.loads(path.read_text(encoding="utf-8")) == record
    assert "Zoë" in path.read_text(encoding="utf-8")
    restored = load_json(path)
    assert restored == snapshot
    assert to_record(restored) == record
    restored.extraction.documents[0].metadata["tags"].clear()
    assert to_record(snapshot) == record


@pytest.mark.parametrize("writer", [save_json, export_graphml])
def test_overwrite_validation_and_failed_replace(snapshot, tmp_path, writer, monkeypatch):
    path = tmp_path / "graph"
    path.write_bytes(b"old")
    with pytest.raises(FileExistsError):
        writer(snapshot, path)
    invalid = replace(snapshot, entities=snapshot.entities[:1])
    with pytest.raises(ValueError):
        writer(invalid, path, overwrite=True)
    assert path.read_bytes() == b"old"

    def fail(source, target):
        assert source.parent == path.parent and source.stat().st_size
        assert target == path and target.read_bytes() == b"old"
        raise OSError("failed publish")

    with monkeypatch.context() as patch:
        patch.setattr(os, "replace", fail)
        with pytest.raises(OSError, match="failed publish"):
            writer(snapshot, path, overwrite=True)
    assert path.read_bytes() == b"old"
    assert list(tmp_path.iterdir()) == [path]
    writer(snapshot, path, overwrite=True)
    assert path.read_bytes() != b"old"


def test_partial_write_cannot_damage_existing_file(snapshot, tmp_path, monkeypatch):
    path = tmp_path / "original.graphml"
    path.write_bytes(b"original")

    def fail(view, temp):
        temp.write_bytes(b"partial")
        raise OSError("disk full")

    monkeypatch.setattr(nx, "write_graphml", fail)
    with pytest.raises(OSError, match="disk full"):
        export_graphml(snapshot, path, overwrite=True)
    assert path.read_bytes() == b"original"
    assert list(tmp_path.iterdir()) == [path]


def test_reject_invalid_or_historical_input_without_rewriting(snapshot, tmp_path):
    path = tmp_path / "incoming.json"
    missing = to_record(snapshot)
    missing["facts"][0]["object"] = "missing"
    for payload, error in [
        (missing, "endpoint"),
        ({"schema_version": 999}, "version"),
        ({"graph": {"nodes": []}, "entities": [{"id": "missing"}], "triples": []}, "migration"),
    ]:
        original = json.dumps(payload).encode()
        path.write_bytes(original)
        with pytest.raises(ValueError, match=error):
            load_json(path)
        assert path.read_bytes() == original


def test_graph_is_a_fresh_view_with_one_edge_per_ordered_pair(snapshot):
    before = to_record(snapshot)
    g = to_networkx(snapshot)
    first, second, other = (c.id for c in snapshot.extraction.chunks)
    assert type(g) is nx.DiGraph
    assert set(g) == {"A", "a", first, second, other, "o", "z"}
    assert set(g.edges) == {
        (first, "A"),
        (second, "A"),
        (other, "a"),
        (first, second),
        ("z", first),
        ("z", second),
        ("z", other),
        ("o", first),
        ("o", second),
        ("o", other),
        ("z", "o"),
    }
    assert g[first]["A"]["predicates"] == ["part_of"]
    assert g[first][second]["predicates"] == ["next"]
    assert g["z"][first]["predicates"] == ["appears_in"]
    assert g.nodes["z"]["source_chunk_ids"] == [first, second, other]
    edge = g["z"]["o"]
    assert edge["predicates"] == ["founded", "works_at"]
    assert edge["weight"] == 2
    assert [
        (r["predicate"], r["source"], r["chunk_id"], r["start"], r["end"])
        for r in edge["relations"]
    ] == [
        ("founded", "reviewer", None, None, None),
        ("works_at", "A", first, 2, 20),
        ("works_at", "a", other, 0, 18),
    ]
    assert edge["source_texts"] == ["Zoë works at Acme."]
    assert edge["source_chunk_ids"] == [first, other]
    edge["relations"].clear()
    g.nodes["A"]["metadata"]["tags"].clear()
    g.nodes["z"]["aliases"].clear()
    g.remove_node("o")
    assert to_record(snapshot) == before
    assert len(to_networkx(snapshot)["z"]["o"]["relations"]) == 3


def test_graphml_projects_the_same_graph(snapshot, tmp_path):
    path = tmp_path / "sub dir" / "my graph.graphml"
    assert export_graphml(snapshot, str(path)) == path
    g = nx.read_graphml(path)
    expected = to_networkx(snapshot)
    assert g.is_directed() and set(g) == set(expected)
    assert set(g.edges) == set(expected.edges)
    assert json.loads(g.nodes["A"]["metadata"]) == snapshot.extraction.documents[0].metadata
    assert g.nodes["z"]["name"] == "Zoë"
    for s, t in expected.edges:
        for field in ("predicates", "relations"):
            assert json.loads(g[s][t][field]) == expected[s][t][field]


def test_legacy_exports_preserve_caller_paths_data_and_baseline_ids(tmp_path):
    assert RDFExporter is GraphMLExporter is GraphExporter
    graph = nx.DiGraph()
    graph.add_node("A", type="Document", name="item", labels=["Zoë"])
    graph.add_node("chunk", type="Chunk")
    graph.add_edge("chunk", "A", predicates=["PART_OF"])
    # The live Baseline uses its old hashed document ID only in the lists.
    hashed = entity_id("Document", "A")
    entities = [{"id": hashed, "type": "Document"}, {"id": "chunk", "type": "Chunk"}]
    triples = [("chunk", "part_of", hashed, "", "chunk")]
    metadata = {"tags": ["🪴"], "info": {"key": None}}
    path = tmp_path / "custom name" / "old.json"
    exporter.to_json(graph, entities, triples, str(path), metadata=metadata)
    store = create_graph_store("json", path=path)
    assert store.metadata == metadata
    assert store.get_node("A")["labels"] == ["Zoë"]
    assert [row["id"] for row in store.entities] == ["A", "chunk"]
    assert store.triples[0]["object"] == "A"
    assert all(store.has_edge(t["subject"], t["object"]) for t in store.triples)
    assert entities[0]["id"] == hashed and triples[0][2] == hashed
    xml = path.with_name("custom.graphml")
    exporter.to_graphml(graph, str(xml))
    exporter.to_graphml(nx.read_graphml(xml), xml)
    assert json.loads(nx.read_graphml(xml).nodes["A"]["labels"]) == ["Zoë"]
    assert graph.nodes["A"]["labels"] == ["Zoë"]
    assert set(path.parent.iterdir()) == {path, xml}


def test_legacy_export_rejects_ambiguous_documents_and_stale_lists(tmp_path):
    path = tmp_path / "old.json"
    path.write_bytes(b"saved")
    graph = nx.DiGraph()
    graph.add_node("A", type="Document", name="same")
    graph.add_node("a", type="Document", name="same")
    graph.add_edge("A", "a", predicates=["references"])
    alias = entity_id("Document", "A")
    for triples in [
        [(alias, "references", "a")],
        [("missing", "references", "a")],
        [("A", "other", "a")],
        [("a", "references", "A")],
    ]:
        with pytest.raises(ValueError, match="migration"):
            exporter.to_json(graph, [], triples, path)
        assert path.read_bytes() == b"saved"
    graph.remove_node("a")
    with pytest.raises(ValueError, match="migration"):
        exporter.to_json(
            graph, [{"id": alias, "type": "Document"}, {"id": "A", "type": "Document"}], [], path
        )
    assert path.read_bytes() == b"saved"


def test_legacy_nonempty_entity_lists_must_cover_graph_and_agree_on_type(tmp_path):
    graph = nx.DiGraph()
    graph.add_node("a", type="PERSON")
    graph.add_node("b", type="ORG")
    graph.add_edge("a", "b", predicates=["works_at"])
    triples = [("a", "works_at", "b")]
    path = tmp_path / "out.json"
    for entities in (
        [{"id": "a", "type": "PERSON"}],
        [{"id": "a", "type": "ORG"}, {"id": "b", "type": "ORG"}],
    ):
        with pytest.raises(ValueError, match="migration"):
            exporter.to_json(graph, entities, triples, path)
        assert not path.exists()


def test_invalid_xml_text_does_not_replace_valid_graphml(snapshot, tmp_path):
    path = tmp_path / "existing.graphml"
    export_graphml(snapshot, path)
    original = path.read_bytes()
    entity, other = snapshot.entities
    invalid_xml = replace(snapshot, entities=(replace(entity, name="A\x00B"), other))
    with pytest.raises(ValueError, match="GraphML"):
        export_graphml(invalid_xml, path, overwrite=True)
    assert path.read_bytes() == original
