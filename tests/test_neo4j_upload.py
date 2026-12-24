"""Tests for canonical KG upload into Neo4j without a live database."""

import json

import pytest

from kglab.kg_export.graph_db.neo4j import Neo4jUploader
from kglab.kg_export.neo4j import upload
from kglab.kg_export.neo4j.builder import Neo4jGraphBuilder, _safe_rel_type


class _Result:
    def __init__(self, record=None):
        self._record = record

    def single(self):
        return self._record

    def consume(self):
        return self

    def __iter__(self):
        return iter(())


class _FakeSession:
    def __init__(self, replacement_record=None):
        self.calls = []
        self.replacement_record = replacement_record or {
            "chunk_ids": [],
            "entity_ids": [],
        }

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False

    def run(self, query, **parameters):
        self.calls.append((query, parameters))
        if "RETURN collect(DISTINCT chunk.id) AS chunk_ids" in query:
            return _Result(self.replacement_record)
        return _Result()


class _FakeDriver:
    def __init__(self, session):
        self._session = session
        self.closed = False

    def session(self):
        return self._session

    def close(self):
        self.closed = True


def _queries(session):
    return [query for query, _ in session.calls]


def _matching_calls(session, pattern):
    return [(query, parameters) for query, parameters in session.calls if pattern in query]


def test_upload_merges_consistent_records_without_deleting_or_requiring_apoc(tmp_path, monkeypatch):
    graph_path = tmp_path / "knowledge_graph.json"
    graph_path.write_text(
        json.dumps(
            {
                "graph": {
                    "nodes": [
                        {
                            "id": "entity:alice",
                            "name": "Alice",
                            "type": "PERSON",
                            "importanceScore": 0.75,
                        },
                        {
                            "id": "entity:acme",
                            "name": "Acme",
                            "type": "ORG",
                        },
                        {
                            "id": "chunk:one",
                            "type": "Chunk",
                            "text": "Alice works at Acme.",
                        },
                        {
                            "id": "document:one",
                            "name": "Article",
                            "type": "Document",
                        },
                    ],
                    "edges": [
                        {
                            "source": "entity:alice",
                            "target": "chunk:one",
                            "predicates": ["APPEARS_IN"],
                        },
                        {
                            "source": "chunk:one",
                            "target": "document:one",
                            "predicates": ["part_of"],
                        },
                        {
                            "source": "entity:alice",
                            "target": "entity:acme",
                            "predicates": ["works_at"],
                        },
                    ],
                },
                "entities": [
                    {
                        "id": "entity:alice",
                        "name": "Alice",
                        "type": "PERSON",
                        "aliases": ["A. Example"],
                        "source_chunk_ids": ["chunk:one"],
                    },
                    {
                        "id": "entity:acme",
                        "name": "Acme",
                        "type": "ORG",
                    },
                    {
                        "id": "chunk:one",
                        "type": "Chunk",
                        "text": "Alice works at Acme.",
                    },
                    {
                        "id": "document:one",
                        "name": "Article",
                        "type": "Document",
                    },
                ],
                "triples": [
                    {
                        "subject": "entity:alice",
                        "predicate": "appears_in",
                        "object": "chunk:one",
                        "source_chunk_id": "chunk:one",
                    },
                    {
                        "subject": "chunk:one",
                        "predicate": "part_of",
                        "object": "document:one",
                        "source_chunk_id": "chunk:one",
                    },
                    {
                        "subject": "entity:alice",
                        "predicate": "works_at",
                        "object": "entity:acme",
                        "evidence_sentence": "Alice works at Acme.",
                        "source_chunk_id": "chunk:one",
                    },
                    {
                        "subject": "entity:alice",
                        "predicate": "works_at",
                        "object": "entity:acme",
                        "evidence_sentence": "Alice joined Acme.",
                        "source_chunk_id": "chunk:two",
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    session = _FakeSession()
    driver = _FakeDriver(session)
    monkeypatch.setattr(upload, "_get_connection", lambda **_kwargs: driver)

    upload.upload_graph(graph_path)

    all_queries = "\n".join(_queries(session))
    assert "apoc." not in all_queries
    assert "DELETE" not in all_queries
    assert "MERGE (a)-[rel:APPEARS_IN]->(b)" in all_queries
    assert "MERGE (a)-[rel:PART_OF]->(b)" in all_queries
    assert "MERGE (a)-[rel:WORKS_AT {predicate: row.predicate}]->(b)" in all_queries
    assert all_queries.count("CREATE CONSTRAINT") == 3
    assert driver.closed

    entity_upload = _matching_calls(session, "MERGE (n:Entity {id: item.id})")
    entity_rows = entity_upload[0][1]["batch"]
    alice = next(row for row in entity_rows if row["id"] == "entity:alice")
    assert alice["type"] == "PERSON"
    assert alice["aliases"] == ["A. Example"]
    assert alice["importance_score"] == 0.75
    assert "source_chunk_ids" not in alice

    semantic_upload = _matching_calls(
        session, "MERGE (a)-[rel:WORKS_AT {predicate: row.predicate}]->(b)"
    )
    (row,) = semantic_upload[0][1]["rows"]
    assert {
        (e["evidence_sentence"], e["source_chunk_id"]) for e in map(json.loads, row["evidence"])
    } == {("Alice joined Acme.", "chunk:two"), ("Alice works at Acme.", "chunk:one")}
    assert [row] == [
        {
            "source": "entity:alice",
            "target": "entity:acme",
            "predicate": "works_at",
            "evidence": row["evidence"],
            "evidence_sentences": [
                "Alice joined Acme.",
                "Alice works at Acme.",
            ],
            "source_chunk_ids": ["chunk:one", "chunk:two"],
            "description": "",
        }
    ]

    structural_upload = _matching_calls(session, "MERGE (a)-[rel:APPEARS_IN]->(b)")
    assert "sourceChunkIds" not in structural_upload[0][0]


def test_public_neo4j_uploader_forwards_connection_options(tmp_path, monkeypatch):
    graph_path = tmp_path / "knowledge_graph.json"
    graph_path.write_text(
        json.dumps(
            {
                "graph": {
                    "nodes": [
                        {
                            "id": "entity:alice",
                            "name": "Alice",
                            "type": "PERSON",
                        }
                    ],
                    "edges": [],
                },
                "entities": [
                    {
                        "id": "entity:alice",
                        "name": "Alice",
                        "type": "PERSON",
                    }
                ],
                "triples": [],
            }
        ),
        encoding="utf-8",
    )
    session = _FakeSession()
    driver = _FakeDriver(session)
    connection_options = {}

    def fake_connection(**kwargs):
        connection_options.update(kwargs)
        return driver

    monkeypatch.setattr(upload, "_get_connection", fake_connection)

    Neo4jUploader(
        uri="bolt://neo4j.example:7687",
        user="graph-user",
        password="secret",
    ).upload(graph_path)

    assert connection_options == {
        "uri": "bolt://neo4j.example:7687",
        "user": "graph-user",
        "password": "secret",
    }
    assert "DELETE" not in "\n".join(_queries(session))
    assert driver.closed


def test_connection_overrides_reach_neo4j_driver(monkeypatch):
    captured = {}
    expected_driver = object()

    def fake_driver(uri, *, auth):
        captured.update({"uri": uri, "auth": auth})
        return expected_driver

    neo4j = pytest.importorskip("neo4j", reason="driver argument test needs the neo4j extra")
    monkeypatch.setattr(neo4j.GraphDatabase, "driver", fake_driver)

    driver = upload._get_connection(
        uri="bolt://neo4j.example:7687",
        user="graph-user",
        password="secret",
    )

    assert driver is expected_driver
    assert captured == {
        "uri": "bolt://neo4j.example:7687",
        "auth": ("graph-user", "secret"),
    }


def test_legacy_graph_edges_remain_uploadable():
    data = {
        "graph": {
            "nodes": [
                {"id": "entity:alice", "name": "Alice", "type": "PERSON"},
                {"id": "entity:bob", "name": "Bob", "type": "PERSON"},
            ],
            "edges": [
                {
                    "source": "entity:alice",
                    "target": "entity:bob",
                    "predicates": ["knows"],
                    "relations": [
                        {
                            "predicate": "knows",
                            "evidence_sentence": "Alice knows Bob.",
                            "source_chunk_id": "chunk:one",
                        }
                    ],
                }
            ],
        }
    }

    nodes, relationships = upload.validate_upload(data)
    assert [node["id"] for node in nodes] == [
        "entity:alice",
        "entity:bob",
    ]
    assert relationships == [
        {
            "source": "entity:alice",
            "predicate": "knows",
            "target": "entity:bob",
            "evidence_sentence": "Alice knows Bob.",
            "source_chunk_id": "chunk:one",
        }
    ]


@pytest.mark.parametrize(
    ("triple", "message"),
    [
        (["a", "knows", "entity:missing"], "entity:missing"),
        (["a", "appears_in", "b"], "expected Entity->Chunk, got PERSON->PERSON"),
        (["a", "knows", " "], "endpoint ID"),
        (["", "knows", "b"], "endpoint ID"),
        (["a", "", "b"], "predicate"),
    ],
)
def test_bad_triple_never_connects(tmp_path, monkeypatch, triple, message):
    path = tmp_path / "kg.json"
    nodes = [{"id": "a", "type": "PERSON"}, {"id": "b", "type": "PERSON"}]
    path.write_text(json.dumps({"entities": nodes, "triples": [triple]}))
    monkeypatch.setattr(upload, "_get_connection", lambda **kw: pytest.fail("connected"))
    with pytest.raises(ValueError, match=message):
        upload.upload_graph(path)


def test_reset_is_separate_and_explicit(tmp_path, monkeypatch):
    session = _FakeSession()
    driver = _FakeDriver(session)
    calls = []

    def connect(**kwargs):
        calls.append(kwargs)
        return driver

    monkeypatch.setattr(upload, "_get_connection", connect)
    with pytest.raises(ValueError, match="clear_database"):
        Neo4jUploader().upload(tmp_path / "graph.json", clear=True)
    assert not calls
    upload.clear_database(uri="bolt://test", user="test", password="test")
    assert _queries(session) == ["MATCH (n) DETACH DELETE n"]
    assert driver.closed


def test_secrets_are_redacted_on_failure(tmp_path, monkeypatch, caplog):
    path = tmp_path / "kg.json"
    path.write_text('{"entities":[],"triples":[]}')

    def fail(**kwargs):
        raise RuntimeError(str(kwargs))

    monkeypatch.setattr(upload, "_get_connection", fail)
    uploader = Neo4jUploader(uri="bolt://private", user="private", password="private")
    with pytest.raises(RuntimeError, match="Neo4j") as failure:
        uploader.upload(path)
    assert "private" not in repr(uploader) + str(failure.value) + caplog.text


def test_document_replacement_uses_appears_in_and_preserves_other_provenance():
    session = _FakeSession(
        {
            "chunk_ids": ["chunk:old"],
            "entity_ids": ["entity:alice"],
        }
    )

    upload.replace_documents(session, ["document:one"])

    all_queries = "\n".join(_queries(session))
    assert "OPTIONAL MATCH (entity:Entity)-[:APPEARS_IN]->(chunk)" in all_queries
    assert "NOT type(relationship) IN ['APPEARS_IN', 'PART_OF', 'NEXT']" in all_queries
    assert "SET relationship.sourceChunkIds = remaining_chunk_ids" in all_queries
    assert "relationship.evidenceSentences = []" not in all_queries
    assert "NOT EXISTS { MATCH (entity)-[:APPEARS_IN]->(:Chunk) }" in all_queries
    assert "MENTIONS" not in all_queries


def test_streaming_builder_uses_same_schema_and_structural_relationships():
    session = _FakeSession()
    builder = Neo4jGraphBuilder(session)

    builder.merge_structural_edge("entity:alice", "chunk:one", "appears_in")
    builder.clear_database()

    all_queries = "\n".join(_queries(session))
    assert all_queries.count("CREATE CONSTRAINT") == 6
    assert "MERGE (a)-[:APPEARS_IN]->(b)" in all_queries
    assert "DROP CONSTRAINT" not in all_queries
    assert "DROP INDEX" not in all_queries


def test_relationship_type_is_safe_for_generated_cypher():
    assert _safe_rel_type("works at / for") == "WORKS_AT___FOR"
    assert _safe_rel_type("123") == "REL_123"
    assert _safe_rel_type("---") == "RELATION"


def test_downloaded_view_can_be_validated_without_losing_evidence(tmp_path, monkeypatch):
    nodes = [{"id": "Alice", "type": "PERSON"}, {"id": "Acme", "type": "ORG"}]

    class DownloadSession(_FakeSession):
        def run(self, query, **parameters):
            if "properties(n)" in query:
                return [{"node": node} for node in nodes]
            return [
                {
                    "source": "Alice",
                    "target": "Acme",
                    "predicate": "works-at",
                    "evidence": [json.dumps({"source": s}) for s in ("editor", "reviewer")],
                    "sentences": [],
                    "chunks": [],
                }
            ]

    path = tmp_path / "view.json"
    driver = _FakeDriver(DownloadSession())
    monkeypatch.setattr(upload, "_get_connection", lambda **kwargs: driver)
    upload.download_graph(path)
    assert driver.closed
    actual, rows = upload.validate_upload(json.loads(path.read_text()))
    assert actual == nodes
    assert [(r["source"], r["predicate"], r["target"], r["evidence_source"]) for r in rows] == [
        ("Alice", "works-at", "Acme", source) for source in ("editor", "reviewer")
    ]


def test_driver_closes_if_upload_fails_and_does_not_log_secrets(tmp_path, monkeypatch, caplog):
    class BrokenSession(_FakeSession):
        def run(self, query, **parameters):
            raise RuntimeError("private.example")

    driver = _FakeDriver(BrokenSession())
    monkeypatch.setattr(upload, "_get_connection", lambda **kwargs: driver)
    path = tmp_path / "kg.json"
    path.write_text('{"entities":[],"triples":[]}')
    with pytest.raises(RuntimeError, match="Neo4j") as failure:
        upload.upload_graph(path)
    assert driver.closed
    assert "private.example" not in str(failure.value) + caplog.text
