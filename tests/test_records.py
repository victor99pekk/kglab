"""Independent v1 fixture and persistence checks for the shared records."""

import json
from dataclasses import replace

import pytest

from kglab._shared.identity import exact_digest
from kglab._shared.records import (
    SCHEMA_VERSION,
    Candidate,
    Dataset,
    Entity,
    Evidence,
    Extraction,
    Fact,
    Labels,
    Snapshot,
    from_record,
    input_digest,
    make_chunk,
    make_mention,
    revision,
    to_record,
    validate,
)
from kglab._shared.types import Document


@pytest.fixture
def snapshot():
    doc = Document("🌱 Zoë works at Acme.", "https://example/A", "A", metadata={"tags": ["α"]})
    whole = make_chunk(doc, 0, len(doc.content))
    shorter = make_chunk(doc, 2, len(doc.content))
    zoe = make_mention(doc, 2, 5, "PERSON", "Z")
    acme = make_mention(doc, 15, 19, "ORG")
    candidates = [
        Candidate(zoe.id, "works_at", acme.id, chunk.id, 2, 20) for chunk in (whole, shorter)
    ]
    method = exact_digest({"transforms": [], "chunker": "whole:1", "extractor": "rules:2"})
    extraction = Extraction([doc], [shorter, whole], [acme, zoe], candidates, method)
    entities = [Entity("z", "Zoë", "PERSON", ["Zoë", "Z"]), Entity("a", "Acme", "ORG")]
    spans = [Evidence("A", c.chunk_id, c.start, c.end) for c in candidates]
    fact = Fact("z", "works_at", "a", [Evidence("reviewer"), *spans])
    return Snapshot(extraction, {zoe.id: "z", acme.id: "a"}, entities, [fact])


def test_overlap_unicode_roundtrip(snapshot):
    ext = snapshot.extraction
    doc = ext.documents[0]
    assert [m.name for m in ext.mentions] == ["Zoë", "Acme"]
    assert ext.chunks[1].text == "Zoë works at Acme."
    assert {c.subject for c in ext.candidates} == {make_mention(doc, 2, 5, "PERSON").id}
    assert snapshot.entities[1].aliases == ("Z", "Zoë")
    assert len(snapshot.facts[0].evidence) == 3
    for value in (ext, snapshot):
        record = to_record(value)
        assert record["schema_version"] == SCHEMA_VERSION == 1
        assert record == json.loads(json.dumps(record))
        restored = from_record(type(value), record)
        assert restored == value
        assert to_record(restored) == record
    assert to_record(snapshot)["extraction"] == to_record(ext)


def test_ordered_input_is_separate_from_preparation_and_canonical_snapshot(snapshot):
    ext = snapshot.extraction
    doc = ext.documents[0]
    other = replace(doc, doc_id="a", source="https://example/a")
    assert revision(doc) == revision(other)
    assert make_chunk(doc, 0, 5).id != make_chunk(other, 0, 5).id
    assert make_mention(doc, 2, 5, "PERSON").id != make_mention(other, 2, 5, "PERSON").id
    changed = replace(doc, content=doc.content[:-1] + "!")
    assert revision(changed) != revision(doc)
    assert make_mention(doc, 2, 5, "PERSON").id != make_mention(changed, 2, 5, "PERSON").id
    assert input_digest([doc]) != input_digest([replace(doc, source=other.source)])
    forward = replace(ext, documents=[doc, other])
    reverse = replace(ext, documents=[other, doc])
    assert to_record(reverse)["input_digest"] == input_digest(iter([other, doc]))
    assert input_digest(forward.documents) != input_digest(reverse.documents)
    assert reverse.fingerprint == forward.fingerprint == ext.fingerprint
    assert replace(snapshot, extraction=forward) == replace(snapshot, extraction=reverse)
    payload = to_record(reverse)
    payload["documents"].reverse()
    with pytest.raises(ValueError, match="digest"):
        from_record(Extraction, payload)


def test_metadata_is_detached_and_only_operational_fields_ignored(snapshot):
    metadata = {"tags": ["vi"], "timestamp": 1, "duration": 7, "machine_path": "/tmp"}
    doc = replace(snapshot.extraction.documents[0], metadata=metadata)
    ext = replace(snapshot.extraction, documents=[doc])
    graph = replace(snapshot, extraction=ext)
    data = to_record(ext)
    restored = from_record(Extraction, data)
    metadata["tags"].clear()
    doc.metadata["tags"].clear()
    data["documents"][0]["metadata"]["tags"].clear()
    assert restored.documents[0].metadata["tags"] == ["vi"]
    assert ext == restored == graph.extraction
    assert to_record(restored)["documents"][0]["metadata"]["timestamp"] == 1
    ext.documents[0].metadata = {"tags": ["vi"]}
    assert ext == restored
    ext.documents[0].metadata["tags"].clear()
    assert ext != restored == graph.extraction


def test_dataset_copies_labels_and_sources(snapshot):
    doc = snapshot.extraction.documents[0]
    key = snapshot.extraction.mentions[0].id
    clusters = {key: "z"}
    labels = Labels([["z", "works_at", "a"]], clusters)
    sample = Dataset([doc], labels, [doc], doc.metadata)
    clusters.clear()
    labels.clusters.clear()
    doc.metadata.clear()
    assert sample.labels.facts == (("z", "works_at", "a"),)
    assert sample.labels.clusters == {key: "z"}
    assert sample.documents == sample.more_documents
    assert sample.documents[0].metadata == sample.metadata == {"tags": ["α"]}
    with pytest.raises(ValueError, match="Duplicate"):
        Labels(labels.facts * 2, {})


@pytest.mark.parametrize("start,end", [(-1, 2), (0, 4), (0, 0), (1, 0), (True, 2), (0, 2.0)])
def test_bad_offsets(start, end):
    doc = Document("Zoë", doc_id="id")
    with pytest.raises(ValueError, match="span"):
        make_chunk(doc, start, end)
    with pytest.raises(ValueError, match="span"):
        make_mention(doc, start, end, "PERSON")


def test_conflicting_occurrence_and_case_sensitive_external_ids(snapshot):
    ext = snapshot.extraction
    zoe, acme = ext.mentions
    conflict = replace(zoe, external_id="z")
    with pytest.raises(ValueError, match="mention"):
        validate(replace(ext, mentions=[zoe, conflict, acme]))
    changed = replace(ext, mentions=[zoe, replace(acme, external_id="z")])
    with pytest.raises(ValueError, match="external"):
        validate(replace(snapshot, extraction=changed, membership={zoe.id: "z", acme.id: "z"}))


@pytest.mark.parametrize("version", [True, 1.0, "1", 0, 999, None])
def test_bad_version(snapshot, version):
    for value in (snapshot, snapshot.extraction):
        data = to_record(value)
        data["schema_version"] = version
        with pytest.raises(ValueError, match="version"):
            from_record(type(value), data)


@pytest.mark.parametrize(
    "path,value",
    [
        (("membership",), {}),
        (("entities", 0, "aliases"), {}),
        (("entities", 0, "id"), "A"),
        (("entities", 0, "id"), "absent"),
        (("facts", 0, "object"), "missing"),
        (("facts", 0, "predicate"), "part_of"),
        (("facts", 0, "predicate"), "next"),
        (("facts", 0, "predicate"), "appears_in"),
        (("facts", 0, "evidence"), []),
        (("facts", 0, "evidence", 0, "source"), "wrong"),
        (("facts", 0, "evidence", 0, "end"), 21),
        (("facts", 0, "evidence", 2, "source"), " "),
        (("facts", 0, "evidence", 2, "start"), 0),
        (("extraction", "schema_version"), 2),
        (("extraction", "documents", 0, "content"), "changed"),
        (("extraction", "chunks", 0, "text"), "wrong"),
        (("extraction", "mentions", 0, "name"), "Zoe"),
        (("extraction", "mentions", 0, "id"), "forged"),
        (("extraction", "candidates", 0, "subject"), "missing"),
        (("extraction", "candidates", 0, "chunk_id"), "missing"),
        (("extraction", "candidates", 0, "start"), -1),
    ],
)
def test_corrupt_record(snapshot, path, value):
    data = to_record(snapshot)
    row = data
    for field in path[:-1]:
        row = row[field]
    row[path[-1]] = value
    with pytest.raises(ValueError):
        from_record(Snapshot, data)


@pytest.mark.parametrize(
    "name", ["documents", "chunks", "mentions", "candidates", "entities", "facts"]
)
@pytest.mark.parametrize("bad", [{}, ""])
def test_empty_arrays_require_json_arrays(name, bad):
    empty = Snapshot(Extraction((), (), (), (), None), {}, (), ())
    data = to_record(empty)
    owner = data if name in data else data["extraction"]
    owner[name] = bad
    with pytest.raises(ValueError, match="JSON array"):
        from_record(Snapshot, data)


def test_duplicates_and_empty_ids(snapshot):
    with pytest.raises(ValueError, match="Duplicate fact"):
        validate(replace(snapshot, facts=snapshot.facts * 2))
    with pytest.raises(ValueError, match="document ID"):
        make_chunk(Document("hello"), 0, 5)
    with pytest.raises(ValueError, match="document ID"):
        validate(Extraction([Document("hello")], (), (), (), None))


@pytest.mark.parametrize(
    "metadata", [{"nested": [{1: "int key"}]}, {"x": float("nan")}, {"set": {1}}]
)
def test_reject_lossy_metadata(snapshot, metadata):
    with pytest.raises(ValueError, match="Metadata"):
        Dataset([], metadata=metadata)
    snapshot.extraction.documents[0].metadata = metadata
    with pytest.raises(ValueError, match="Metadata"):
        to_record(snapshot)


def test_reused_document_recomputes_revision_without_serializing_derived_state():
    doc = Document("Alice founded Acme.", doc_id="d")
    before = revision(doc)
    first = make_mention(doc, 0, 5, "PERSON")
    doc.content = "Alice founded Beta."
    assert before != revision(doc)
    assert revision(doc) == revision(replace(doc))
    assert first.id != make_mention(doc, 0, 5, "PERSON").id
    payload = to_record(Extraction((doc,), (), (), (), None))
    assert set(payload["documents"][0]) == {"doc_id", "content", "language", "source", "metadata"}
