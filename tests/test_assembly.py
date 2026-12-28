"""Assembly and end-to-end checks for the local graph components."""

import json
from dataclasses import replace
from pathlib import Path

import pytest

from kglab._shared.records import (
    Candidate,
    Entity,
    Evidence,
    Extraction,
    Fact,
    make_chunk,
    make_mention,
    to_record,
)
from kglab._shared.types import Document
from kglab.kg_build.build.assemble import assemble
from kglab.kg_build.resolve.local import exact

FIXTURES = Path(__file__).parent / "fixtures" / "kg"
CASES = json.loads((FIXTURES / "cases.json").read_text(encoding="utf-8"))
ALICE = "entity:27916ba7f2eb3245563b"
BOB = "entity:feee201781f4ff866838"
ACME = "entity:d77f73066ef89b39cd73"
BETA = "entity:d0972857329f4d09033e"


def _records(name):
    """Build raw sightings by source offsets, without passing reference keys to resolution."""
    case = CASES[name]
    documents = tuple(
        Document(row["text"], row["source"], row["id"], row["language"])
        for row in case["documents"]
    )
    chunks, mentions, candidates = [], [], []
    for doc in documents:
        spans = case.get("chunks", [{"doc_id": doc.doc_id, "start": 0, "end": len(doc.content)}])
        for span in spans:
            if span["doc_id"] != doc.doc_id:
                continue
            chunk = make_chunk(doc, span["start"], span["end"])
            chunks.append(chunk)
            local = [
                make_mention(doc, m["start"], m["end"], m["type"], m.get("external_id"))
                for m in case["mentions"]
                if m["doc_id"] == doc.doc_id and chunk.start <= m["start"] < m["end"] <= chunk.end
            ]
            mentions.extend(local)
            for row in case["evidence"]:
                start, end = row["start"], row["end"]
                if row["doc_id"] == doc.doc_id and chunk.start <= start < end <= chunk.end:
                    left, right = [m.id for m in local if start <= m.start < m.end <= end]
                    candidates.append(Candidate(left, row["fact"][1], right, chunk.id, start, end))
    return Extraction(documents, tuple(chunks), tuple(mentions), tuple(candidates), "fixture")


def _triples(snapshot):
    return {(f.subject, f.predicate, f.object) for f in snapshot.facts}


@pytest.mark.parametrize("name", CASES)
def test_fixture_order_and_source_spans(name):
    ext = _records(name)
    membership = exact(ext.mentions)
    assert list(membership.items()) == list(exact(tuple(reversed(ext.mentions))).items())
    result = assemble(ext, membership)
    reverse = replace(
        ext,
        documents=ext.documents[::-1],
        chunks=ext.chunks[::-1],
        mentions=ext.mentions[::-1],
        candidates=ext.candidates[::-1],
    )
    assert to_record(assemble(reverse, dict(reversed(membership.items())))) == to_record(result)
    expected = CASES[name]["expected"]
    assert len(result.entities) == (4 if name == "aliases" else expected["entities"])
    assert len(result.membership) == len(result.extraction.mentions) == expected["mentions"]
    assert len(result.facts) == expected["facts"]
    assert result.extraction.candidates == ext.candidates
    assert {(e.source, e.start, e.end) for f in result.facts for e in f.evidence} == {
        (row["doc_id"], row["start"], row["end"]) for row in CASES[name]["evidence"]
    }


def test_identified_namesakes_are_distinct():
    ext = _records("namesakes")
    membership = exact(ext.mentions)
    assert _triples(assemble(ext, membership)) == {
        ("entity:external:staff:1", "works_at", ACME),
        ("entity:external:staff:2", "works_at", BETA),
    }
    first, _, second, _ = ext.mentions
    assert len(set(exact((first, replace(second, external_id="STAFF:1"))).values())) == 2
    membership[second.id] = membership[first.id]
    with pytest.raises(ValueError, match="Conflicting external"):
        assemble(ext, membership)
    conflict = replace(ext, mentions=(*ext.mentions, replace(first, external_id="staff:9")))
    with pytest.raises(ValueError, match="mention"):
        exact(conflict.mentions)
    with pytest.raises(ValueError, match="mention"):
        assemble(conflict, membership)


def test_alias_preserves_occurrences_and_original_spelling():
    ext = _records("aliases")
    full, _, short, _ = ext.mentions
    membership = exact(ext.mentions)
    assert membership[full.id] != membership[short.id]
    membership[short.id] = membership[full.id] = "musician"
    result = assemble(ext, membership)
    membership.clear()
    assert result.membership[full.id] == result.membership[short.id] == "musician"
    assert Entity("musician", "Zoë Müller", "PERSON", ("Zoë",)) in result.entities
    assert _triples(result) == {("musician", "works_at", ACME), ("musician", "founded", BETA)}
    assert result.extraction.mentions == ext.mentions
    identified = tuple(replace(m, external_id="artist:1") for m in (full, short))
    assert set(exact(identified).values()) == {"entity:external:artist:1"}
    split = replace(ext, mentions=identified, candidates=())
    with pytest.raises(ValueError, match="external ID"):
        assemble(split, {full.id: "one", short.id: "two"})


def test_normalized_name_and_type_keep_original_forms():
    doc = Document("Zoë  Müller ZOE\u0308 MÜLLER", doc_id="text")
    first = make_mention(doc, 0, 11, "PERSON")
    second = make_mention(doc, 12, len(doc.content), " person ")
    org = make_mention(doc, 0, 11, "ORG")
    ext = Extraction((doc,), (), (first, second, org), (), None)
    membership = exact(ext.mentions)
    assert membership[first.id] == membership[second.id] != membership[org.id]
    result = assemble(ext, membership)
    person = next(e for e in result.entities if e.id == membership[first.id])
    assert {person.name, *person.aliases} == {first.name, second.name}
    assert {m.type for m in result.extraction.mentions} == {"PERSON", " person ", "ORG"}
    with pytest.raises(ValueError, match="Conflicting types"):
        assemble(ext, dict.fromkeys(membership, "all"))


def test_two_predicates_and_reverse_direction_do_not_overwrite():
    ext = _records("two_predicates")
    candidate = ext.candidates[0]
    reverse = replace(candidate, subject=candidate.object, object=candidate.subject)
    ext = replace(ext, candidates=(*ext.candidates, reverse))
    result = assemble(ext, exact(ext.mentions))
    assert _triples(result) == {
        (ALICE, "works_at", ACME),
        (ALICE, "founded", ACME),
        (ACME, candidate.predicate, ALICE),
    }
    assert all(len(f.evidence) == 1 for f in result.facts)


def test_overlapping_chunks_retain_both_citations_once():
    ext = _records("overlapping_chunks")
    assert len(ext.mentions) == 8
    repeated = replace(ext, candidates=ext.candidates * 2)
    result = assemble(repeated, exact(ext.mentions))
    assert len(result.extraction.mentions) == 6
    assert len(result.extraction.candidates) == 4
    evidence = tuple(Evidence("overlap-1", chunk.id, 21, 39) for chunk in ext.chunks)
    assert Fact(BOB, "works_at", ACME, evidence) in result.facts


def test_distinct_passages_and_sources_union_per_fact():
    sentence = "Alice works at Acme."
    docs = (Document(f"{sentence} {sentence}", doc_id="A"), Document(sentence, doc_id="D"))
    chunks = tuple(make_chunk(doc, 0, len(doc.content)) for doc in docs)
    mentions, candidates = [], []
    for doc, chunk in zip(docs, chunks, strict=True):
        for start in range(0, len(doc.content), len(sentence) + 1):
            person = make_mention(doc, start, start + 5, "PERSON")
            org = make_mention(doc, start + 15, start + 19, "ORG")
            mentions.extend((person, org))
            candidates.append(Candidate(person.id, "works_at", org.id, chunk.id, start, start + 20))
    ext = Extraction(docs, chunks, tuple(mentions), tuple(candidates), None)
    (fact,) = assemble(ext, exact(ext.mentions)).facts
    assert {(e.source, e.start, e.end) for e in fact.evidence} == {
        ("A", 0, 20),
        ("A", 21, 41),
        ("D", 0, 20),
    }


def test_incomplete_ambiguous_and_unknown_assignments_fail():
    ext = _records("false_claim")
    membership = exact(ext.mentions)
    unused = ext.mentions[1].id
    assert membership[unused] == BETA
    for invalid in (
        {key: value for key, value in membership.items() if key != unused},
        {**membership, "unknown": ALICE},
        {**membership, unused: [ACME, BETA]},
        {**membership, unused: " "},
        {**membership, unused: ext.documents[0].doc_id},
        {**membership, unused: ext.chunks[0].id},
    ):
        with pytest.raises(ValueError):
            assemble(ext, invalid)
    with pytest.raises(TypeError, match="mapping"):
        assemble(ext, list(membership.items()))


def test_no_structural_entities_or_unsupported_self_merges():
    ext = _records("aliases")
    doc = ext.documents[0]
    for record in (doc, ext.chunks[0]):
        with pytest.raises(TypeError, match="Mention"):
            exact((record,))
    for kind in (" Chunk ", "DOCUMENT"):
        bad = make_mention(doc, 2, 12, kind)
        with pytest.raises(ValueError, match="type"):
            exact((bad,))
        with pytest.raises(ValueError, match="type"):
            assemble(replace(ext, mentions=(bad,), candidates=()), {bad.id: "bad"})
    full, _, short, _ = ext.mentions
    relation = Candidate(full.id, "knows", short.id, ext.chunks[0].id, 0, len(doc.content))
    membership = exact(ext.mentions)
    membership[short.id] = membership[full.id]
    with pytest.raises(ValueError, match="self-merge"):
        assemble(replace(ext, candidates=(relation,)), membership)


def test_missing_endpoint_never_becomes_a_placeholder():
    case = json.loads((FIXTURES / "invalid.json").read_text(encoding="utf-8"))["missing_endpoint"]
    (row,) = case["documents"]
    doc = Document(row["text"], row["source"], row["id"])
    chunk = make_chunk(doc, 0, len(doc.content))
    mention = make_mention(doc, 0, 5, "PERSON")
    bad = Candidate(mention.id, "works_at", "missing", chunk.id, 0, chunk.end)
    ext = Extraction((doc,), (chunk,), (mention,), (bad,), None)
    with pytest.raises(ValueError, match="Unknown candidate endpoint"):
        assemble(ext, exact(ext.mentions))


def test_fixture_to_json(tmp_path):
    """Run real sources, chunking, rules, assembly and persistence without reference labels."""
    from kglab.data import tiny
    from kglab.kg_build.extract.local import rules
    from kglab.kg_export.snapshot import load_json, save_json, to_networkx
    from kglab.preprocess.local import sentences

    sample = tiny()
    documents = sample.documents
    chunks, mentions, candidates = [], [], []
    for doc in documents:
        for chunk in sentences(doc):
            chunks.append(chunk)
            found, claims = rules(doc, chunk)
            mentions.extend(found)
            candidates.extend(claims)
    ext = Extraction(documents, tuple(chunks), tuple(mentions), tuple(candidates), None)
    snapshot = assemble(ext, exact(ext.mentions))
    assert len(snapshot.membership) == 4
    assert sample.labels is not None
    assert set(sample.labels.clusters) == set(snapshot.membership)
    assert all(not doc.metadata for doc in documents)
    assert not set(sample.labels.clusters.values()).intersection(snapshot.membership.values())
    assert len(snapshot.entities) == 3
    assert _triples(snapshot) == {(ALICE, "works_at", ACME), (BOB, "works_at", ACME)}
    path = tmp_path / "tiny.json"
    save_json(snapshot, path)
    restored = load_json(path)
    assert restored == snapshot
    assert len(to_networkx(restored)) == 7


@pytest.mark.parametrize("separator", ["\n\n", "\r\n\r\n", "\r\r", "\u2029"])
def test_source_and_extractor_agree_on_english_paragraphs(tmp_path, separator):
    from kglab.data import from_paths
    from kglab.kg_build.extract.local import rules
    from kglab.preprocess.local import sentences, whole

    path = tmp_path / "input.jsonl"
    statement = "Alice works at Acme"
    text = separator.join(["People", statement, "Places"])
    path.write_text(json.dumps({"text": text, "language": "EN-GB"}), encoding="utf-8")
    (doc,) = from_paths(path).documents
    assert doc.language == "EN-GB"
    for chunker in (sentences, whole):
        (claim,) = [claim for chunk in chunker(doc) for claim in rules(doc, chunk)[1]]
        assert claim.predicate == "works_at"
        assert text[claim.start : claim.end] == statement


def test_persisted_snapshot_cannot_split_a_single_external_identity(tmp_path):
    from kglab import Graph

    ext = _records("namesakes")
    graph = Graph(assemble(ext, exact(ext.mentions)))
    path = tmp_path / "split.json"
    graph.save(path)
    stored = json.loads(path.read_text(encoding="utf-8"))
    people = [m for m in stored["extraction"]["mentions"] if m["external_id"]]
    people[1]["external_id"] = people[0]["external_id"]
    path.write_text(json.dumps(stored), encoding="utf-8")
    with pytest.raises(ValueError, match="external ID"):
        Graph.load(path)
