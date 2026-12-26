"""Hand-computed checks for scoring snapshots and explaining their differences."""

import json
from dataclasses import replace
from itertools import permutations
from pathlib import Path
from random import Random

import networkx as nx
import pytest

from kglab._shared.records import (
    Candidate,
    Entity,
    Evidence,
    Extraction,
    Fact,
    Labels,
    Snapshot,
    make_chunk,
    make_mention,
)
from kglab._shared.types import Document
from kglab.benchmark_pipeline import BenchmarkRunner
from kglab.data import tiny
from kglab.kg_build.build.assemble import assemble
from kglab.kg_build.extract.local import rules
from kglab.kg_build.resolve.local import exact
from kglab.kg_eval import QualityEvaluator, differences, evaluate_kg, metrics, score
from kglab.kg_eval.comparison import _pair_up
from kglab.pipelines import Baseline
from kglab.preprocess.local import sentences, whole

FIXTURES = Path(__file__).parent / "fixtures" / "kg"
CASES = json.loads((FIXTURES / "cases.json").read_text(encoding="utf-8"))
PREDICTIONS = json.loads((FIXTURES / "scores.json").read_text(encoding="utf-8"))["predictions"]
ALICE, BOB, ACME = "person:alice", "person:bob", "org:acme"
SECTIONS = ("mentions", "entities", "facts", "resolution")
EMPTY = Snapshot(Extraction((), (), (), (), None), {}, (), ())


def _build(documents, resolver=exact, chunker=sentences):
    """Run the real chunker, extractor, resolver and assembler."""
    chunks, mentions, candidates = [], [], []
    for doc in documents:
        for chunk in chunker(doc):
            found, claims = rules(doc, chunk)
            chunks.append(chunk)
            mentions.extend(found)
            candidates.extend(claims)
    mentions = tuple(dict.fromkeys(mentions))
    ext = Extraction(tuple(documents), tuple(chunks), mentions, tuple(candidates), None)
    return assemble(ext, resolver(mentions))


def _case(name, resolve=None):
    """Build a fixture case and its labels. By default every reference key is one entity."""
    case = CASES[name]
    docs = {row["id"]: Document(row["text"], row["source"], row["id"]) for row in case["documents"]}
    rows = case.get("chunks") or [
        {"doc_id": key, "start": 0, "end": len(doc.content)} for key, doc in docs.items()
    ]
    chunks = [make_chunk(docs[c["doc_id"]], c["start"], c["end"]) for c in rows]
    mentions = {
        make_mention(docs[m["doc_id"]], m["start"], m["end"], m["type"]): m["key"]
        for m in case["mentions"]
    }
    candidates = [
        Candidate(left.id, row["fact"][1], right.id, chunk.id, row["start"], row["end"])
        for row in case["evidence"]
        for chunk in chunks
        for left, left_key in mentions.items()
        for right, right_key in mentions.items()
        if [left_key, right_key] == [row["fact"][0], row["fact"][2]]
        and all(
            m.doc_id == row["doc_id"] and row["start"] <= m.start < m.end <= row["end"]
            for m in (left, right)
        )
        and chunk.doc_id == row["doc_id"]
        and chunk.start <= row["start"] < row["end"] <= chunk.end
    ]
    labels = Labels(tuple(case["facts"]), {m.id: key for m, key in mentions.items()})
    ext = Extraction(tuple(docs.values()), tuple(chunks), tuple(mentions), tuple(candidates), None)
    membership = {m.id: (resolve or (lambda _, key: key))(m, key) for m, key in mentions.items()}
    return assemble(ext, membership), labels


def _rename(snapshot, name=lambda i: f"node:{100 - i}"):
    """Give every entity a new ID, in the reverse of the previous order."""
    ids = {entity.id: name(i) for i, entity in enumerate(snapshot.entities)}
    return replace(
        snapshot,
        membership={key: ids[target] for key, target in snapshot.membership.items()},
        entities=tuple(replace(e, id=ids[e.id]) for e in snapshot.entities),
        facts=tuple(
            replace(f, subject=ids[f.subject], object=ids[f.object]) for f in snapshot.facts
        ),
    )


def _merge_people(mentions):
    """The mistaken resolver: Alice and Bob become one person."""
    return {m.id: "acme" if m.name == "Acme" else "person" for m in mentions}


def _rates(section):
    return tuple(section[key] for key in ("tp", "fp", "fn", "precision", "recall", "f1"))


def _without_ids(value):
    if isinstance(value, dict):
        return {key: _without_ids(item) for key, item in value.items() if key != "id"}
    return [_without_ids(item) for item in value] if isinstance(value, list) else value


def _kinds(records):
    return [record["kind"] for record in records]


# ── Scores ──────────────────────────────────────────────────────


@pytest.mark.parametrize("chunker", [sentences, whole])
def test_tiny_dataset_through_the_real_components(chunker):
    sample = tiny()
    result = score(_build(sample.documents, chunker=chunker), sample.labels)

    assert result["counts"] == {
        "documents": 2,
        "chunks": 2,
        "mentions": 4,
        "entities": 3,
        "facts": 2,
        "evidence": 2,
        "evidence_spans": 2,
    }
    assert result["structure"] == {
        "documents_without_mentions": 0,
        "entities_without_mentions": 0,
        "entities_without_facts": 0,
        "facts_with_manual_evidence": 0,
        "connected_components": 1,
    }
    assert _rates(result["mentions"]) == (4, 0, 0, 1, 1, 1)
    assert _rates(result["entities"]) == (3, 0, 0, 1, 1, 1)
    assert _rates(result["facts"]) == (2, 0, 0, 1, 1, 1)
    # Only the two Acme occurrences form a pair.
    assert _rates(result["resolution"]) == (1, 0, 0, 1, 1, 1)
    assert {result[name]["status"] for name in SECTIONS} == {"scored"}
    assert not any("overall" in key for key in result)
    assert json.loads(json.dumps(result, allow_nan=False)) == result


@pytest.mark.parametrize("name", PREDICTIONS)
def test_known_fact_scores(name):
    sample = tiny()
    base = _build(sample.documents)
    by_name = {e.name: e.id for e in base.entities}
    ids = {ALICE: by_name["Alice"], BOB: by_name["Bob"], ACME: by_name["Acme"]}
    cited = base.facts[0].evidence
    facts = tuple(Fact(ids[s], p, ids[o], cited) for s, p, o in PREDICTIONS[name]["facts"])
    result = score(replace(base, facts=facts), sample.labels)["facts"]

    expected = PREDICTIONS[name]["expected"]
    assert {key: result[key] for key in expected} == expected
    if name == "spurious_employment":
        assert result["f1"] == 0.8
        assert [row["reference"] for row in result["extra"]] == [[ALICE, "works_at", BOB]]
    if name == "reversed_direction":
        assert [row["reference"] for row in result["extra"]] == [[ACME, "works_at", BOB]]
        assert result["missing"] == [[BOB, "works_at", ACME]]
    if name == "structural_only":
        assert result["status"] == "no_predictions"


def test_more_evidence_adds_no_credit():
    sample = tiny()
    repeat = sample.more_documents[1]
    result = score(_build((*sample.documents, repeat)), sample.labels)
    assert (result["counts"]["facts"], result["counts"]["evidence"]) == (2, 3)
    assert _rates(result["facts"]) == (2, 0, 0, 1, 1, 1)
    # D is not labeled: its mentions are extra, but its pairs are not judged.
    assert _rates(result["mentions"])[:3] == (4, 2, 0)
    assert _rates(result["resolution"])[:3] == (1, 0, 0)

    snapshot, labels = _case("overlapping_chunks")
    result = score(snapshot, labels)
    assert (result["counts"]["evidence"], result["counts"]["evidence_spans"]) == (4, 3)
    assert _rates(result["facts"]) == (3, 0, 0, 1, 1, 1)


@pytest.mark.parametrize("name", CASES)
def test_reference_clusters_score_perfectly_under_any_ids(name):
    snapshot, labels = _case(name)
    expected = CASES[name]["expected"]
    result = score(snapshot, labels)
    assert _rates(result["entities"])[:3] == (expected["entities"], 0, 0)
    assert _rates(result["facts"])[:3] == (expected["facts"], 0, 0)
    assert result["resolution"]["tp"] == expected["same_entity_pairs"]
    assert _without_ids(score(_rename(snapshot), labels)) == _without_ids(result)


def test_false_merge_is_scored_and_located():
    sample = tiny()
    result = score(_build(sample.documents, _merge_people), sample.labels)

    assert _rates(result["entities"])[:3] == (2, 0, 1)
    assert result["entities"]["missing"] == [BOB]
    # Both facts collapse into Alice's, since Alice occurs first.
    assert _rates(result["facts"]) == (1, 0, 1, 1, 0.5, 2 / 3)
    assert result["facts"]["missing"] == [[BOB, "works_at", ACME]]
    assert _rates(result["resolution"]) == (1, 1, 0, 0.5, 1, 2 / 3)
    (merge,) = result["resolution"]["merges"]
    assert merge["entity"]["id"] == "person"
    assert merge["references"] == [
        {
            "reference": ALICE,
            "occurrences": [
                {"source": "A", "start": 0, "end": 5, "text": "Alice", "type": "PERSON"}
            ],
        },
        {
            "reference": BOB,
            "occurrences": [{"source": "B", "start": 0, "end": 3, "text": "Bob", "type": "PERSON"}],
        },
    ]


def test_same_name_occurrences_are_judged_separately():
    separate, labels = _case("namesakes")
    result = score(separate, labels)["resolution"]
    assert result["status"] == "no_eligible_pairs"
    assert _rates(result) == (0, 0, 0, None, None, None)

    merged, _ = _case("namesakes", lambda m, key: m.name)
    result = score(merged, labels)
    assert result["resolution"]["status"] == "no_reference"
    assert _rates(result["resolution"]) == (0, 1, 0, 0, None, 0)
    assert _rates(result["facts"])[:3] == (1, 1, 1)

    split, labels = _case("aliases", lambda m, key: m.name)
    result = score(split, labels)
    assert result["resolution"]["status"] == "no_predictions"
    assert _rates(result["resolution"]) == (0, 0, 1, None, 0, 0)
    (row,) = result["resolution"]["splits"]
    assert [part["entity"]["name"] for part in row["entities"]] == ["Zoë Müller", "Zoë"]
    assert [e["name"] for e in result["entities"]["extra"]] == ["Zoë"]


def test_no_labels_and_zero_denominators_are_distinct():
    sample = tiny()
    result = score(_build(sample.documents))
    assert result["counts"]["facts"] == 2
    assert {result[name]["status"] for name in SECTIONS} == {"no_labels"}
    assert all(set(_rates(result[name])) == {None} for name in SECTIONS)

    result = score(EMPTY, sample.labels)
    assert {result[name]["status"] for name in SECTIONS} == {"no_predictions"}
    assert _rates(result["facts"]) == (0, 0, 2, None, 0, 0)
    assert _rates(result["resolution"]) == (0, 0, 1, None, 0, 0)
    assert result["resolution"]["not_extracted"] == 1
    assert len(result["mentions"]["missing"]) == 4

    nothing = Labels((), {})
    result = score(_build(sample.documents), nothing)
    assert result["facts"]["status"] == "no_reference"
    assert _rates(result["facts"]) == (0, 2, 0, 0, None, 0)
    assert result["resolution"]["status"] == "no_eligible_pairs"
    result = score(EMPTY, nothing)
    assert result["facts"]["status"] == "nothing_to_score"
    assert _rates(result["facts"]) == (0, 0, 0, None, None, None)


def test_unsupported_labels_and_other_spans_earn_no_credit():
    sample = tiny()
    labels = Labels((*sample.labels.facts, (ALICE, "founded", "org:beta")), sample.labels.clusters)
    result = score(_build(sample.documents), labels)
    assert result["entities"]["unsupported"] == result["entities"]["missing"] == ["org:beta"]
    assert _rates(result["entities"])[:3] == (3, 0, 1)
    assert _rates(result["facts"])[:3] == (2, 0, 1)

    # Alice is found with a longer span, and Acme with two types.
    doc = sample.documents[0]
    chunk = make_chunk(doc, 0, len(doc.content))
    mentions = (
        make_mention(doc, 0, 11, "PERSON"),
        make_mention(doc, 15, 19, "ORG"),
        make_mention(doc, 15, 19, "PLACE"),
    )
    ext = Extraction((doc,), (chunk,), mentions, (), None)
    result = score(assemble(ext, {m.id: m.id for m in mentions}), sample.labels)
    assert _rates(result["mentions"])[:3] == (1, 2, 3)
    assert result["mentions"]["ambiguous"] == 2


def test_alignment_maximizes_total_overlap():
    # Taking the largest overlap first would give 3 instead of 4.
    assert _pair_up({("x", 1): 3, ("x", 2): 2, ("y", 1): 2}) == {"x": 2, "y": 1}
    # With equal overlap everywhere, the edges listed first win.
    for a, b in (("x", "y"), ("y", "x")):
        assert _pair_up(dict.fromkeys([(a, 1), (a, 2), (b, 1), (b, 2)], 1)) == {a: 1, b: 2}
    assert _pair_up({}) == {}

    random = Random(5)
    for _ in range(100):
        table = [[random.randrange(4) for _ in range(4)] for _ in range(4)]
        overlap = {(i, j): n for i, row in enumerate(table) for j, n in enumerate(row) if n}
        pairs = _pair_up(overlap)
        assert len(set(pairs.values())) == len(pairs)
        best = max(sum(table[i][j] for i, j in enumerate(p)) for p in permutations(range(4)))
        assert sum(overlap[pair] for pair in pairs.items()) == best
        # Different keys in the same order give the same pairs.
        named = _pair_up({(f"l{9 - i}", f"r{9 - j}"): n for (i, j), n in overlap.items()})
        assert named == {f"l{9 - i}": f"r{9 - j}" for i, j in pairs.items()}


def test_inputs_are_checked():
    snapshot = _build(tiny().documents)
    for call in (
        lambda: score(snapshot.extraction),
        lambda: score(snapshot, tiny()),
        lambda: differences(snapshot, snapshot.extraction),
    ):
        with pytest.raises(TypeError, match="Expected"):
            call()
    broken = replace(snapshot, entities=snapshot.entities[1:])
    with pytest.raises(ValueError, match="Unknown membership target"):
        score(broken)
    with pytest.raises(ValueError, match="Unknown membership target"):
        differences(snapshot, broken)


# ── Differences ─────────────────────────────────────────────────


@pytest.mark.parametrize("name", CASES)
def test_renamed_ids_are_not_a_difference(name):
    snapshot, _ = _case(name)
    assert differences(snapshot, snapshot) == []
    assert differences(snapshot, _rename(snapshot)) == []


def test_mistaken_merge_is_explained():
    documents = tiny().documents
    good, bad = _build(documents), _build(documents, _merge_people)
    merge, moved = records = differences(good, bad)

    assert merge["kind"] == "merge"
    assert merge["ambiguous"] is False
    assert merge["summary"] == "'Alice' (A[0:5]), 'Bob' (B[0:3]) became one entity 'Alice'"
    assert [part["name"] for part in merge["before"]] == ["Alice", "Bob"]
    assert merge["before"][1]["occurrences"] == [
        {"source": "B", "start": 0, "end": 3, "text": "Bob", "type": "PERSON"}
    ]
    assert merge["after"] == [{"id": "person", "name": "Alice", "type": "PERSON"}]

    # Bob's fact is neither lost nor new support for Alice. It moved.
    assert moved["kind"] == "endpoints_changed"
    assert moved["changed"] == ["subject"]
    assert moved["summary"] == "Bob works_at Acme became Alice works_at Acme (B[0:18])"
    assert moved["evidence"] == [
        {"source": "B", "start": 0, "end": 18, "text": "Bob works at Acme."}
    ]
    assert json.loads(json.dumps(records)) == records
    assert _without_ids(differences(_rename(good), _rename(bad))) == _without_ids(records)

    split, moved = differences(bad, good)
    assert (split["kind"], moved["kind"]) == ("split", "endpoints_changed")
    assert [part["name"] for part in split["after"]] == ["Alice", "Bob"]
    assert moved["after"]["subject"]["name"] == "Bob"


def test_moved_occurrence_is_a_split_and_a_merge():
    snapshot, _ = _case("aliases")
    ids = {m.name: m.id for m in snapshot.extraction.mentions}
    moved = {**snapshot.membership, ids["Zoë"]: "beta", ids["Beta"]: "other"}
    split = assemble(snapshot.extraction, moved)
    assert _kinds(differences(snapshot, split)) == ["split", "endpoints_changed"]
    three = {**moved, ids["Acme"]: "beta"}
    ext = replace(
        snapshot.extraction,
        candidates=(),
        mentions=tuple(m for m in snapshot.extraction.mentions if m.name != "Zoë Müller"),
    )
    three.pop(ids["Zoë Müller"])
    # Types differ, so the assembler would reject this resolution. Compare it anyway.
    entities = (Entity("beta", "Zoë", "PERSON"), Entity("other", "Beta", "ORG"))
    result = differences(snapshot, Snapshot(ext, three, entities, ()))
    assert _kinds(result) == ["merge", "fact_lost", "fact_lost"]


def test_evidence_changes_without_a_gained_fact():
    sample = tiny()
    before = _build(sample.documents)
    after = _build((*sample.documents, sample.more_documents[1]))
    (record,) = differences(before, after)
    assert record["kind"] == "evidence_changed"
    assert record["ambiguous"] is False
    assert record["lost"] == []
    assert record["gained"] == [
        {"source": "D", "start": 0, "end": 20, "text": "Alice works at Acme."}
    ]
    (record,) = differences(after, before)
    assert (len(record["lost"]), record["gained"]) == (1, [])


def test_evidence_lost_during_a_merge_is_reported():
    sample = tiny()
    documents = (*sample.documents, Document("Bob works at Acme.", doc_id="E"))
    good, bad = _build(documents), _build(documents, _merge_people)
    (fact,) = bad.facts
    bad = replace(bad, facts=(replace(fact, evidence=fact.evidence[:2]),))
    records = differences(good, bad)
    assert _kinds(records) == ["merge", "endpoints_changed", "evidence_changed"]
    assert records[2]["before"]["subject"]["name"] == "Bob"
    assert [row["source"] for row in records[2]["lost"]] == ["E"]


def test_chunk_boundaries_alone_are_not_a_difference():
    documents = (Document("Alice works at Acme. Bob founded Beta.", doc_id="two"),)
    coarse = _build(documents, chunker=whole)
    span = [make_chunk(documents[0], 0, 20), make_chunk(documents[0], 21, 38)]
    fine = _build(documents, chunker=lambda _: span)
    assert len(fine.extraction.chunks) == 2
    assert len(coarse.extraction.chunks) == 1
    assert differences(fine, coarse) == []


def test_lost_gained_replaced_and_reversed_facts():
    documents = tiny().documents
    base = _build(documents)
    ids = {e.name: e.id for e in base.entities}
    alice, bob = sorted(base.facts, key=lambda f: f.evidence[0].source)

    (record,) = differences(base, replace(base, facts=(alice,)))
    assert (record["kind"], record["after"], record["ambiguous"]) == ("fact_lost", None, False)
    assert record["evidence"][0]["source"] == "B"
    (record,) = differences(replace(base, facts=(alice,)), base)
    assert (record["kind"], record["before"]) == ("fact_gained", None)

    backwards = replace(bob, subject=bob.object, object=bob.subject)
    (record,) = differences(base, replace(base, facts=(alice, backwards)))
    assert record["kind"] == "endpoints_changed"
    assert record["changed"] == ["subject", "object"]

    replaced = replace(bob, object=ids["Alice"])
    (record,) = differences(base, replace(base, facts=(alice, replaced)))
    assert (record["kind"], record["changed"]) == ("endpoints_changed", ["object"])

    # Another predicate, or no shared passage, is a loss and a gain.
    for other in (replace(bob, predicate="founded"), replace(replaced, evidence=alice.evidence)):
        records = differences(base, replace(base, facts=(alice, other)))
        assert _kinds(records) == ["fact_lost", "fact_gained"]


def _claim(doc, subject, obj, evidence=None):
    """One hand-built ``works_at`` snapshot from ``(start, end, type)`` spans."""
    chunk = make_chunk(doc, 0, len(doc.content))
    left, right = make_mention(doc, *subject), make_mention(doc, *obj)
    span = evidence or (0, len(doc.content))
    claim = Candidate(left.id, "works_at", right.id, chunk.id, *span)
    ext = Extraction((doc,), (chunk,), (left, right), (claim,), None)
    return assemble(ext, {m.id: m.id for m in ext.mentions})


def test_changed_spans_are_ambiguous():
    doc = Document("Alice works at Acme Corp.", doc_id="A")
    before = _claim(doc, (0, 5, "PERSON"), (15, 19, "ORG"))
    longer = _claim(doc, (0, 5, "PERSON"), (15, 24, "ORG"))
    (record,) = differences(before, longer)
    assert (record["kind"], record["ambiguous"]) == ("span_changed", True)
    assert (record["before"]["text"], record["after"]["text"]) == ("Acme", "Acme Corp")

    # The fact itself is unchanged, and its passage only shifted.
    shorter = _claim(doc, (0, 5, "PERSON"), (15, 19, "ORG"), evidence=(0, 24))
    (record,) = differences(before, shorter)
    assert (record["kind"], record["ambiguous"]) == ("evidence_changed", True)

    # Without a shared passage a reversed fact cannot be linked with certainty.
    reverse = _claim(doc, (15, 19, "ORG"), (0, 5, "PERSON"), evidence=(0, 24))
    records = differences(before, reverse)
    assert _kinds(records) == ["fact_lost", "fact_gained"]
    assert all(record["ambiguous"] for record in records)


def test_changed_document_text_is_ambiguous():
    before = _build((Document("Alice works at Acme.", doc_id="A"),))
    after = _build((Document("Update! Alice works at Acme.", doc_id="A"),))
    (record,) = differences(before, after)
    assert (record["kind"], record["ambiguous"]) == ("document_changed", True)
    assert record["before"]["revision"] != record["after"]["revision"]

    after = _build((Document("Update! Alice founded Acme.", doc_id="A"),))
    records = differences(before, after)
    assert _kinds(records) == ["document_changed", "fact_lost", "fact_gained"]
    assert all(record["ambiguous"] for record in records)
    assert records[2]["evidence"][0]["start"] == 8


def test_entities_without_facts_are_reported():
    base = _build(tiny().documents)
    ext = replace(base.extraction, candidates=())
    before, after = replace(base, extraction=ext, facts=()), EMPTY
    records = differences(before, after)
    assert _kinds(records) == ["entity_lost"] * 3
    assert [record["before"]["name"] for record in records] == ["Alice", "Acme", "Bob"]
    assert _kinds(differences(after, before)) == ["entity_gained"] * 3


def test_manual_facts_are_counted_and_matched_by_name():
    sample = tiny()
    base = _build(sample.documents)
    alice = next(e.id for e in base.entities if e.name == "Alice")
    manual = replace(
        base,
        entities=(*base.entities, Entity("manual:1", "Paris", "PLACE")),
        facts=(*base.facts, Fact(alice, "lives_in", "manual:1", (Evidence("curator"),))),
    )
    result = score(manual, sample.labels)
    assert result["structure"]["entities_without_mentions"] == 1
    assert result["structure"]["facts_with_manual_evidence"] == 1
    assert _rates(result["entities"])[:3] == (3, 1, 0)
    assert result["facts"]["f1"] == 0.8
    assert result["facts"]["extra"][0]["evidence"] == [
        {"source": "curator", "start": None, "end": None, "text": None}
    ]
    assert differences(manual, _rename(manual)) == []
    records = differences(base, manual)
    assert _kinds(records) == ["fact_gained", "entity_gained"]
    assert records[0]["summary"] == "Gained fact Alice lives_in Paris (curator)"


# ── Legacy heuristics ───────────────────────────────────────────


def test_overall_score_exists_only_in_the_named_legacy_mode(tmp_path):
    graph = nx.DiGraph([("a", "b")])
    args = graph, [{"name": "a", "type": "PERSON"}], [("a", "knows", "b", "")]
    assert "overall_score" not in QualityEvaluator().evaluate(*args)
    assert "overall_score" not in metrics.evaluate(*args)
    legacy = metrics.evaluate(*args, legacy_overall_score=True)
    assert 0 < legacy["overall_score"] < 1
    assert legacy["overall_score_mode"] == "legacy_heuristic"

    # The runner's report still reads this key from metrics.json.
    kg = dict(zip(("graph", "entities", "triples"), args, strict=True))
    evaluate_kg(kg, output_dir=tmp_path)
    saved = json.loads((tmp_path / "metrics.json").read_text(encoding="utf-8"))
    assert saved["overall_score"] == legacy["overall_score"]
    assert saved["overall_score_mode"] == "legacy_heuristic"
    assert "overall_score" not in evaluate_kg(kg, legacy_overall_score=False)


def test_duplicate_names_ignore_rows_without_a_name():
    entities = [{"name": "Acme"}, {"name": "ACME"}, {"type": "Chunk"}, {"type": "Chunk"}]
    triples = [("a", "knows", "b", "")]
    result = QualityEvaluator().duplication_level(entities, triples)
    assert result["entity_duplication_rate"] == 0.5
    unnamed = QualityEvaluator().duplication_level(entities[2:], triples)
    assert unnamed["entity_duplication_rate"] == 0.0


def test_runner_evaluates_the_default_baseline_graph(tmp_path):
    source = tmp_path / "posts.jsonl"
    source.write_text('{"id": "A", "text": "Alice works at Acme."}\n', encoding="utf-8")
    result = BenchmarkRunner(
        pipeline=Baseline, input_paths=[source], output_dir=tmp_path / "out"
    ).run()
    assert result.metrics["num_entities"] == 2
    assert result.metrics["num_triples"] == 1
    assert result.metrics["facts"]["status"] == "no_labels"
    assert "overall_score" not in result.metrics

    # Legacy callers still pass the raw graph, including unnamed chunk nodes.
    kg = Baseline().build_kg(tiny().documents)
    rates = QualityEvaluator().duplication_level(kg["entities"], kg["triples"])
    assert rates["entity_duplication_rate"] == 0.0
    assert (tmp_path / "out" / "metrics.json").is_file()


@pytest.mark.parametrize("field", ["source", "url"])
def test_provenance_change_is_visible_without_revealing_urls(field):
    doc = Document("Alice works at Acme.", doc_id="A", source="feed")
    url = "https://example.test/changed"
    other = replace(doc, source=url) if field == "source" else replace(doc, metadata={"url": url})
    (record,) = differences(_build((doc,)), _build((other,)))
    assert record["kind"] == "source_changed"
    assert record["changed"] == [field]
    assert record["before"]["source"] == record["after"]["source"] == "A"
    assert url not in json.dumps(record)


def test_repeated_citations_in_changed_text_are_counted_by_occurrence():
    sentence = "Alice works at Acme."
    once = _build((Document(sentence, doc_id="a"),))
    twice = _build((Document(f"{sentence} {sentence}", doc_id="a"),))
    for before, after, key in ((once, twice, "gained"), (twice, once, "lost")):
        changes = differences(before, after)
        assert _kinds(changes) == ["document_changed", "evidence_changed"]
        assert changes[1]["ambiguous"]
        assert changes[1][key] == [{"source": "a", "start": 21, "end": 41, "text": sentence}]
