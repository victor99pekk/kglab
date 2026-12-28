"""Check the evaluation fixtures by hand-written facts, without importing KGLab."""

import json
from itertools import combinations
from pathlib import Path
from urllib.parse import unquote, urlsplit

import pytest

ROOT = Path(__file__).resolve().parents[1]
PACKAGED = ROOT / "kglab" / "data" / "fixtures"
CASES = ROOT / "tests" / "fixtures" / "kg"

ALICE, BOB, ACME = "person:alice", "person:bob", "org:acme"
POSITIVE_CASES = [
    "namesakes",
    "aliases",
    "two_predicates",
    "overlapping_chunks",
    "false_claim",
]


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def texts_by_id(documents):
    texts = {row["id"]: row["text"] for row in documents}
    assert len(texts) == len(documents), "document IDs must be unique"
    return texts


def slice_of(texts, row):
    text = texts[row["doc_id"]]
    assert 0 <= row["start"] < row["end"] <= len(text)
    return text[row["start"] : row["end"]]


def inside(inner, outer):
    return (
        inner["doc_id"] == outer["doc_id"]
        and outer["start"] <= inner["start"]
        and inner["end"] <= outer["end"]
    )


def as_facts(rows):
    facts = {tuple(row) for row in rows}
    assert len(facts) == len(rows), "facts must be unique"
    return facts


def score(predicted, gold):
    tp, fp, fn = len(predicted & gold), len(predicted - gold), len(gold - predicted)
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": tp / (tp + fp) if tp + fp else None,
        "recall": tp / (tp + fn),
        "f1": 2 * tp / (2 * tp + fp + fn),
    }


def test_tiny_documents_match_the_shared_oracle():
    tiny = load(PACKAGED / "tiny.json")

    assert set(tiny) == {"documents", "more_documents"}
    assert [(row["id"], row["text"]) for row in tiny["documents"]] == [
        ("A", "Alice works at Acme."),
        ("B", "Bob works at Acme."),
    ]
    assert [(row["id"], row["text"]) for row in tiny["more_documents"]] == [
        ("C", "Alice never worked at Beta."),
        ("D", "Alice works at Acme."),
    ]
    rows = tiny["documents"] + tiny["more_documents"]
    assert all(set(row) == {"id", "text", "source", "language"} for row in rows)
    assert all(row["language"] == "en" for row in rows)
    assert [row["source"] for row in rows] == [f"kglab:tiny/{i}" for i in "ABCD"]


def test_tiny_labels_match_the_shared_oracle():
    texts = texts_by_id(load(PACKAGED / "tiny.json")["documents"])
    labels = load(PACKAGED / "tiny_labels.json")

    assert set(labels) == {"mentions", "facts"}
    assert all(set(row) == {"doc_id", "start", "end", "type", "key"} for row in labels["mentions"])
    assert [
        (row["doc_id"], slice_of(texts, row), row["type"], row["key"]) for row in labels["mentions"]
    ] == [
        ("A", "Alice", "PERSON", ALICE),
        ("A", "Acme", "ORG", ACME),
        ("B", "Bob", "PERSON", BOB),
        ("B", "Acme", "ORG", ACME),
    ]
    assert len({ALICE, BOB, ACME}) == 3
    assert as_facts(labels["facts"]) == {
        (ALICE, "works_at", ACME),
        (BOB, "works_at", ACME),
    }


def test_every_positive_case_is_covered():
    assert sorted(load(CASES / "cases.json")) == sorted(POSITIVE_CASES)


@pytest.mark.parametrize("name", POSITIVE_CASES)
def test_case_spans_endpoints_and_counts(name):
    case = load(CASES / "cases.json")[name]
    texts = texts_by_id(case["documents"])
    mentions, evidence = case["mentions"], case["evidence"]
    facts = as_facts(case["facts"])

    for row in mentions + evidence + case.get("chunks", []) + case.get("false_claims", []):
        assert slice_of(texts, row) == row["text"]
    keys = {row["key"] for row in mentions}
    assert {end for s, _, o in facts for end in (s, o)} <= keys
    assert {tuple(row["fact"]) for row in evidence} == facts
    for row in evidence:
        present = {m["key"] for m in mentions if inside(m, row)}
        assert {row["fact"][0], row["fact"][2]} <= present

    occurrences = {(m["doc_id"], m["start"], m["end"], m["type"]) for m in mentions}
    assert len(occurrences) == len(mentions)
    counts = {
        "documents": len(texts),
        "mentions": len(mentions),
        "entities": len(keys),
        "facts": len(facts),
        "evidence_spans": len({(e["doc_id"], e["start"], e["end"]) for e in evidence}),
        "same_entity_pairs": sum(a["key"] == b["key"] for a, b in combinations(mentions, 2)),
    }
    if "chunks" in case:
        chunks = case["chunks"]
        counts["chunks"] = len(chunks)
        counts["mention_sightings"] = sum(inside(m, c) for m in mentions for c in chunks)
        counts["evidence_sightings"] = sum(inside(e, c) for e in evidence for c in chunks)
    assert case["expected"] == counts


def test_namesakes_and_aliases_defeat_name_matching():
    cases = load(CASES / "cases.json")

    people = [m for m in cases["namesakes"]["mentions"] if m["type"] == "PERSON"]
    assert [m["text"] for m in people] == ["Alex Kim", "Alex Kim"]
    assert len({m["key"] for m in people}) == 2
    assert len({m["external_id"] for m in people}) == 2

    people = [m for m in cases["aliases"]["mentions"] if m["type"] == "PERSON"]
    assert [m["text"] for m in people] == ["Zoë Müller", "Zoë"]
    assert len({m["key"] for m in people}) == 1
    # One astral character precedes the first name: 2 code points, not 3 UTF-16 units.
    assert people[0]["start"] == 2


def test_two_predicates_share_one_directed_pair():
    facts = as_facts(load(CASES / "cases.json")["two_predicates"]["facts"])

    assert facts == {(ALICE, "founded", ACME), (ALICE, "works_at", ACME)}


def test_overlapping_chunks_overlap():
    first, second = load(CASES / "cases.json")["overlapping_chunks"]["chunks"]

    assert first["start"] < second["start"] < first["end"] < second["end"]


def test_false_claim_has_a_valid_citation_but_is_not_gold():
    case = load(CASES / "cases.json")["false_claim"]
    gold = as_facts(case["facts"])
    (claim,) = case["false_claims"]

    assert claim["text"] == "Alice never worked at Beta."
    assert tuple(claim["fact"]) == (ALICE, "works_at", "org:beta")
    assert tuple(claim["fact"]) not in gold
    result = score(gold | {tuple(claim["fact"])}, gold)
    assert (result["tp"], result["fp"], result["fn"]) == (1, 1, 0)
    assert result["f1"] == pytest.approx(2 / 3)


def test_invalid_cases_contain_only_the_described_problem():
    cases = load(CASES / "invalid.json")

    assert set(cases) == {
        "changed_revision",
        "missing_endpoint",
        "unsupported_language",
        "unknown_schema",
    }
    assert all(case["expected"] == "reject" for case in cases.values())

    revision = cases["changed_revision"]
    before, after = revision["existing"], revision["incoming"]
    assert before == load(PACKAGED / "tiny.json")["documents"][0]
    assert {key for key in before if before[key] != after[key]} == {"text"}

    missing = cases["missing_endpoint"]
    texts = texts_by_id(missing["documents"])
    assert all(slice_of(texts, m) == m["text"] for m in missing["mentions"])
    endpoints = {end for s, _, o in missing["facts"] for end in (s, o)}
    assert endpoints - {m["key"] for m in missing["mentions"]} == {ACME}
    assert missing["missing_keys"] == [ACME]

    language = cases["unsupported_language"]
    assert [row["language"] for row in language["documents"]] == ["fr"]
    assert language["supported"] == ["en"]

    schema = cases["unknown_schema"]
    assert schema["known_version"] == 1
    assert schema["payload"]["schema_version"] == 999


@pytest.mark.parametrize("name", ["long_paragraph", "split_inside_entity"])
def test_chunk_spans_cover_everything_but_single_spaces(name):
    case = load(CASES / "chunking.json")[name]
    texts = texts_by_id(case["documents"])
    (text,) = texts.values()

    for spans in (case["expected_spans"], case.get("wrong_spans")):
        if spans is None:
            continue
        assert all(slice_of(texts, span) == span["text"] for span in spans)
        assert spans[0]["start"] == 0
        assert spans[-1]["end"] == len(text)
        for left, right in zip(spans, spans[1:], strict=False):
            assert text[left["end"] : right["start"]] == " "
    assert len(case["expected_spans"]) == case["expected"]["chunks"]


def test_long_paragraph_exceeds_the_limit_but_its_sentences_do_not():
    case = load(CASES / "chunking.json")["long_paragraph"]
    text = case["documents"][0]["text"]
    spans = case["expected_spans"]

    assert "\n" not in text
    assert case["max_words"] == 120
    assert len(text.split()) == case["expected"]["words"] == 147
    assert all(len(span["text"].split()) <= case["max_words"] for span in spans)
    assert all(span["text"].count(".") == 1 and span["text"].endswith(".") for span in spans)
    assert len(spans) - 1 == case["expected"]["boundaries"] == 11


def test_wrong_split_cuts_only_the_abbreviated_entity():
    case = load(CASES / "chunking.json")["split_inside_entity"]
    texts = texts_by_id(case["documents"])
    mentions = case["mentions"]
    assert all(slice_of(texts, m) == m["text"] for m in mentions)

    def preserved(spans):
        return [m["text"] for m in mentions if any(inside(m, span) for span in spans)]

    assert len(preserved(case["expected_spans"])) == case["expected"]["entities_preserved"] == 4
    assert preserved(case["wrong_spans"]) == ["Alice", "Bob", "Acme"]
    assert case["expected"]["wrong_entities_preserved"] == 3


@pytest.mark.parametrize(
    ("name", "tp", "fp", "fn", "f1"),
    [
        ("perfect", 2, 0, 0, 1.0),
        ("spurious_employment", 2, 1, 0, 0.8),
        ("reversed_direction", 1, 1, 1, 0.5),
        ("structural_only", 0, 0, 2, 0.0),
    ],
)
def test_known_scores(name, tp, fp, fn, f1):
    gold = as_facts(load(PACKAGED / "tiny_labels.json")["facts"])
    case = load(CASES / "scores.json")["predictions"][name]
    expected = case["expected"]

    assert (expected["tp"], expected["fp"], expected["fn"]) == (tp, fp, fn)
    assert expected["f1"] == f1
    assert score(as_facts(case["facts"]), gold) == pytest.approx(expected)


def test_kggen_example_is_synthetic_and_self_consistent():
    graph = load(CASES / "kggen_synthetic.json")

    assert graph["synthetic"] is True
    assert "Not KGGen output" in graph["notice"]
    assert graph["entities"] == ["Acme", "Alice", "Bob"]
    relations = as_facts(graph["relations"])
    assert relations == {("Alice", "is employed by", "Acme"), ("Bob", "works for", "Acme")}
    assert {end for s, _, o in relations for end in (s, o)} == set(graph["entities"])
    assert {predicate for _, predicate, _ in relations} == set(graph["edges"])


def test_wikipedia_urls_are_two_spellings_of_one_page():
    case = load(CASES / "wikipedia_urls.json")
    first, second = case["equivalent"]

    assert first != second
    for url in (first, second):
        parts = urlsplit(url)
        assert (parts.scheme, parts.netloc) == ("https", "en.wikipedia.org")
        title = unquote(parts.path.removeprefix("/wiki/")).replace("_", " ")
        assert title == case["title"] == "Nguyễn Trãi"
