"""Tests for the offline reference extractor and the composition adapter."""

import json
from pathlib import Path

import pytest

from kglab._shared.records import (
    Candidate,
    Extraction,
    make_chunk,
    make_mention,
    validate,
)
from kglab._shared.types import Document
from kglab.kg_build.extract.local import compose, rules

ROOT = Path(__file__).resolve().parents[1]
TINY = json.loads((ROOT / "kglab/data/fixtures/tiny.json").read_text(encoding="utf-8"))
LABELS = json.loads((ROOT / "kglab/data/fixtures/tiny_labels.json").read_text(encoding="utf-8"))
CASES = json.loads((ROOT / "tests/fixtures/kg/cases.json").read_text(encoding="utf-8"))
SPLIT = json.loads((ROOT / "tests/fixtures/kg/chunking.json").read_text(encoding="utf-8"))[
    "split_inside_entity"
]


def _document(row):
    return Document(row["text"], row["source"], row["id"], row["language"])


def _extract(document, *spans, extractor=rules):
    """Extract every span (default: the whole document) into one validated Extraction."""
    chunks = [make_chunk(document, *s) for s in spans or [(0, len(document.content))]]
    results = [extractor(document, chunk) for chunk in chunks]
    mentions = dict.fromkeys(m for found, _ in results for m in found)
    candidates = tuple(c for _, found in results for c in found)
    extraction = Extraction((document,), tuple(chunks), tuple(mentions), candidates, None)
    validate(extraction)
    return extraction


def _read(extraction):
    """Resolve candidates to (subject, predicate, object, evidence) source text."""
    (document,) = extraction.documents
    names = {m.id: (m.name, m.type) for m in extraction.mentions}
    rows = []
    for c in sorted(extraction.candidates, key=lambda c: (c.start, c.chunk_id)):
        (subject, person), (obj, org) = names[c.subject], names[c.object]
        assert (person, org) == ("PERSON", "ORG")
        rows.append((subject, c.predicate, obj, document.content[c.start : c.end]))
    return rows


def _read_text(text):
    return _read(_extract(Document(text, doc_id="d")))


# ── Supported statements ───────────────────────────────────────


@pytest.mark.parametrize("row", TINY["documents"], ids=lambda row: row["id"])
def test_tiny_documents_match_their_labels(row):
    extraction = _extract(_document(row))

    labels = [m for m in LABELS["mentions"] if m["doc_id"] == row["id"]]
    assert [(m.start, m.end, m.type) for m in extraction.mentions] == [
        (m["start"], m["end"], m["type"]) for m in labels
    ]
    (candidate,) = extraction.candidates
    keys = {m.id: label["key"] for m, label in zip(extraction.mentions, labels, strict=True)}
    assert [keys[candidate.subject], candidate.predicate, keys[candidate.object]] in LABELS["facts"]
    assert (candidate.start, candidate.end) == (0, len(row["text"]))
    assert candidate.chunk_id == extraction.chunks[0].id


@pytest.mark.parametrize("name", ["namesakes", "aliases", "two_predicates", "false_claim"])
def test_reference_cases_yield_exactly_the_gold_facts_and_evidence(name):
    case = CASES[name]
    for row in case["documents"]:
        extraction = _extract(_document(row))
        keys = {(m["start"], m["end"], m["type"]): m["key"] for m in case["mentions"]
                if m["doc_id"] == row["id"]}  # fmt: skip
        key_of = {m.id: keys[m.start, m.end, m.type] for m in extraction.mentions}

        assert sorted(
            ([key_of[c.subject], c.predicate, key_of[c.object]], c.start, c.end)
            for c in extraction.candidates
        ) == sorted(
            (e["fact"], e["start"], e["end"]) for e in case["evidence"] if e["doc_id"] == row["id"]
        )


def test_two_predicates_on_one_pair_and_repeated_names_keep_separate_occurrences():
    text = "Alice founded Acme. The weather was fine. Alice works at Acme. Alice works at Acme."
    extraction = _extract(Document(text, doc_id="d"))

    assert _read(extraction) == [
        ("Alice", "founded", "Acme", "Alice founded Acme."),
        ("Alice", "works_at", "Acme", "Alice works at Acme."),
        ("Alice", "works_at", "Acme", "Alice works at Acme."),
    ]
    assert len(extraction.mentions) == 6
    assert all(text[m.start : m.end] == m.name for m in extraction.mentions)
    assert [c.start for c in sorted(extraction.candidates, key=lambda c: c.start)] == [0, 42, 63]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Zoë O'Reilly founded AT&T!", ("Zoë O'Reilly", "founded", "AT&T")),
        ("Zoe\u0308 founded Acme.", ("Zoe\u0308", "founded", "Acme")),
        ("Nguyễn Thị Minh works at FPT Software.",
         ("Nguyễn Thị Minh", "works_at", "FPT Software")),
        ("\n  Alice works at Acme", ("Alice", "works_at", "Acme")),
        ("People\r\n\r\nAlice works at Acme\r\n\r\nPlaces", ("Alice", "works_at", "Acme")),
        ("Did it rain? Alice works at Acme.", ("Alice", "works_at", "Acme")),
        ("Alice works at St. Mary Institute.", ("Alice", "works_at", "St. Mary Institute")),
    ],
)  # fmt: skip
def test_names_and_sentence_boundaries(text, expected):
    ((*fact, evidence),) = _read_text(text)

    assert tuple(fact) == expected
    assert evidence.startswith(expected[0]) and evidence.rstrip(".!").endswith(expected[2])


# ── Abstention ─────────────────────────────────────────────────


@pytest.mark.parametrize(
    "text",
    [
        # Negation and co-occurrence
        "Alice never worked at Acme.",
        "Alice never founded Acme.",
        "Alice does not work at Acme.",
        "Nobody works at Acme.",
        "No Engineer works at Acme.",
        "Alice met Bob near Acme.",
        "Alice, Acme.",
        # The claim is only part of the sentence
        "It is false that Alice works at Acme.",
        "It is false that\nAlice works at Acme.",
        "It is false that Dr. Alice works at Acme.",
        "It is false that J. Smith founded Acme.",
        "Some clubs, e.g. Alice founded Acme.",
        "Rumor has it... Alice founded Acme.",
        "False: Alice works at Acme.",
        "If Alice works at Acme.",
        "Allegedly Alice founded Acme.",
        "Alice works at Acme only on paper.",
        "Alice works at Acme, according to nobody.",
        "Alice works at Acme... not.",
        "Alice works at Acme Inc. in name only.",
        "Alice works at Acme?",
        '"Alice works at Acme."',
        "❌ Alice works at Acme.",
        # Unsupported or incomplete endpoints
        "Alice and Bob founded Acme.",
        "She works at Acme.",
        "Alice's Brother founded Acme.",
        "Acme Corp founded Beta.",
        "The Acme Group founded Beta.",
        "Alice works at home.",
        "Alice works at St.",
        "Alice co-founded Acme.",
        "Acme was founded by Alice.",
        "Alice worked at Acme.",
        "alice works at acme.",
        "Alice works at",
        " ",
    ],
)
def test_unsupported_sentences_yield_nothing(text):
    document = Document(text, doc_id="d")

    assert rules(document, make_chunk(document, 0, len(text))) == ((), ())


# ── Chunks are excerpts of a document ──────────────────────────


def test_overlapping_chunks_share_occurrences_and_cite_their_own_chunk():
    case = CASES["overlapping_chunks"]
    document = _document(case["documents"][0])
    extraction = _extract(document, *((c["start"], c["end"]) for c in case["chunks"]))

    assert [(m.start, m.end, m.name) for m in extraction.mentions] == [
        (m["start"], m["end"], m["text"]) for m in case["mentions"]
    ]
    assert len(extraction.candidates) == case["expected"]["evidence_sightings"]
    bob = [c for c in extraction.candidates if c.start == 21]
    assert {c.chunk_id for c in bob} == {c.id for c in extraction.chunks}
    assert len({(c.subject, c.object) for c in bob}) == 1


@pytest.mark.parametrize(
    ("text", "excerpt"),
    [
        ("It is false that Alice works at Acme.", "Alice works at Acme."),
        ("Mary Alice works at Acme.", "Alice works at Acme."),
        ("Alice works at Acme Beta.", "Alice works at Acme"),
        ("Alice works at Acme only on paper.", "Alice works at Acme"),
        ("Alice works at Acme.", "Alice works at Acm"),
        ("Alice works at Acme.", "Alice works at Acme"),
        ("Alice works at Acme?", "Alice works at Acme"),
    ],
)
def test_an_excerpt_cannot_hide_the_rest_of_its_sentence(text, excerpt):
    document = Document(text, doc_id="d")
    start = text.index(excerpt)

    assert rules(document, make_chunk(document, start, start + len(excerpt))) == ((), ())


def test_a_split_inside_a_name_abstains_and_the_right_split_does_not():
    document = _document(SPLIT["documents"][0])

    def organizations(spans):
        found = _extract(document, *((s["start"], s["end"]) for s in spans))
        return [m.name for m in found.mentions if m.type == "ORG"]

    assert organizations(SPLIT["expected_spans"]) == ["St. Mary Institute", "Acme"]
    assert organizations(SPLIT["wrong_spans"]) == ["Acme"]


def test_rules_reject_other_languages_and_foreign_chunks():
    french = Document("Alice travaille chez Acme.", doc_id="fr", language="fr")
    with pytest.raises(ValueError, match="only English.*'fr'"):
        rules(french, make_chunk(french, 0, 5))

    first, second = (Document("Alice works at Acme.", doc_id=i) for i in "AB")
    with pytest.raises(ValueError, match="not a slice of document 'B'"):
        rules(second, make_chunk(first, 0, 20))


# ── Composition ────────────────────────────────────────────────


def _known_names(document, chunk):
    """A tiny injected entity method: look names up in a gazetteer."""
    for name, kind in (("Alice", "PERSON"), ("Acme", "ORG")):
        start = chunk.text.find(name)
        while start >= 0:
            begin = chunk.start + start
            yield make_mention(document, begin, begin + len(name), kind)
            start = chunk.text.find(name, start + 1)


def _founders(document, chunk, mentions):
    """A tiny injected relation method over the mentions it is given."""
    people = [m for m in mentions if m.type == "PERSON"]
    organizations = [m for m in mentions if m.type == "ORG"]
    return [
        Candidate(p.id, "founded", o.id, chunk.id, p.start, o.end + 1)
        for p in people
        for o in organizations
        if document.content[p.end : o.start] == " founded "
    ]


def test_composed_joint_and_reference_methods_agree():
    document = Document("🎻 played. Alice founded Acme.", doc_id="d")

    def joint(document, chunk):
        mentions = tuple(_known_names(document, chunk))
        return mentions, tuple(_founders(document, chunk, mentions))

    reference = _extract(document)
    assert _read(reference) == [("Alice", "founded", "Acme", "Alice founded Acme.")]
    assert _extract(document, extractor=compose(_known_names, _founders)) == reference
    assert _extract(document, extractor=joint) == reference


def test_compose_passes_each_stage_its_inputs_and_normalizes_the_output():
    document = Document("Alice founded Acme.", doc_id="d")
    chunk = make_chunk(document, 0, 19)
    calls = []

    def entities(*args):
        calls.append(args)
        return [*_known_names(*args), *_known_names(*args)]

    def relations(*args):
        calls.append(args)
        return iter(_founders(*args))

    mentions, candidates = compose(entities, relations)(document, chunk)

    assert [m.name for m in mentions] == ["Alice", "Acme"]
    assert calls == [(document, chunk), (document, chunk, mentions)]
    assert isinstance(candidates, tuple) and len(candidates) == 1


def test_compose_rejects_ungrounded_or_untyped_results():
    document = Document("Alice founded Acme.", doc_id="d")
    chunk = make_chunk(document, 0, 19)
    alice, acme = _known_names(document, chunk)

    def run(entities, relations=()):
        return compose(lambda *_: entities, lambda *_: relations)(document, chunk)

    assert run([alice, acme]) == ((alice, acme), ())
    with pytest.raises(ValueError, match="Unknown candidate endpoint"):
        run([alice], [Candidate(alice.id, "founded", acme.id, chunk.id, 0, 19)])
    with pytest.raises(ValueError, match="Invalid span"):
        run([alice, acme], [Candidate(alice.id, "founded", acme.id, chunk.id, 0, 99)])
    with pytest.raises(ValueError, match="Invalid mention"):
        run([make_mention(Document("Alice", doc_id="d"), 0, 5, "PERSON")])
    with pytest.raises(TypeError, match="entities must return Mention records"):
        run([{"name": "Alice"}])
    with pytest.raises(TypeError, match="relations must return an iterable of Candidate"):
        run([alice, acme], None)
    with pytest.raises(TypeError, match="two callables"):
        compose(None, _founders)


def test_compose_does_not_hide_a_missing_model():
    def needs_model(document, chunk):
        raise RuntimeError("Model 'names-v1' is not installed")

    document = Document("Alice founded Acme.", doc_id="d")
    with pytest.raises(RuntimeError, match="names-v1"):
        compose(needs_model, _founders)(document, make_chunk(document, 0, 19))


def test_custom_extractor_rejects_mentions_from_a_different_chunk():
    doc = Document("Alice founded Acme. Bob works at Beta.", doc_id="d")
    chunk = make_chunk(doc, 0, 19)
    outside = make_mention(doc, 20, 23, "PERSON")
    extractor = compose(lambda *_: [outside], lambda *_: pytest.fail("unexpected relation call"))
    with pytest.raises(ValueError, match="outside chunk"):
        extractor(doc, chunk)


def test_rules_reject_a_stale_chunk_even_if_its_slice_is_unchanged():
    doc = Document("Alice founded Acme. Bob works at Beta.", doc_id="d")
    chunk = make_chunk(doc, 0, 19)
    doc.content = "Alice founded Acme. New context."
    with pytest.raises(ValueError, match="not a slice"):
        rules(doc, chunk)
