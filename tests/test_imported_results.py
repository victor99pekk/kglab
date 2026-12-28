"""Tests for saved predictions of another system: review, verification and replay."""

import json
from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import pytest

from kglab import data as datasets
from kglab._shared.records import input_digest
from kglab.benchmark_pipeline import Benchmark
from kglab.benchmark_pipeline.imported import ImportedPipeline, load_predictions
from kglab.kg_eval import score

FIXTURE = Path(__file__).parent / "fixtures" / "kg" / "kggen_synthetic.json"
ALICE = ["Alice", "is employed by", "Acme"]
BOB = ["Bob", "works for", "Acme"]


def native():
    """A run with KGGen's own output only: names and directed tuples."""
    return {
        "schema_version": 1,
        "run": {"id": "run-1", "system": "kggen", "model": "fake"},
        "corpus_digest": input_digest(datasets.tiny().documents),
        "entities": ["Acme", "Alice", "Bob"],
        "edges": ["is employed by", "works for"],
        "relations": deepcopy([ALICE, BOB]),
    }


def complete():
    def mention(entity, doc_id, start, end, kind):
        return {"entity": entity, "doc_id": doc_id, "start": start, "end": end, "type": kind}

    return native() | {
        "mentions": [
            mention("Alice", "A", 0, 5, "PERSON"),
            mention("Acme", "A", 15, 19, "ORG"),
            mention("Bob", "B", 0, 3, "PERSON"),
            mention("Acme", "B", 13, 17, "ORG"),
        ],
        "evidence": [
            {"relation": list(ALICE), "doc_id": "A", "start": 0, "end": 20},
            {"relation": list(BOB), "doc_id": "B", "start": 0, "end": 18},
        ],
        "predicates": {"is employed by": "works_at", "works for": "works_at"},
    }


@pytest.fixture
def load(tmp_path):
    def write(data):
        path = tmp_path / "run.json"
        path.write_text(json.dumps(data), encoding="utf-8")
        return load_predictions(path)

    return write


def test_native_output_can_only_be_described(load):
    predictions = load(native())
    report = predictions.describe()

    assert predictions.relations == (tuple(ALICE), tuple(BOB))
    assert report["status"] == "descriptive_only"
    assert report["missing"] == {
        "entity_spans": ["Acme", "Alice", "Bob"],
        "entity_types": [],
        "relation_evidence": [ALICE, BOB],
        "predicate_mappings": ["is employed by", "works for"],
    }
    assert report["labels"] is None
    assert not {"score", "f1", "precision", "recall"} & report.keys()
    assert json.loads(json.dumps(report)) == report
    with pytest.raises(ValueError, match="can only be described.*missing relation evidence"):
        predictions.as_pipeline()


def test_complete_run_is_replayed_and_scored_against_the_dataset(load):
    sample = datasets.tiny()
    predictions = load(complete())
    pipeline = predictions.as_pipeline()
    graph = pipeline.build(iter(sample.documents))

    assert predictions.describe()["status"] == "complete"
    result = score(graph.snapshot, sample.labels)
    assert (result["facts"]["tp"], result["facts"]["fp"], result["facts"]["fn"]) == (2, 0, 0)
    assert result["resolution"]["f1"] == 1.0
    assert {e.name for e in graph.entities} == {"Acme", "Alice", "Bob"}
    cited = {(e.source, e.start, e.end) for fact in graph.facts for e in fact.evidence}
    assert cited == {("A", 0, 20), ("B", 0, 18)}
    # The native wording stays available after mapping.
    assert predictions.relations[0][1] == "is employed by"


def test_a_wrong_direction_is_kept_and_scored_as_wrong(load):
    data = complete()
    backwards = ["Acme", "is employed by", "Alice"]
    data["relations"][0] = data["evidence"][0]["relation"] = backwards
    sample = datasets.tiny()
    facts = score(load(data).as_pipeline().build(sample.documents).snapshot, sample.labels)["facts"]
    assert (facts["tp"], facts["fp"], facts["fn"]) == (1, 1, 1)


def test_other_documents_are_refused(load):
    pipeline = load(complete()).as_pipeline()
    first, second = datasets.tiny().documents
    for documents in (
        (first,),
        (second, first),
        (replace(first, content="Alice works at Beta."), second),
        (replace(first, source="elsewhere"), second),
        datasets.tiny().more_documents,
    ):
        with pytest.raises(ValueError, match="used other documents"):
            pipeline.build(documents)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda d: d["predicates"].pop("works for"), "missing predicate mappings for 'works for'"),
        (lambda d: d["evidence"].pop(), "missing relation evidence"),
        (lambda d: d["mentions"].pop(2), "missing entity spans for 'Bob'"),
        (lambda d: d["mentions"][0].pop("type"), "missing entity types for 'Alice'"),
        (lambda d: d.update(synthetic=True), "marked as synthetic"),
    ],
)
def test_incomplete_or_synthetic_runs_have_no_pipeline(load, change, message):
    data = complete()
    change(data)
    predictions = load(data)
    assert predictions.describe()["status"] == "descriptive_only"
    with pytest.raises(ValueError, match=message):
        predictions.as_pipeline()
    with pytest.raises(ValueError, match=message):
        ImportedPipeline(predictions)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda d: d["mentions"][0].update(end=4), "has 'Alic' at .* not 'Alice'"),
        (lambda d: d["mentions"][0].update(doc_id="Z"), "unknown document 'Z'"),
        (lambda d: d["mentions"][0].update(end=999), "Invalid span"),
        (lambda d: d["evidence"][0].update(end=10), "has no mention of 'Acme'"),
        (lambda d: d["evidence"][0].update(doc_id="B", end=18), "has no mention of 'Alice'"),
        (lambda d: d["predicates"].update({"works for": "part_of"}), "Structural predicate"),
    ],
)
def test_build_checks_every_location(load, change, message):
    data = complete()
    change(data)
    pipeline = load(data).as_pipeline()
    with pytest.raises(ValueError, match=message):
        pipeline.build(datasets.tiny().documents)


def test_an_alias_needs_its_exact_source_text(load):
    data = complete()
    data["entities"][1] = data["relations"][0][0] = data["evidence"][0]["relation"][0] = "Alice A."
    data["mentions"][0]["entity"] = "Alice A."
    with pytest.raises(ValueError, match="not 'Alice A.'"):
        load(data).as_pipeline().build(datasets.tiny().documents)
    data["mentions"][0]["text"] = "Alice"
    graph = load(data).as_pipeline().build(datasets.tiny().documents)
    assert {(e.name, e.aliases) for e in graph.entities} >= {("Alice A.", ("Alice",))}


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda d: d.pop("run"), "missing required fields: run"),
        (lambda d: d.pop("corpus_digest"), "missing required fields: corpus_digest"),
        (lambda d: d.pop("schema_version"), "missing required fields: schema_version"),
        (lambda d: d.update(schema_version=2), "unsupported schema version 2"),
        (lambda d: d.update(schema_version=True), "unsupported schema version True"),
        (lambda d: d["run"].update(id=" "), "run id must be"),
        (lambda d: d.update(corpus_digest="abc"), "corpus_digest must be"),
        (lambda d: d["relations"].append(["Alice", "knows"]), "expected .subject"),
        (lambda d: d["relations"].append(["Eve", "works for", "Acme"]), "uses 'Eve'"),
        (lambda d: d["relations"].append(ALICE), "Duplicate relation"),
        (lambda d: d["edges"].pop(), "edges must list"),
        (lambda d: d["mentions"][0].update(start=-1), "invalid span"),
        (lambda d: d["mentions"][0].update(entity="Eve"), "refer to 'Eve'"),
        (lambda d: d["evidence"][0].update(confidence=1), "unexpected keyword"),
    ],
)
def test_unidentified_or_contradictory_files_are_rejected(load, change, message):
    data = complete()
    change(data)
    with pytest.raises(ValueError, match=message) as error:
        load(data)
    assert "run.json" in str(error.value)


def test_the_synthetic_fixture_is_rejected():
    with pytest.raises(ValueError, match="schema_version, run, corpus_digest"):
        load_predictions(FIXTURE)


def test_scores_and_labels_in_the_file_are_reported_but_not_used(load):
    report = load(complete() | {"f1": 0.99, "labels": {"facts": []}}).describe()
    assert report["ignored_fields"] == ["f1", "labels"]
    assert "0.99" not in json.dumps(report)


def test_imported_runs_are_not_scored_by_stage(load):
    pipeline = load(complete()).as_pipeline()
    assert Benchmark.Quality().run({"kggen": pipeline})["kggen"]["status"] == "unsupported"
