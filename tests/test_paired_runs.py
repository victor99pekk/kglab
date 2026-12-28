"""Tests for paired comparison and for faithful execution by the legacy runner.

``Recipe`` stands in for the local pipeline. It follows the same contract, and its stages are
the real chunker, extractor, resolver, checkpoint and assembler.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import networkx as nx
import pytest
import yaml

import kglab.benchmark_pipeline.compare as compare_module
from kglab import benchmark_pipeline as benchmark
from kglab import data as datasets
from kglab._shared.records import (
    Dataset,
    Evidence,
    Fact,
    input_digest,
)
from kglab._shared.stage_config import BuildConfig, ExtractionConfig, ResolutionConfig
from kglab._shared.types import Document
from kglab.benchmark_pipeline import BenchmarkRunner, ExperimentConfig
from kglab.benchmark_pipeline.paired import compare
from kglab.data import Data
from kglab.graph import Graph
from kglab.kg_build.build.assemble import assemble
from kglab.kg_build.extract.local import rules
from kglab.kg_build.resolve.local import exact
from kglab.kg_eval import score
from kglab.kg_export.sqlite_store import SQLiteStore
from kglab.pipelines import PIPELINE_REGISTRY, LocalPipeline, Pipeline, Semantic, checkpoint
from kglab.preprocess.local import sentences, whole


def separate_mentions(mentions):
    return {m.id: f"entity:{m.id}" for m in mentions}


def renamed(mentions):
    return {key: f"renamed:{target}" for key, target in exact(mentions).items()}


@dataclass(frozen=True)
class Recipe:
    """The local pipeline contract over the real components."""

    transforms: tuple = ()
    chunker: Callable = sentences
    extractor: Callable = rules
    resolver: Callable = exact

    def replace(self, **changes):
        return replace(self, **changes)

    def _stages(self):
        return {
            "transforms": self.transforms,
            "chunker": self.chunker,
            "extractor": self.extractor,
        }

    def preparation_key(self):
        return checkpoint.preparation_key(**self._stages())

    def extract(self, documents):
        return checkpoint.extract(documents, **self._stages())

    def from_extraction(self, extraction):
        return Graph(assemble(extraction, self.resolver(extraction.mentions)))

    def build(self, documents):
        return self.from_extraction(self.extract(documents))

    def describe(self):
        return {**self._stages(), "resolver": self.resolver}


class CountingRules:
    """The real rules, counting calls. The key makes instances interchangeable."""

    def __init__(self, cache_key=None):
        self.cache_key = cache_key
        self.calls = 0

    def __call__(self, document, chunk):
        self.calls += 1
        return rules(document, chunk)


class BuildOnly:
    """A whole pipeline without any of the optional methods."""

    def __init__(self, build):
        self._build = build

    def build(self, documents):
        return self._build(documents)


def without_seconds(report):
    data = json.loads(json.dumps(report.to_dict()))
    for result in data["results"].values():
        assert result.pop("seconds") is not None
    return data


# ── Shared and independent execution ───────────────────────────


def test_one_extraction_serves_every_resolver_and_scores_match_direct_builds():
    sample = datasets.tiny()
    counter = CountingRules({"version": 1})
    base = Recipe(extractor=counter)
    trial = base.replace(resolver=separate_mentions)

    report = compare({"base": base, "trial": trial}, dataset=sample)

    assert counter.calls == 2  # one chunk in each of the two documents
    first, second = report.results["base"], report.results["trial"]
    assert (first["replayed"], first["shared_with"], first["skipped"]) == (False, None, [])
    assert (second["replayed"], second["shared_with"]) == (True, "base")
    assert second["skipped"] == ["transforms", "chunker", "extractor"]
    assert list(first["seconds"]) == ["extract", "from_extraction"]
    assert list(second["seconds"]) == ["from_extraction"]
    assert first["preparation_key"] == second["preparation_key"] == base.preparation_key()

    for name, recipe in {"base": base, "trial": trial}.items():
        alone = recipe.build(sample.documents)
        assert report.graphs[name].snapshot == alone.snapshot
        assert report.results[name]["metrics"] == score(alone.snapshot, sample.labels)

    assert first["metrics"]["counts"]["documents"] == 2
    assert first["metrics"]["facts"]["f1"] == 1.0
    # Acme became two entities. Only one of them can be the labeled one.
    assert second["metrics"]["counts"]["entities"] == 4
    facts = second["metrics"]["facts"]
    assert (facts["tp"], facts["fp"], facts["fn"]) == (1, 1, 1)
    assert second["metrics"]["resolution"]["f1"] == 0.0


def test_differences_name_the_method_settings_and_sources():
    base = Recipe()
    pipelines = {
        "base": base,
        "trial": base.replace(resolver=separate_mentions),
        "again": base.replace(resolver=separate_mentions),
    }
    report = compare(pipelines, dataset=datasets.tiny())

    split = report.differences()[0]
    assert (split["pipeline"], split["control"], split["kind"]) == ("trial", "base", "split")
    assert split["method"].endswith("Recipe")
    assert split["changed_settings"] == ["resolver"]
    sources = {o["source"] for part in split["after"] for o in part["occurrences"]}
    assert sources == set(report.dataset["document_ids"])

    changes = report.results["trial"]["differences"]
    everything = report.differences(limit=None)
    assert changes["total"] == sum(changes["kinds"].values()) == len(everything) / 2 > 1
    # The limit applies to each pipeline, so the last one is not hidden.
    assert [r["pipeline"] for r in report.differences(limit=1)] == ["trial", "again"]
    assert report.differences(limit=0) == []
    assert report.results["base"]["differences"]["status"] == "control"
    with pytest.raises(ValueError, match="limit"):
        report.differences(limit=-1)


def test_renamed_entity_ids_are_not_a_difference():
    report = compare(
        {"base": Recipe(), "renamed": Recipe(resolver=renamed)}, dataset=datasets.tiny()
    )
    assert report.results["renamed"]["differences"]["total"] == 0
    assert report.results["renamed"]["metrics"]["facts"]["f1"] == 1.0


def test_distinct_configurations_extract_separately():
    one, two = CountingRules({"seed": 1}), CountingRules({"seed": 2})
    report = compare(
        {"one": Recipe(extractor=one), "two": Recipe(extractor=two)}, dataset=datasets.tiny()
    )
    assert (one.calls, two.calls) == (2, 2)
    assert [r["replayed"] for r in report.results.values()] == [False, False]
    assert [list(r["seconds"]) for r in report.results.values()] == [["build"], ["build"]]


def test_unidentified_methods_never_share_even_with_themselves():
    counter = CountingRules()
    recipe = Recipe(extractor=counter)
    assert recipe.preparation_key() is None
    report = compare({"a": recipe, "b": recipe}, dataset=datasets.tiny())
    assert counter.calls == 4
    assert all(not r["replayed"] and r["preparation_key"] is None for r in report.results.values())


def test_only_groups_with_equal_keys_share():
    first, second = CountingRules("x"), CountingRules("y")
    pipelines = {
        "a": Recipe(extractor=first),
        "b": Recipe(extractor=second),
        "c": Recipe(extractor=second, resolver=separate_mentions),
        "d": Recipe(extractor=first, chunker=whole),
        "e": Recipe(extractor=first, resolver=separate_mentions),
    }
    report = compare(pipelines, dataset=datasets.tiny())
    assert {n: r["shared_with"] for n, r in report.results.items()} == {
        "a": None,
        "b": None,
        "c": "b",
        "d": None,
        "e": "a",
    }
    assert (first.calls, second.calls) == (4, 2)
    assert list(report.results["d"]["seconds"]) == ["build"]


def test_a_key_without_replay_methods_still_builds():
    class Keyed(BuildOnly):
        def preparation_key(self):
            return Recipe().preparation_key()

    report = compare({"base": Recipe(), "keyed": Keyed(Recipe().build)}, dataset=datasets.tiny())
    assert [r["status"] for r in report.results.values()] == ["ok", "ok"]
    assert [list(r["seconds"]) for r in report.results.values()] == [["build"], ["build"]]


# ── Faithful inputs ────────────────────────────────────────────


def test_every_pipeline_gets_only_the_same_documents_in_order():
    sample = datasets.tiny()
    sample = replace(sample, documents=sample.documents[::-1])
    received = []

    def build(*args, **kwargs):
        received.append((args, kwargs, input_digest(args[0])))
        graph = Recipe().build(args[0])
        for document in args[0]:
            document.metadata["edited"] = True
            document.content = "edited"
        return graph

    build_only = type("Spy", (), {"build": staticmethod(build)})()
    report = compare({"a": build_only, "b": build_only, "c": Recipe()}, dataset=sample)

    digest = input_digest(sample.documents)
    for args, kwargs, seen in received:
        assert len(args) == 1 and not kwargs
        assert type(args[0]) is tuple and all(type(d) is Document for d in args[0])
        assert seen == digest
    assert len(received) == 2
    assert report.dataset["input_digest"] == digest
    assert report.dataset["document_ids"] == [d.doc_id for d in sample.documents]
    assert all(r["metrics"]["facts"]["f1"] == 1.0 for r in report.results.values())


def test_a_replay_cannot_edit_the_shared_extraction():
    class Editing(Recipe):
        def from_extraction(self, extraction):
            for document in extraction.documents:
                document.metadata["edited"] = True
            return super().from_extraction(extraction)

    report = compare({"a": Editing(), "b": Recipe()}, dataset=datasets.tiny())
    assert report.results["b"]["replayed"]
    documents = report.graphs["b"].snapshot.extraction.documents
    assert not any("edited" in d.metadata for d in documents)


@pytest.mark.parametrize("wrap", [lambda docs: docs, Dataset], ids=["iterable", "dataset"])
def test_a_one_shot_source_is_read_once(wrap):
    fetched = []

    def source():
        for document in datasets.tiny().documents:
            fetched.append(document.doc_id)
            yield document

    pipelines = {"a": Recipe(extractor=CountingRules()), "b": BuildOnly(Recipe().build)}
    report = compare(pipelines, dataset=wrap(source()))
    assert len(fetched) == 2
    assert [r["metrics"]["counts"]["facts"] for r in report.results.values()] == [2, 2]


@pytest.mark.parametrize("labeled", [True, False])
def test_repeated_documents_match_the_graph_and_report(labeled):
    sample = datasets.tiny()
    a, b = sample.documents
    rows = (b, b, a)
    source = replace(sample, documents=rows) if labeled else iter(rows)
    observed = []

    def external(documents):
        observed.append(documents)
        return LocalPipeline.local().build(documents)

    methods = {"local": LocalPipeline.local(), "external": BuildOnly(external)}
    report = compare(methods, dataset=source)
    assert observed == [(b, a)]
    assert report.dataset["documents"] == 2
    assert report.dataset["document_ids"] == ["B", "A"]
    assert report.dataset["input_digest"] == input_digest((b, a))
    assert report.graphs["local"].snapshot == report.graphs["external"].snapshot
    for result in report.results.values():
        facts = result["metrics"]["facts"]
        if labeled:
            assert facts["f1"] == 1
        else:
            assert facts["status"] == "no_labels"

    with pytest.raises(ValueError, match="different text"):
        compare(methods, dataset=[a, replace(a, content="Alice founded Beta.")])
    assert len(observed) == 1


def test_unlabeled_input_is_described_but_not_scored():
    report = compare(
        {"base": Recipe(), "trial": Recipe(resolver=separate_mentions)},
        dataset=Dataset(datasets.tiny().documents),
    )
    assert report.dataset["labels"] is None
    for result in report.results.values():
        assert result["status"] == "ok"
        assert result["metrics"]["counts"]["facts"] == 2
        assert result["metrics"]["facts"]["status"] == "no_labels"
        assert result["metrics"]["facts"]["f1"] is None
    assert report.results["trial"]["differences"]["total"] > 0
    assert "No labels" in report.summary()


def test_a_spurious_fact_lowers_precision():
    def build(documents):
        graph = Recipe().build(documents)
        fact = graph.facts[0]
        extra = Fact(fact.object, fact.predicate, fact.subject, (Evidence("guess"),))
        return graph.add_facts([extra])

    report = compare({"base": Recipe(), "guess": BuildOnly(build)}, dataset=datasets.tiny())
    facts = report.results["guess"]["metrics"]["facts"]
    assert (facts["tp"], facts["fp"], facts["fn"], facts["f1"]) == (2, 1, 0, 0.8)
    assert [r["kind"] for r in report.differences()] == ["fact_gained"]


# ── Failures ───────────────────────────────────────────────────


def fail(_):
    raise RuntimeError("model unavailable")


def test_a_failed_pipeline_is_explicit_and_the_others_continue():
    pipelines = {"base": Recipe(), "broken": BuildOnly(fail), "last": Recipe(chunker=whole)}
    report = compare(pipelines, dataset=datasets.tiny())
    broken = report.results["broken"]
    assert broken["status"] == "failed"
    assert broken["error"] == {
        "stage": "build",
        "type": "RuntimeError",
        "message": "model unavailable",
    }
    assert broken["metrics"] is None and "broken" not in report.graphs
    assert broken["seconds"]["build"] >= 0
    assert broken["differences"]["status"] == "unavailable"
    assert report.results["last"]["differences"] == {
        "status": "compared",
        "reason": None,
        "total": 0,
        "kinds": {},
        "changed_settings": ["chunker"],
    }
    assert "broken: failed in build: RuntimeError: model unavailable" in report.summary()


def test_a_failed_control_is_not_replaced_by_another_pipeline():
    report = compare({"base": BuildOnly(fail), "trial": Recipe()}, dataset=datasets.tiny())
    assert report.control == "base"
    assert report.results["trial"]["metrics"]["facts"]["f1"] == 1.0
    assert report.results["trial"]["differences"]["reason"] == "base failed"
    assert report.differences() == []
    assert "trial: not compared, base failed" in report.summary()


def test_a_failed_shared_extraction_is_not_repeated():
    class Broken(CountingRules):
        def __call__(self, document, chunk):
            self.calls += 1
            raise RuntimeError("quota exceeded")

    broken = Broken("v1")
    pipelines = {
        "a": Recipe(extractor=broken),
        "b": Recipe(extractor=broken, resolver=separate_mentions),
        "c": Recipe(),
    }
    report = compare(pipelines, dataset=datasets.tiny())
    assert broken.calls == 1
    assert [r["status"] for r in report.results.values()] == ["failed", "failed", "ok"]
    error = report.results["b"]["error"]
    assert error["stage"] == "extract"
    assert "shared with 'a'" in error["message"] and "quota exceeded" in error["message"]
    assert not report.results["b"]["replayed"]
    assert report.results["b"]["seconds"] == {}


def test_one_failed_replay_leaves_the_extraction_usable():
    counter = CountingRules("v1")
    base = Recipe(extractor=counter)
    report = compare(
        {"a": base.replace(resolver=lambda mentions: {}), "b": base}, dataset=datasets.tiny()
    )
    assert report.results["a"]["error"]["stage"] == "from_extraction"
    assert report.results["b"]["replayed"] and report.results["b"]["status"] == "ok"
    assert counter.calls == 2


def test_an_extraction_that_contradicts_its_key_is_not_shared():
    class Mislabeled(Recipe):
        def extract(self, documents):
            return replace(super().extract(documents), fingerprint="other")

    class Empty(Recipe):
        def extract(self, documents):
            return None

    for kind, message in ((Mislabeled, "fingerprint"), (Empty, "Expected an Extraction")):
        report = compare({"a": kind(), "b": kind()}, dataset=datasets.tiny())
        assert [r["status"] for r in report.results.values()] == ["failed", "failed"]
        assert message in report.results["b"]["error"]["message"]


def _edited(**changes):
    return lambda docs: Recipe().build([replace(docs[0], **changes), *docs[1:]])


@pytest.mark.parametrize(
    ("build", "problem"),
    [
        (lambda docs: Recipe().build(docs[:1]), "1 missing"),
        (
            lambda docs: Recipe().build([*docs, Document("Eve works at Acme.", "s", "x")]),
            "1 unexpected, such as 'x'",
        ),
        (_edited(content="Alice works at Beta."), "another text, source or URL"),
        (_edited(source="elsewhere"), "another text, source or URL"),
        (_edited(metadata={"url": "https://other.example"}), "another text, source or URL"),
        (lambda docs: {"graph": nx.DiGraph()}, "Expected a Graph, got builtins.dict"),
    ],
    ids=["missing", "unexpected", "text", "source", "url", "not a graph"],
)
def test_a_graph_of_another_corpus_is_rejected(build, problem):
    sample = datasets.tiny()
    first = replace(sample.documents[0], metadata={"url": "https://a.example"})
    sample = replace(sample, documents=(first, *sample.documents[1:]))
    report = compare({"base": Recipe(), "other": BuildOnly(build)}, dataset=sample)
    error = report.results["other"]["error"]
    assert error["stage"] == "corpus" and problem in error["message"]
    assert report.results["other"]["metrics"] is None
    assert report.results["base"]["status"] == "ok"


def test_documents_without_mentions_and_added_metadata_are_accepted():
    def tag(document):
        return replace(document, metadata={**document.metadata, "url": "https://found.example"})

    documents = [*datasets.tiny().documents, Document("Nothing here.", "s", "empty")]
    report = compare({"a": Recipe(), "b": Recipe(transforms=(tag,))}, dataset=documents)
    assert [r["status"] for r in report.results.values()] == ["ok", "ok"]


def test_errors_while_identifying_a_pipeline_belong_to_that_pipeline():
    class NoKey(Recipe):
        def preparation_key(self):
            return 7

    pipelines = {
        "base": Recipe(),
        "bad key": Recipe(extractor=CountingRules({"bad": object()})),
        "wrong type": NoKey(),
    }
    report = compare(pipelines, dataset=datasets.tiny())
    assert report.results["base"]["status"] == "ok"
    for name in ("bad key", "wrong type"):
        assert report.results[name]["error"]["stage"] == "preparation_key"
        assert report.results[name]["seconds"] == {}


def test_invalid_requests_fail_before_any_pipeline_runs():
    calls = []
    ok = BuildOnly(calls.append)
    sample = datasets.tiny()
    a = sample.documents[0]
    cases = [
        ({}, sample, ValueError, "empty"),
        ([ok], sample, TypeError, "map names"),
        ({" ": ok}, sample, ValueError, "nonempty"),
        ({"a": ok, "b": object()}, sample, TypeError, "build"),
        ({"a": ok, "b": Recipe}, sample, TypeError, "Pass an instance"),
        ({"a": ok, "b": PIPELINE_REGISTRY["baseline"]()}, sample, TypeError, "compare_variants"),
        ({"a": ok}, [], ValueError, "no documents"),
        ({"a": ok}, ["text"], TypeError, "Document"),
        ({"a": ok}, 3, TypeError, "Dataset"),
        ({"a": ok}, [a, replace(a, content="Changed.")], ValueError, "different text"),
        ({"a": ok}, Dataset([a], labels={"facts": []}), TypeError, "Labels"),
    ]
    for pipelines, dataset, error, message in cases:
        with pytest.raises(error, match=message):
            compare(pipelines, dataset=dataset)
    assert calls == []


# ── Report ─────────────────────────────────────────────────────


def test_results_are_stable_except_for_timing_and_nothing_else_is_written(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    def run():
        base = Recipe()
        trial = base.replace(resolver=separate_mentions)
        return compare(
            {"base": base, "trial": trial, "broken": BuildOnly(fail)}, dataset=datasets.tiny()
        )

    first, second = run(), run()
    assert without_seconds(first) == without_seconds(second)
    assert list(tmp_path.iterdir()) == []

    path = first.save("comparison.json")
    assert [p.name for p in tmp_path.iterdir()] == ["comparison.json"]
    saved = json.loads(path.read_text(encoding="utf-8"))
    assert saved == json.loads(json.dumps(first.to_dict()))
    assert list(saved["results"]) == ["base", "trial", "broken"]
    assert len(saved["differences"]["trial"]) == first.results["trial"]["differences"]["total"]
    assert saved["versions"]["record_schema"] == saved["schema_version"] == 1
    with pytest.raises(FileExistsError):
        second.save("comparison.json")
    second.save("comparison.json", overwrite=True)


def test_the_summary_shows_scores_replays_and_changes():
    base = Recipe()
    report = compare(
        {"base": base, "trial": base.replace(resolver=separate_mentions)}, dataset=datasets.tiny()
    )
    text = report.summary()
    assert str(report) == text
    rows = {line.split()[0]: line.split() for line in text.splitlines() if line}
    assert rows["base"][1:7] == ["3", "2", "1.000", "1.000", "1.000", "1.000"]
    assert "trial: used the extraction of base" in text
    assert "difference(s) from base (1 split" in text


def test_no_credential_reaches_the_report(tmp_path):
    secret = "hunter2-value"

    @dataclass
    class Options:
        model: str = "m-1"
        client_secret: str = secret

    class Remote(BuildOnly):
        def describe(self):
            return {
                "extractor": {"model": "m-1", "seed": 7, "api_key": secret, "max_tokens": 5},
                "headers": [{"X-Api-Key": secret}],
                "options": Options(),
                "endpoint": f"https://user:{secret}@example.org/v1",
                "client": self,
                "ratio": float("nan"),
                "tags": {"b", "a"},
            }

    def leak(_):
        raise RuntimeError(f"401 for Authorization: Bearer {secret}, api_key={secret}")

    sample = replace(
        datasets.tiny(), metadata={"name": "tiny", "request": {"seed": 7, "token": secret}}
    )
    report = compare({"ok": Remote(Recipe().build), "bad": Remote(leak)}, dataset=sample)
    text = report.save(tmp_path / "r.json").read_text(encoding="utf-8") + report.summary()
    assert secret not in text

    settings = report.results["ok"]["settings"]
    assert settings["extractor"] == {
        "model": "m-1",
        "seed": 7,
        "api_key": "<redacted>",
        "max_tokens": 5,
    }
    assert settings["options"]["model"] == "m-1"
    assert settings["tags"] == ["a", "b"]
    assert settings["client"].endswith("Remote")
    assert report.dataset["metadata"]["request"]["seed"] == 7
    assert report.results["bad"]["error"]["message"].startswith("401 for ")


def test_compare_is_a_function_and_a_module_in_any_import_order():
    assert benchmark.compare is compare_module
    report = benchmark.compare({"only": Recipe()}, dataset=datasets.tiny())
    assert report.results["only"]["metrics"]["facts"]["f1"] == 1.0
    with pytest.raises(TypeError):
        benchmark.compare({"only": Recipe()}, datasets.tiny())
    code = (
        "import kglab.benchmark_pipeline.compare as module\n"
        "from kglab.benchmark_pipeline import compare, compare_matrix\n"
        "assert callable(compare) and module.compare_matrix is compare_matrix\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True, cwd=Path(__file__).parents[1])


def test_actual_local_pipeline():
    counter = CountingRules({"version": 1})
    base = LocalPipeline.local().replace(extractor=counter)
    trial = base.replace(resolver=separate_mentions)
    sample = datasets.tiny()
    report = compare({"base": base, "trial": trial}, dataset=sample)

    assert [r["error"] for r in report.results.values()] == [None, None]
    assert counter.calls == 2
    assert report.results["trial"]["shared_with"] == "base"
    assert report.results["base"]["metrics"]["facts"]["f1"] == 1.0
    assert report.results["trial"]["metrics"]["facts"]["f1"] == 0.5
    assert "split" in report.results["trial"]["differences"]["kinds"]
    # The settings must tell the two recipes apart.
    assert report.results["trial"]["differences"]["changed_settings"]
    for name, recipe in {"base": base, "trial": trial}.items():
        assert report.graphs[name].snapshot == recipe.build(sample.documents).snapshot

    default = compare({"local": LocalPipeline.local(), "double": Recipe()}, dataset=sample)
    assert default.results["double"]["differences"]["total"] == 0
    assert default.results["double"]["replayed"], "Both recipes must use the same preparation key"


# ── Legacy runner ──────────────────────────────────────────────


def test_snapshot_experiment_counts_facts_once_and_excludes_structure(tmp_path):
    sample = datasets.tiny()
    path = tmp_path / "input.jsonl"
    path.write_text(
        "".join(
            json.dumps({"id": doc.doc_id, "text": doc.content}) + "\n"
            for doc in (*sample.documents, *sample.more_documents)
        ),
        encoding="utf-8",
    )
    out = tmp_path / "results"
    config = ExperimentConfig(name="local", input_paths=[path], output_dir=out)
    result = BenchmarkRunner.from_config(config).run()
    saved = json.loads((out / "metrics.json").read_text(encoding="utf-8"))
    manifest = yaml.safe_load((out / "run_manifest.yaml").read_text(encoding="utf-8"))

    assert result.num_entities == manifest["results"]["entities"] == 3
    assert result.num_triples == manifest["results"]["triples"] == 2
    assert saved["counts"]["evidence"] == 3
    assert saved["num_nodes"] == manifest["results"]["nodes"] == 11
    assert saved["facts"]["status"] == "no_labels"
    assert "overall_score" not in saved
    artifact = Path(result.artifacts["json"])
    expected = LocalPipeline.local().build(datasets.from_paths(path).documents)
    assert Graph.load(artifact).snapshot == expected.snapshot

    stale = json.loads(artifact.read_text(encoding="utf-8"))
    stale["triples"].pop()
    artifact.write_text(json.dumps(stale), encoding="utf-8")
    with pytest.raises(ValueError, match="migration"):
        Graph.load(artifact)


def test_legacy_filters_cannot_turn_a_short_experiment_into_an_empty_success(tmp_path):
    source = tmp_path / "short.jsonl"
    source.write_text('{"id": "A", "text": "Alice works at Acme."}\n', encoding="utf-8")
    out = tmp_path / "results"
    config = ExperimentConfig(
        name="short", pipeline_variant="semantic", input_paths=[source], output_dir=out
    )
    with pytest.raises(ValueError, match="quality filter"):
        BenchmarkRunner.from_config(config).run()
    assert not (out / "run_manifest.yaml").exists()
    assert not (out / "results_summary.json").exists()


def test_local_sqlite_experiment_produces_the_same_reusable_snapshot_as_json(tmp_path):
    source = tmp_path / "source.jsonl"
    source.write_text(
        '{"id": "A", "text": "Alice works at Acme."}\n'
        '{"id": "D", "text": "Alice works at Acme."}\n',
        encoding="utf-8",
    )
    out = tmp_path / "saved graph"
    config = ExperimentConfig(
        name="sqlite", input_paths=[source], output_dir=out, build=BuildConfig(method="sqlite")
    )
    runner = BenchmarkRunner.from_config(config)
    result = runner.run()
    db = out / "knowledge_graph.db"
    restored = Graph.load(SQLiteStore(db))
    assert result.artifacts["sqlite"] == str(db)
    assert restored.snapshot == Graph.load(result.artifacts["json"]).snapshot
    assert len(restored.facts) == 1
    assert {e.source for e in restored.facts[0].evidence} == {"A", "D"}
    assert runner.pipeline.graph_store.number_of_nodes() == len(restored.to_networkx())


class FilePipeline(Pipeline):
    """A small file pipeline that builds a real graph and records how it was created."""

    created: list[dict[str, Any]] = []

    def __init__(self, **kwargs: Any) -> None:
        self.created.append(kwargs)
        super().__init__(**kwargs)

    def preprocess(self):
        return [Document(p.read_text(encoding="utf-8"), str(p), p.name) for p in self.input_paths]

    def build_kg(self, chunks):
        graph = nx.DiGraph()
        for chunk in chunks:
            graph.add_node(chunk.doc_id, name=chunk.doc_id, type="Thing")
        entities = [{"id": n, "name": n, "type": "Thing"} for n in graph]
        return {"graph": graph, "entities": entities, "triples": []}


class NoMetrics(FilePipeline):
    """A pipeline that stores its graph elsewhere and returns nothing to measure."""

    def execute(self, input_paths=None, output_dir=None):
        return {}


@pytest.fixture
def source(tmp_path):
    FilePipeline.created = []
    path = tmp_path / "in" / "a.txt"
    path.parent.mkdir()
    path.write_text("Alice works at Acme.", encoding="utf-8")
    return path


@pytest.fixture
def no_execution(monkeypatch):
    """Construct real presets without loading models."""
    monkeypatch.setattr(Pipeline, "execute", lambda self, **kwargs: {})
    monkeypatch.setattr(Semantic, "execute", lambda self, **kwargs: {})


def assert_semantic(pipeline):
    assert pipeline.extraction.entity_options == {"model_name": "en_core_web_lg"}
    assert pipeline.extraction.document_relation.methods == ["hyperlink", "shared_references"]
    assert (pipeline.resolution.method, pipeline.resolution.threshold) == ("embedding", 0.80)


def test_semantic_keeps_its_defaults_in_every_setup(source, tmp_path, no_execution):
    direct = BenchmarkRunner(Semantic, [source], tmp_path / "direct")
    result = direct.run()
    assert_semantic(direct.pipeline)
    assert result.config_snapshot["resolution"]["method"] == "embedding"

    path = tmp_path / "experiment.yaml"
    path.write_text(
        f"name: s\npipeline: {{variant: semantic}}\ninput: {{paths: ['{source}']}}\n"
        f"output: {{dir: '{tmp_path / 'yaml'}'}}\n",
        encoding="utf-8",
    )
    configured = BenchmarkRunner.from_config(ExperimentConfig.from_yaml(path))
    result = configured.run()
    assert_semantic(configured.pipeline)
    assert result.input_paths == [str(source)]

    results = benchmark.compare_variants(["semantic"], [source], tmp_path / "variants")
    assert results["semantic"].config_snapshot["resolution"]["threshold"] == 0.80


def test_explicit_stage_settings_still_win(source, tmp_path, no_execution):
    resolution = ResolutionConfig(method="string", threshold=0.9)
    config = ExperimentConfig(
        name="s",
        pipeline_variant="semantic",
        input_paths=[source],
        output_dir=tmp_path / "out",
        resolution=resolution,
        extraction=None,
    )
    for runner in (
        BenchmarkRunner.from_config(config),
        BenchmarkRunner(Semantic, [source], tmp_path / "direct", resolution=resolution),
    ):
        runner.run()
        assert runner.pipeline.resolution == resolution
        assert runner.pipeline.extraction.entity_options == {"model_name": "en_core_web_lg"}

    # Even the plain defaults are a choice when they are passed directly.
    runner = BenchmarkRunner(Semantic, [source], tmp_path / "plain", extraction=ExtractionConfig())
    runner.run()
    assert runner.pipeline.extraction == ExtractionConfig()


def test_a_custom_pipeline_receives_only_what_was_set(source, tmp_path):
    BenchmarkRunner(FilePipeline, [source], tmp_path / "a").run()
    BenchmarkRunner(FilePipeline, [source], tmp_path / "b", extra={"seed": 3}).run()
    assert FilePipeline.created == [{}, {"seed": 3}]


@pytest.mark.parametrize("existing", [True, False], ids=["empty directory", "new directory"])
def test_an_empty_output_directory_gets_only_this_run(source, tmp_path, existing):
    out = tmp_path / "out"
    if existing:
        out.mkdir()
    result = BenchmarkRunner(FilePipeline, [source], out).run()
    assert result.num_entities == 1
    assert result.artifacts == {"json": str(out / "knowledge_graph.json")}

    out = tmp_path / "nothing"
    if existing:
        out.mkdir()
    result = BenchmarkRunner(NoMetrics, [source], out).run()
    assert set(result.metrics) == {"wall_time_s"}
    assert result.artifacts == {}


def test_a_previous_run_never_supplies_metrics_or_artifacts(source, tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    stale = {"overall_score": 0.99, "num_entities": 77, "num_triples": 88}
    names = ("metrics.json", "results_summary.json", "entity_duplicates.json")
    old = [out / name for name in (*names, "knowledge_graph.json", "notes.json")]
    for path in old:
        path.write_text(json.dumps(stale), encoding="utf-8")
        os.utime(path, (1, 1))

    result = BenchmarkRunner(NoMetrics, [source], out).run()
    assert set(result.metrics) == {"wall_time_s"}
    assert result.artifacts == {}
    # Only the runner's own results are removed.
    assert (out / "notes.json").exists() and (out / "knowledge_graph.json").exists()

    (out / "metrics.json").write_text(json.dumps(stale), encoding="utf-8")

    class Broken(FilePipeline):
        def build_kg(self, chunks):
            raise RuntimeError("no graph")

    with pytest.raises(RuntimeError, match="no graph"):
        BenchmarkRunner(Broken, [source], out).run()
    assert not (out / "metrics.json").exists()
    assert not (out / "results_summary.json").exists()


def test_a_configured_dataset_is_requested_once_as_one_file(tmp_path, monkeypatch):
    requests = []

    def download(name, path, **params):
        requests.append((name, path, params))
        Path(path).parent.mkdir(parents=True)
        Path(path).write_text("{}", encoding="utf-8")

    monkeypatch.setattr(Data, "download", download)
    monkeypatch.setitem(PIPELINE_REGISTRY, "none", NoMetrics)
    folder = tmp_path / "data"
    config = ExperimentConfig(
        name="d",
        pipeline_variant="none",
        input_paths=[folder],
        output_dir=tmp_path / "out",
        dataset_name="wikipedia",
        dataset_params={"language": "en"},
    )
    BenchmarkRunner.from_config(config).run()
    assert requests == [("wikipedia", str(folder / "articles.jsonl"), {"language": "en"})]

    # A mistake in the variant must not cost a download.
    with pytest.raises(ValueError, match="Unknown pipeline variant"):
        BenchmarkRunner.from_config(replace(config, pipeline_variant="typo")).run()
    assert len(requests) == 1


def test_variants_read_the_same_files_and_the_summary_has_no_score(source, tmp_path, monkeypatch):
    monkeypatch.setitem(PIPELINE_REGISTRY, "one", FilePipeline)
    monkeypatch.setitem(PIPELINE_REGISTRY, "two", FilePipeline)
    results = benchmark.compare_variants(["one", "two"], iter([source]), tmp_path / "out")
    assert [r.input_paths for r in results.values()] == [[str(source)]] * 2
    summary = json.loads((tmp_path / "out" / "comparison_summary.json").read_text())
    assert summary["comparison"] == [
        {"variant": name, "entities": 1, "triples": 0, "pipeline_variant": "FilePipeline"}
        for name in ("one", "two")
    ]
