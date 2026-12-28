"""Exercise the composable recipe and file compatibility path without models or services."""

import json
from dataclasses import FrozenInstanceError, replace
from functools import partial

import pytest
import yaml

from kglab import data
from kglab._shared import Document, ExportConfig, PreprocessResult
from kglab._shared.records import Evidence, Fact, input_digest, to_record
from kglab.graph import Graph
from kglab.kg_build.extract.local import rules
from kglab.kg_build.resolve.local import exact
from kglab.kg_eval import differences, score
from kglab.kg_export.graph_store import JSONGraphStore, NetworkXGraphStore
from kglab.kg_export.neo4j.upload import validate_upload
from kglab.kg_export.sqlite_store import SQLiteStore
from kglab.pipelines import Baseline, LocalPipeline, Semantic
from kglab.pipelines._base import Pipeline as LegacyPipeline
from kglab.pipelines.checkpoint import load_extraction, preparation_key, save_extraction
from kglab.pipelines.local_pipeline import Pipeline
from kglab.preprocess.local import sentences, whole

SAMPLE = data.tiny()
A, B = SAMPLE.documents
C, D = SAMPLE.more_documents


def _separate(mentions):
    return {m.id: "occurrence:" + m.id for m in mentions}


@pytest.mark.parametrize(
    ("source", "hint"),
    [(SAMPLE, "dataset.documents"), (A, r"\[document\]"), ("posts.jsonl", "datasets.from_paths")],
)
def test_build_explains_how_to_supply_documents(source, hint):
    with pytest.raises(TypeError, match=hint):
        Pipeline.local().build(source)


def test_default_and_replacement_are_independent():
    base = Pipeline.local()
    assert LocalPipeline is Pipeline
    assert issubclass(Baseline, LegacyPipeline)
    other = base.replace(chunker=whole)
    doc = replace(A, content=A.content + " " + B.content)
    assert len(base.extract([doc]).chunks) == 2
    assert len(other.extract([doc]).chunks) == 1
    assert base.preparation_key() == preparation_key(chunker=sentences, extractor=rules)
    assert base.preparation_key() != other.preparation_key()
    with pytest.raises(FrozenInstanceError):
        base.chunker = whole


@pytest.mark.parametrize(
    "changes",
    [
        {"missing": 1},
        {"transforms": (sentences,)},
        {"chunker": exact},
        {"resolver": rules},
        {"extractor": lambda d: ()},
        {"resolver": None},
    ],
)
def test_bad_configuration_fails_before_execution(changes):
    with pytest.raises(TypeError):
        Pipeline.local().replace(**changes)


def test_declared_kinds_and_async_stages_are_checked():
    def stage(doc):
        return doc

    stage.stage_kind = "transform"

    async def asynchronous(_):
        return ()

    for chunker in (stage, asynchronous):
        with pytest.raises(TypeError, match="chunker"):
            Pipeline.local().replace(chunker=chunker)


def test_transform_order_is_separate_from_resolver_and_redacts_settings():
    def tag(doc, *, value, api_key):
        doc.metadata["tags"] = doc.metadata.get("tags", "") + value
        return doc

    tag.cache_key = {"version": 1, "nested": {"password": "sentinel"}}
    stages = [partial(tag, value=s, api_key="sentinel") for s in ("a", "b")]
    base = Pipeline.local().replace(transforms=stages)
    stages.reverse()
    reverse = base.replace(transforms=stages)
    doc = replace(A, metadata={})
    assert base.extract([doc]).documents[0].metadata["tags"] == "ab"
    assert reverse.extract([doc]).documents[0].metadata["tags"] == "ba"
    assert not doc.metadata
    assert base.preparation_key() and base.preparation_key() != reverse.preparation_key()
    description = base.describe()
    assert "sentinel" not in json.dumps(description)
    assert description["transforms"][0]["options"]["value"] == "a"


def test_replay_does_not_repeat_extraction_or_change_the_artifact(tmp_path):
    calls = []

    def counted(doc, chunk):
        calls.append(doc.doc_id)
        return rules(doc, chunk)

    counted.cache_key = "counting-rules-v1"
    base = Pipeline.local().replace(extractor=counted)
    trial = base.replace(resolver=_separate)
    assert base.preparation_key() == trial.preparation_key()
    frozen = base.extract(iter(SAMPLE.documents))
    path = save_extraction(frozen, tmp_path / "input.json")
    before = path.read_bytes()
    reloaded = load_extraction(path)
    graph = base.from_extraction(reloaded)
    other = trial.from_extraction(reloaded)
    assert calls == ["A", "B"]
    assert path.read_bytes() == before and to_record(reloaded) == to_record(frozen)
    assert score(graph.snapshot, SAMPLE.labels)["facts"]["f1"] == 1.0
    assert "split" in {r["kind"] for r in differences(graph.snapshot, other.snapshot)}
    assert len(other.entities) == 4
    with pytest.raises(ValueError, match="Membership"):
        base.replace(resolver=lambda _: {}).from_extraction(reloaded)
    assert calls == ["A", "B"]


def test_append_extracts_only_new_documents_and_keeps_review(tmp_path):
    calls = []

    def counted(doc, chunk):
        calls.append(doc.doc_id)
        return rules(doc, chunk)

    counted.cache_key = "rules-v1"
    recipe = Pipeline.local().replace(extractor=counted)
    store = SQLiteStore(tmp_path / "saved.db")
    first = recipe.build([A], store=store)
    assert isinstance(first, Graph)
    (job,) = first.facts
    reviewed = first.add_facts(
        [Fact(job.subject, job.predicate, job.object, (Evidence("editor"),))]
    )
    reviewed.save(store, overwrite=True)
    expanded = recipe.add(Graph.load(store), documents=iter((B, C, D)))
    assert calls == ["A", "B", "C", "D"]
    assert len(expanded.facts) == 2
    employment = next(f for f in expanded.facts if f.subject == job.subject)
    assert {e.source for e in employment.evidence} == {"A", "D", "editor"}
    assert recipe.add(expanded, documents=[D]).snapshot == expanded.snapshot
    with pytest.raises(ValueError, match="reviewed endpoint"):
        recipe.replace(resolver=_separate).add(reviewed, documents=[B])
    with pytest.raises(ValueError, match="source"):
        recipe.add(expanded, documents=[replace(A, source="other")])
    assert to_record(Graph.load(store).snapshot) == to_record(reviewed.snapshot)
    assert recipe.build([B]).snapshot != reviewed.snapshot
    assert Graph.load(store).snapshot == reviewed.snapshot


def test_incompatible_append_fails_without_reading_input():
    def forbidden():
        pytest.fail("unexpected read")
        yield A

    base = Pipeline.local()
    graph = base.build([A])
    for trial in (base.replace(chunker=whole), base.replace(chunker=lambda d: sentences(d))):
        with pytest.raises(ValueError, match="fingerprint"):
            trial.add(graph, documents=forbidden())
    with pytest.raises(TypeError, match="store"):
        base.build(forbidden(), store=object())


def _source(path, *docs):
    path.write_text(
        "".join(
            json.dumps({"id": doc.doc_id, "text": doc.content, "source": doc.source}) + "\n"
            for doc in docs
        ),
        encoding="utf-8",
    )
    return path


def test_baseline_reload_append_and_run_isolation(tmp_path):
    pipe = Baseline()
    initial = _source(tmp_path / "initial.jsonl", A)
    old = pipe.execute([initial], tmp_path / "first", graph_store_backend="json")
    assert old["snapshot"] == Pipeline.local().build([A]).snapshot
    path = tmp_path / "first" / "knowledge_graph.json"
    before = path.read_bytes()
    store = JSONGraphStore(path)
    more = _source(tmp_path / "more.jsonl", B, C, D)
    out = tmp_path / "second"
    out.mkdir()
    (out / "metrics.json").write_text('{"overall_score": 99}')
    result = pipe.execute([more], out, existing_store=store, cache=True)
    assert result["snapshot"] == Pipeline.local().build((A, B, C, D)).snapshot
    assert path.read_bytes() == before and len(store.graph) == 4
    assert {r["id"] for r in result["entities"]} == set(result["graph"].nodes)
    payload = json.loads((out / "knowledge_graph.json").read_text())
    assert validate_upload(payload) == validate_upload(to_record(result["snapshot"]))
    with pytest.raises(ValueError):
        validate_upload({**payload, "triples": payload["triples"][:-1]})
    facts = [t for t in payload["triples"] if t["predicate"] == "works_at"]
    names = {
        n["id"]: n["name"] for n in payload["entities"] if n["type"] not in ("Chunk", "Document")
    }
    assert sorted((names[t["subject"]], names[t["object"]]) for t in facts) == [
        ("Alice", "Acme"),
        ("Alice", "Acme"),
        ("Bob", "Acme"),
    ]
    assert len({t["source_chunk_id"] for t in facts}) == 3
    manifest = yaml.safe_load((out / "run_manifest.yaml").read_text())
    assert "overall_score" not in manifest["results"]
    assert manifest["run"]["input_digest"] == input_digest((B, C, D))
    assert manifest["stages"]["extraction"]["name"].endswith(".rules")
    assert pipe.input_paths == [] and pipe.graph_store_backend is None
    again = pipe.execute([more], out, cache=True)
    assert again["snapshot"] == Pipeline.local().build((B, C, D)).snapshot
    assert isinstance(again["graph_store"], NetworkXGraphStore)
    assert not isinstance(again["graph_store"], JSONGraphStore)
    assert "A" not in again["graph"]


def test_baseline_rejects_stale_projection_before_append(tmp_path):
    result = Baseline(output_dir=tmp_path).build_kg([A])
    result["graph"].remove_node("A")
    with pytest.raises(ValueError):
        Baseline().build_kg([B], existing_store=result["graph_store"])


def test_custom_preprocess_preserves_document_ids_and_full_legacy_lists(tmp_path):
    class Custom(Baseline):
        def preprocess(self):
            name = self.input_paths[0].stem
            parent = "doc:" + name
            text = f"{name} works at Acme."
            key = "chunk:" + name
            chunk = Document(text, source="fixture", doc_id=key, metadata={"parent_doc_id": parent})
            return PreprocessResult(
                chunks=[chunk],
                entities=[
                    {"id": name, "name": name, "type": "PERSON", "source_chunk_ids": [key]},
                    {"id": "Acme", "name": "Acme", "type": "ORG", "source_chunk_ids": [key]},
                ],
                triples=[(name, "works_at", "Acme", text, key)],
                extra={"fixture": name},
            )

    pipe = Custom()
    first = pipe.execute([tmp_path / "Alice.txt"], tmp_path / "one")
    assert "doc:Alice" in first["graph"]
    prior = JSONGraphStore(tmp_path / "one" / "knowledge_graph.json")
    result = pipe.execute([tmp_path / "Bob.txt"], tmp_path / "two", existing_store=prior)
    assert result["extra"] == {"fixture": "Bob"}
    assert "doc:Bob" not in prior.graph
    payload = json.loads((tmp_path / "two" / "knowledge_graph.json").read_text())
    _, rows = validate_upload(payload)
    assert {row["source_chunk_id"] for row in rows if row["predicate"] == "works_at"} == {
        "chunk:Alice",
        "chunk:Bob",
    }
    assert {e["id"] for e in payload["entities"]} == set(result["graph"])
    assert {t["object"] for t in payload["triples"] if t["predicate"] == "part_of"} == {
        "doc:Alice",
        "doc:Bob",
    }
    assert {t["evidence_sentence"] for t in payload["triples"] if t["predicate"] == "works_at"} == {
        A.content,
        B.content,
    }


def test_semantic_defaults_and_rejected_options(tmp_path):
    semantic = Semantic(extraction=None, resolution=None)
    assert semantic.extraction.entity_options["model_name"] == "en_core_web_lg"
    assert semantic.resolution.method == "embedding"
    with pytest.raises(TypeError, match="Unknown Baseline"):
        Baseline(bad_option="unsupported")
    with pytest.raises(ValueError, match="Unknown export"):
        Baseline().execute(
            [_source(tmp_path / "a.jsonl", A)],
            tmp_path / "out",
            export_config=ExportConfig(formats=["unknown"]),
        )
    assert not (tmp_path / "out" / "run_manifest.yaml").exists()


def test_store_signature_checked_before_reading_input():
    class BadStore:
        def save(self, snapshot):
            pytest.fail("store should never run")

    def unexpected():
        pytest.fail("input should not be read")
        yield A

    with pytest.raises(TypeError, match=r"store.save"):
        Pipeline.local().build(unexpected(), store=BadStore())


def test_legacy_restarted_chunk_indices_keep_both_source_passages(tmp_path):
    from kglab._shared import ExtractionConfig

    def chunk(source, text):
        return Document(
            text,
            source=source,
            doc_id="doc0:chunk0",
            metadata={"parent_doc_id": "doc0", "chunk_index": 0},
        )

    pipe = Baseline(
        output_dir=tmp_path,
        extraction=ExtractionConfig(entity_method="regex", relation_method="ontology_rules"),
    )
    first = pipe.build_kg([chunk("file1", A.content)])
    prior = first["graph_store"]
    second = pipe.build_kg([chunk("file2", B.content)], existing_store=prior)
    chunks = [node for node in second["entities"] if node["type"] == "Chunk"]
    assert {(c["source"], c["text"]) for c in chunks} == {
        ("file1", A.content),
        ("file2", B.content),
    }
    assert len({c["id"] for c in chunks}) == 2
    assert prior.graph.nodes["doc0:chunk0"]["text"] == A.content
    with pytest.raises(ValueError, match="Conflicting"):
        pipe.build_kg([chunk("file1", B.content)], existing_store=prior)


def test_partial_description_includes_effective_defaults():
    def custom(language, doc, chunk, threshold=0.1, *, password="secret"):
        return rules(doc, chunk)

    pipe = Pipeline.local().replace(extractor=partial(custom, "en", threshold=0.2))
    options = pipe.describe()["extractor"]["options"]
    assert options == {"language": "en", "threshold": 0.2, "password": "[redacted]"}


def test_baseline_exposes_the_recipe_it_executes_and_preserves_legacy_options():
    pipe = Baseline()
    recipe = pipe.local_recipe
    assert recipe is not None
    assert recipe.chunker is sentences and recipe.extractor is rules and recipe.resolver is exact
    assert pipe.build_kg([A, B])["snapshot"] == recipe.build([A, B]).snapshot
    pipe.chunk_target_tokens = 20
    assert pipe.local_recipe is None
    assert Semantic().local_recipe is None
