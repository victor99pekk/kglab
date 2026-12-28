"""Public API and CLI agreement, including the legacy experiment boundary."""

import json
import subprocess
import sys
from pathlib import Path

import networkx as nx
import pytest
import yaml

import kglab
from kglab import Graph, Pipeline, SQLiteStore, benchmark, cli, datasets
from kglab._shared.records import input_digest
from kglab.pipelines import Baseline
from kglab.pipelines import Pipeline as AbstractPipeline

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / "experiments/kg/001_baseline/config.yaml"


def run(directory, *args, status=0):
    command = Path(sys.executable).with_name("kg-gen" + (".exe" if sys.platform == "win32" else ""))
    result = subprocess.run([command, *args], cwd=directory, text=True, capture_output=True)
    assert result.returncode == status, result.stdout + result.stderr
    assert "Traceback" not in result.stderr
    return result


def test_public_api(tmp_path):
    required = """
        Document Chunk Mention Candidate Entity Evidence Fact Dataset Labels
        Graph Pipeline SQLiteStore make_mention compose save_extraction load_extraction
        datasets benchmark
    """
    assert set(required.split()) <= set(kglab.__all__)
    assert issubclass(Baseline, AbstractPipeline) and not issubclass(Pipeline, AbstractPipeline)
    sample = datasets.tiny()
    base = Pipeline.local()
    checkpoint = tmp_path / "batch.json"
    kglab.save_extraction(base.extract(sample.documents), checkpoint)
    graph = base.from_extraction(kglab.load_extraction(checkpoint))
    store = SQLiteStore(tmp_path / "graph.db")
    graph.save(store)
    assert Graph.load(store).snapshot == graph.snapshot


def test_import_and_help_are_offline(tmp_path):
    subprocess.run(
        [
            sys.executable,
            "-I",
            "-c",
            """
import sys
import kglab
from kglab import cli
clients = {'openai', 'neo4j', 'pymongo', 'requests', 'spacy', 'datasets',
           'huggingface_hub', 'sentence_transformers', 'dotenv', 'torch'}
assert not clients.intersection(sys.modules)
""",
        ],
        check=True,
        cwd=tmp_path,
    )
    help_text = run(tmp_path, "--help").stdout
    for word in ("build", "add", "export", "benchmark", "--experiment", "per_occurrence"):
        assert word in help_text
    assert not list(tmp_path.iterdir())


def test_installed_commands_match_python(tmp_path):
    first = tmp_path / "first batch.jsonl"
    second = tmp_path / "second batch.jsonl"
    first.write_text('{"id":"A","text":"Alice works at Acme."}\n')
    second.write_text('{"id":"B","text":"Bob works at Acme."}\n')
    base = tmp_path / "base graph.json"
    expanded = tmp_path / "more data" / "graph.json"
    export = tmp_path / "more data" / "view.graphml"
    pipeline = Pipeline.local()
    expected = pipeline.build(datasets.from_paths(first).documents)
    build = ["build", "--input", first, "--output", base]
    run(tmp_path, *build)
    assert Graph.load(base).snapshot == expected.snapshot
    original = base.read_bytes()
    add = ["add", "--graph", base, "--input", second, "--output"]
    run(tmp_path, *add, expanded)
    combined = pipeline.add(expected, documents=datasets.from_paths(second).documents)
    assert Graph.load(expanded).snapshot == combined.snapshot
    run(tmp_path, "export", "--graph", expanded, "--output", export)
    view = nx.read_graphml(export)
    assert set(view) == set(combined.to_networkx())
    assert set(view.edges) == set(combined.to_networkx().edges)
    assert len(view) == 7

    assert "exists" in run(tmp_path, *build, status=1).stderr.lower()
    second.write_text('{"id":"A","text":"Alice works at Beta."}\n')
    failure = run(tmp_path, *add, "failed.json", status=1).stderr
    assert "A" in failure and "conflict" in failure.lower()
    assert base.read_bytes() == original
    assert {p for p in tmp_path.rglob("*") if p.is_file()} == {
        first,
        second,
        base,
        expanded,
        export,
    }


def test_cli_explains_an_empty_result_and_how_to_get_a_fact(tmp_path):
    help_text = run(tmp_path, "build", "--help").stdout
    assert ".jsonl" in help_text and ".txt" in help_text
    assert '{"id":"A","text":"Alice works at Acme."}' in help_text
    (tmp_path / "first.txt").write_text("The company employs Alice.")
    done = run(tmp_path, "build", "-i", "first.txt", "-o", "first.json")
    assert "first.json" in done.stdout and "facts: 0" in done.stdout
    assert "Alice works at Acme." in done.stderr and "extractor" in done.stderr
    assert not Graph.load(tmp_path / "first.json").facts
    (tmp_path / "next.txt").write_text("Alice works at Acme.")
    added = run(tmp_path, "add", "--graph", "first.json", "-i", "next.txt", "-o", "both.json")
    assert "entities: 2, facts: 1" in added.stdout
    assert "No facts" not in added.stderr
    exported = run(tmp_path, "export", "--graph", "both.json", "-o", "both.graphml")
    assert "both.graphml" in exported.stdout


def test_cli_rejects_mixed_up_documents_snapshots_and_views(tmp_path):
    source = tmp_path / "posts.jsonl"
    source.write_text('{"text":"Alice founded Acme."}\n')
    error = run(tmp_path, "export", "--graph", source, "-o", "out.graphml", status=1)
    assert "posts.jsonl" in error.stderr and "JSON snapshot" in error.stderr
    for name in ("graph.db", "graph.SQLITE3", "graph.graphml", "graph.jsonl"):
        error = run(tmp_path, "build", "-i", source, "-o", name, status=1)
        assert name in error.stderr and ".json" in error.stderr
    assert list(tmp_path.iterdir()) == [source]


def test_benchmark_reports_both_resolvers(tmp_path):
    output = tmp_path / "paired report.json"
    args = ["benchmark", "--dataset", "tiny", "--output", str(output)]
    result = run(tmp_path, *args)
    assert "per_occurrence" in result.stdout
    report = json.loads(output.read_text())
    assert report["control"] == "exact"
    assert list(report["results"]) == ["exact", "per_occurrence"]
    assert report["results"]["per_occurrence"]["shared_with"] == "exact"
    sample = datasets.tiny()
    base = Pipeline.local()
    trial = base.replace(resolver=lambda mentions: {m.id: f"entity:{m.id}" for m in mentions})
    expected = benchmark.compare({"exact": base, "per_occurrence": trial}, dataset=sample)
    assert report["dataset"] == expected.dataset
    for name in expected.results:
        assert report["results"][name]["metrics"] == expected.results[name]["metrics"]
    original = output.read_bytes()
    with pytest.raises(SystemExit, match="1"):
        cli.main(args)
    assert output.read_bytes() == original
    assert list(tmp_path.iterdir()) == [output]


@pytest.mark.parametrize("packaged", [False, True])
def test_experiment_from_another_directory(tmp_path, packaged):
    project = tmp_path / "example folder"
    project.mkdir()
    path = project / "experiment.yaml"
    if packaged:
        path.write_bytes(EXAMPLE.read_bytes())
        documents = datasets.tiny().documents
        out = project / "outputs"
    else:
        source = project / "my posts.jsonl"
        source.write_text(
            '{"id":"B","text":"Bob works at Acme."}\n{"id":"A","text":"Alice works at Acme."}\n'
        )
        documents = datasets.from_paths(source).documents
        path.write_text(
            "name: local\ninput: {paths: [my posts.jsonl]}\noutput: {dir: my results}\n"
        )
        out = project / "my results"

    run(tmp_path, "--experiment", path)
    assert list(tmp_path.iterdir()) == [project]
    manifest = yaml.safe_load((out / "run_manifest.yaml").read_text())
    assert manifest["run"]["input_digest"] == input_digest(documents)
    assert manifest["results"]["nodes"] == 7
    assert manifest["results"]["entities"] == 3
    assert manifest["results"]["triples"] == 2
    assert manifest["stages"]["resolution"]["name"].endswith(".exact")
    report = json.loads((out / "results_summary.json").read_text())
    assert report["output_dir"] == str(out)
    assert report["artifacts"]["json"] == (out / "knowledge_graph.json").as_posix()
    assert report["metrics"]["num_entities"] == 3
    assert report["metrics"]["num_triples"] == 2
    assert report["metrics"]["facts"]["status"] == "no_labels"
    assert {p.name for p in out.iterdir()} == {
        "knowledge_graph.json",
        "metrics.json",
        "results_summary.json",
        "run_manifest.yaml",
    }
    before = {p: p.read_bytes() for p in out.iterdir()}
    assert "output.dir" in run(tmp_path, "-e", path, status=1).stderr
    assert {p: p.read_bytes() for p in out.iterdir()} == before


def test_yaml_preserves_explicit_stage_and_ontology_path(tmp_path, monkeypatch):
    path = tmp_path / "experiment.yaml"
    path.write_text("""
name: custom
input: {paths: [posts.jsonl]}
ontology: my ontology.yaml
pipeline:
  variant: semantic
  resolution: {method: string}
""")
    config = benchmark.ExperimentConfig.from_yaml(path)
    assert config.ontology_path == tmp_path / "my ontology.yaml"
    assert config.input_paths == [tmp_path / "posts.jsonl"]
    assert config.output_dir == tmp_path / "results"
    monkeypatch.setattr(Baseline, "execute", lambda self, **kwargs: {})
    runner = benchmark.BenchmarkRunner.from_config(config)
    runner.run()
    assert runner.pipeline.resolution.method == "string"


@pytest.mark.parametrize(
    "invalid",
    [
        "unknown: true",
        "input: {}",
        "input: {paths: []}",
        "input: {paths: text.jsonl}",
        "input: {paths: [null]}",
        "input: {dataset: {name: wikipedia}}",
        "input: {dataset: {name: tiny}, paths: [x]}",
        "input: {dataset: {name: tiny, params: {seed: 3}}}",
        "pipeline: {variant: bad}",
        "pipeline: {linking: true}",
        "pipeline: {resolution: {thresold: 0.9}}",
        "pipeline: {build: {graphml: 'false'}}",
        "pipeline: {extraction: {mode: joint, entity_method: spacy}}",
        "pipeline: {extraction: {entity_options: {modle: bad}}}",
        "pipeline: {extraction: {document_relation: {unknown: true}}}",
        "pipeline: {resolution: {method: string, options: {model_name: x}}}",
        "output: {dir: out, dir: other}",
        "output: {folder: out}",
        "neo4j: {upload: true}",
        "neo4j: {clear: true}",
        "evaluation: {llm_judge: true}",
    ],
)
def test_invalid_yaml_fails_before_output(tmp_path, invalid):
    path = tmp_path / "bad.yaml"
    source = "" if invalid.startswith("input:") else "input: {paths: [x]}\n"
    path.write_text(f"name: test\n{source}{invalid}\n")
    with pytest.raises(ValueError):
        benchmark.ExperimentConfig.from_yaml(path)
    assert list(tmp_path.iterdir()) == [path]


def test_missing_input_and_failed_evaluation_leave_no_manifest(tmp_path, monkeypatch):
    path = tmp_path / "experiment.yaml"
    path.write_text("name: broken\ninput: {paths: [input.txt]}\n")
    assert "input.txt" in run(tmp_path, "--experiment", path, status=1).stderr
    assert list(tmp_path.iterdir()) == [path]

    def fail(*args):
        raise RuntimeError("evaluation failed")

    (tmp_path / "input.txt").write_text("Alice works at Acme.")
    monkeypatch.setattr(benchmark.BenchmarkRunner, "_evaluate_and_write", fail)
    with pytest.raises(SystemExit, match="1"):
        cli.main(["-e", str(path)])
    assert not (tmp_path / "results/run_manifest.yaml").exists()


@pytest.mark.parametrize(
    "args",
    [
        ["--experiment", "a.yaml", "build", "-i", "x", "-o", "y"],
        ["--variant", "semantic", "-i", "x"],
        ["--neo4j"],
        ["--clear-neo4j"],
        ["--ontology", "ontology.yaml"],
        ["-i", "x", "-o", "out"],
    ],
)
def test_legacy_and_conflicting_arguments_have_guidance(tmp_path, monkeypatch, capsys, args):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(SystemExit) as exc:
        cli.main(args)
    assert exc.value.code == 2
    assert "kg-gen" in capsys.readouterr().err
    assert not list(tmp_path.iterdir())
