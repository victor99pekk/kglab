"""Offline install and command checks, using the cache populated by uv sync."""

import os
import subprocess
import sys
from pathlib import Path
from unittest.mock import Mock
from zipfile import ZipFile

import pytest

from kglab import cli
from kglab.pipelines import Baseline

ROOT = Path(__file__).resolve().parents[1]


def test_installed_wheel(tmp_path):
    env = {**os.environ, "UV_OFFLINE": "1", "PYTHONNOUSERSITE": "1"}
    env.pop("PYTHONPATH", None)
    env.pop("VIRTUAL_ENV", None)

    def run(*args, cwd=ROOT):
        return subprocess.run(
            args, cwd=cwd, env=env, check=True, stdout=subprocess.PIPE, text=True
        ).stdout

    run("uv", "build", "--wheel", "--python", sys.executable, "--out-dir", tmp_path)
    (wheel,) = tmp_path.glob("kglab-*.whl")
    with ZipFile(wheel) as archive:
        assert (
            archive.read("kglab/resources/default_ontology.yaml")
            == (ROOT / "configs/default_ontology.yaml").read_bytes()
        )
        for fixture in (ROOT / "kglab/data/fixtures").glob("*.json"):
            assert archive.read(fixture.relative_to(ROOT).as_posix()) == fixture.read_bytes()

    venv = tmp_path / "venv"
    # A fresh locked sync caches wheels but may never read the package index.
    # Reuse the lock directly so an offline install needs no cached index entries.
    env["UV_PROJECT_ENVIRONMENT"] = str(venv)
    run("uv", "sync", "--locked", "--no-dev", "--no-install-project", "--python", sys.executable)
    scripts = venv / ("Scripts" if os.name == "nt" else "bin")
    python = scripts / "python"
    run("uv", "pip", "install", "--python", python, "--no-deps", wheel)
    run("uv", "pip", "check", "--python", python)
    empty = tmp_path / "empty"
    empty.mkdir()
    help_text = run(scripts / "kg-gen", "--help", cwd=empty)
    assert "--experiment" in help_text
    assert "--linking" not in help_text
    run(
        python,
        "-I",
        "-c",
        """
import sys
from importlib.metadata import version
from pathlib import Path
import kglab
from kglab.pipelines import Baseline

assert Path(kglab.__file__).resolve().is_relative_to(Path(sys.prefix).resolve())
assert kglab.__version__ == version("kglab")
assert "works_at" in Baseline()._load_ontology().relationship_types
custom = Path("my ontology.yaml")
custom.write_text("entity_types: {ONLY: {description: custom}}")
ontology = Baseline(ontology_path=custom)._load_ontology()
assert ontology.entity_types == {"ONLY": {"description": "custom"}}
assert ontology.relationship_types == {}
""",
        cwd=empty,
    )


def test_missing_optional_dependencies_explain_installation(monkeypatch):
    from kglab.kg_build.extract.registry import create_entity_method
    from kglab.preprocess.curate.en.processing import CurationTextProcessor
    from kglab.preprocess.dedup import GlobalDeduplicator

    monkeypatch.setitem(sys.modules, "datasketch", None)
    monkeypatch.setitem(sys.modules, "spacy", None)
    with pytest.raises(ImportError, match="--extra dedup"):
        GlobalDeduplicator().cluster(
            [{"doc_id": "A", "content": "Alice works at Acme.", "quality_score": 1.0}]
        )
    with pytest.raises(ImportError, match="--extra spacy"):
        create_entity_method("spacy").extract("Alice works at Acme.")
    with pytest.raises(RuntimeError, match="--extra spacy"):
        CurationTextProcessor("en").word_tokens("Alice works at Acme.")


def test_missing_override_does_not_fall_back(tmp_path):
    with pytest.raises(FileNotFoundError):
        Baseline(ontology_path=tmp_path / "missing.yaml")._load_ontology()


def test_experiment_dispatch(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    config = tmp_path / "example.yaml"
    config.write_text("name: smoke\ninput:\n  paths: [example.jsonl]\n")
    factory = Mock()
    monkeypatch.setattr(cli.BenchmarkRunner, "from_config", factory)
    cli.main(["--experiment", str(config)])
    factory.assert_called_once()
    assert factory.call_args.args[0].name == "smoke"
    factory.return_value.run.assert_called_once_with()


@pytest.mark.parametrize("args", [[], ["-i", "x", "--linking"], ["-i", "x", "--clear-neo4j"]])
def test_invalid_arguments(args):
    with pytest.raises(SystemExit) as exc:
        cli.main(args)
    assert exc.value.code == 2


@pytest.mark.parametrize("argument", ["GRAPH_PATH=my graph.json", "GRAPH=kg/demo"])
def test_upload_without_clear(argument):
    command = subprocess.check_output(["make", "-n", "neo4j-upload", argument], cwd=ROOT, text=True)
    assert "upload_graph(" in command
    assert "clear=False" in command
    assert "clear=True" not in command


def test_wikipedia_enrichment_is_explicit():
    download = subprocess.check_output(["make", "-n", "download-wikipedia"], cwd=ROOT, text=True)
    full = subprocess.check_output(["make", "-n", "wikipedia-full"], cwd=ROOT, text=True)
    assert "--extra data" in download and "enrich=False" in download
    assert "--extra data" in full and "enrich=True" in full


def test_default_install_is_core_only():
    command = subprocess.check_output(["make", "-n", "install"], cwd=ROOT, text=True)
    assert command.strip() == "uv sync --locked"
