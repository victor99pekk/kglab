"""Run the published examples and code blocks, and check local links and commands.

Everything runs offline in empty directories against a wheel built from this source tree.
The expected output is the text that the reader sees: the ``Expected output`` section of
an example, or the ``text`` block after a Python block of a guide or notebook.

A block that cannot run offline has ``<!-- not run: reason -->`` on the line above it. In a
notebook, the cell has a ``not-run: reason`` tag.
"""

import ast
import json
import os
import re
import shutil
import subprocess
import sys
import textwrap
from pathlib import Path
from zipfile import ZipFile

import pytest

import kglab
from kglab import Graph, Pipeline, SQLiteStore, datasets

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = sorted((ROOT / "examples").glob("*.py"))
NOTEBOOKS = sorted((ROOT / "tutorial").glob("*.ipynb"))
RESEARCH = {"kg_for_llm_training.ipynb", "kg_storage_agnostic.ipynb"}
GUIDES = [
    ROOT / name
    for name in (
        "README.md",
        "CONTRIBUTING.md",
        "kglab/README.md",
        "examples/README.md",
        "docs/usage.md",
        "docs/tutorial.md",
        "docs/input_data_format.md",
        "docs/api_reference.md",
        "docs/neo4j_setup.md",
        "experiments/kg/001_baseline/README.md",
    )
]
PAGES = [*GUIDES, *NOTEBOOKS]

ROOT_NAMES = set(kglab.__all__)

COMMANDS = {
    "build": {"--input", "--output"},
    "add": {"--graph", "--input", "--output"},
    "export": {"--graph", "--output"},
    "benchmark": {"--dataset", "--output"},
    "--experiment": set(),
    "--help": set(),
}

OFFLINE = """
import runpy, socket, sys

def refuse(*args, **kwargs):
    raise OSError("examples must run offline")

socket.socket.connect = socket.create_connection = socket.getaddrinfo = refuse
sys.argv = sys.argv[1:]
runpy.run_path(sys.argv[0], run_name="__main__")
"""


# ── Published text ─────────────────────────────────────────────


def markdown(page: Path) -> str:
    """Return a page as Markdown, with the code cells of a notebook as Python blocks."""
    text = page.read_text(encoding="utf-8")
    if page.suffix != ".ipynb":
        return text
    parts = []
    for cell in json.loads(text)["cells"]:
        source = "".join(cell["source"])
        if cell["cell_type"] == "code":
            reasons = [
                tag for tag in cell["metadata"].get("tags", []) if tag.startswith("not-run:")
            ]
            marker = f"<!-- not run:{reasons[0].removeprefix('not-run:')} -->\n" if reasons else ""
            source = f"{marker}```python\n{source}\n```"
        parts.append(source)
    return "\n\n".join(parts)


def blocks(page: Path) -> list[tuple[str, str | None, str | None]]:
    """Return ``(code, expected output, reason not to run)`` for each Python block."""
    pattern = re.compile(
        r"(?:<!-- not run: (?P<reason>[^\n]+?) -->\n)?```python\n(?P<code>.*?)\n```"
        r"(?:\n+```text\n(?P<text>.*?)\n```)?",
        re.DOTALL,
    )
    return [(m["code"], m["text"], m["reason"]) for m in pattern.finditer(markdown(page))]


def expected_output(example: Path) -> str:
    doc = ast.get_docstring(ast.parse(example.read_text(encoding="utf-8")))
    return textwrap.dedent(doc.split("Expected output::\n\n")[1]).strip()


def without_seconds(text: str) -> str:
    """Mask the time at the end of each row of a comparison table."""
    return re.sub(r"(?m)^(\S+ +\d+ +\d+ .*) \d+\.\d{3}$", r"\1 SECONDS", text).strip()


# ── Running ────────────────────────────────────────────────────


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    """Run Python in an empty directory against a fresh wheel, without a network."""
    source = tmp_path_factory.mktemp("source")
    for name in ("pyproject.toml", "README.md", "LICENSE"):
        shutil.copy(ROOT / name, source)
    shutil.copytree(ROOT / "kglab", source / "kglab", ignore=shutil.ignore_patterns("__pycache__"))
    env = {key: value for key, value in os.environ.items() if not key.startswith("KGLAB")}
    env |= {"UV_OFFLINE": "1", "PYTHONNOUSERSITE": "1", "PYTHONIOENCODING": "utf-8"}
    dist = tmp_path_factory.mktemp("dist")
    subprocess.run(
        ["uv", "build", "--wheel", "--python", sys.executable, "--out-dir", dist, source],
        env=env,
        check=True,
        capture_output=True,
    )
    (wheel,) = dist.glob("kglab-*.whl")
    installed = tmp_path_factory.mktemp("installed")
    with ZipFile(wheel) as archive:
        archive.extractall(installed)
    # The wheel comes before the editable install of this checkout.
    env["PYTHONPATH"] = str(installed)

    def run(*args, cwd, check=True):
        result = subprocess.run(
            [sys.executable, "-P", *map(str, args)],
            cwd=cwd,
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
        )
        if check:
            assert result.returncode == 0, result.stderr
        return result

    location = run("-c", "import kglab; print(kglab.__file__)", cwd=dist).stdout.strip()
    assert Path(location).resolve().is_relative_to(installed.resolve())
    return run


def run_offline(run, script: Path, *args, cwd: Path) -> str:
    launcher = cwd.parent / f"{cwd.name}-offline.py"
    launcher.write_text(OFFLINE, encoding="utf-8")
    return run(launcher, script, *args, cwd=cwd).stdout


@pytest.mark.parametrize("example", EXAMPLES, ids=lambda path: path.stem)
def test_example_prints_its_expected_output(run, tmp_path, example):
    cwd, output = tmp_path / "work", tmp_path / "out put"
    cwd.mkdir()
    output.mkdir()
    takes_folder = "OUTPUT_DIRECTORY" in example.read_text(encoding="utf-8")
    assert run_offline(
        run, example, *([output] if takes_folder else []), cwd=cwd
    ).strip() == expected_output(example)
    assert not list(cwd.iterdir()), "an example must not write to the current directory"
    assert bool(list(output.iterdir())) == takes_folder


def runnable_pages() -> list:
    pages = []
    for page in PAGES:
        code = [code for code, _, reason in blocks(page) if reason is None]
        if code:
            pages.append(pytest.param(page, id=page.relative_to(ROOT).as_posix()))
    return pages


@pytest.mark.parametrize("page", runnable_pages())
def test_published_blocks_run_in_order(run, tmp_path, page):
    cwd = tmp_path / "work"
    cwd.mkdir()
    published = [(code, text) for code, text, reason in blocks(page) if reason is None]
    marker = "=== next block ==="
    script = tmp_path / "blocks.py"
    script.write_text(
        f"\nprint({marker!r})\n".join(code for code, _ in published), encoding="utf-8"
    )
    printed = run_offline(run, script, cwd=cwd).split(f"{marker}\n")
    assert len(printed) == len(published)
    for output, (code, text) in zip(printed, published, strict=True):
        if text is not None:
            assert without_seconds(output) == without_seconds(text), code


def test_documented_commands_agree_with_python(run, tmp_path):
    inputs = tmp_path / "examples/data"
    shutil.copytree(ROOT / "examples/data", inputs)
    commands = documented_commands(ROOT / "README.md")
    assert [line.split()[1] for line in commands] == ["build", "add", "export", "benchmark"]
    for command in commands:
        run("-m", "kglab.cli", *command.split()[1:], cwd=tmp_path)

    recipe = Pipeline.local()
    output = tmp_path / "output/demo"
    base = recipe.build(datasets.from_paths(inputs / "first.jsonl").documents)
    assert Graph.load(output / "first.json").snapshot == base.snapshot
    expanded = recipe.add(base, documents=datasets.from_paths(inputs / "more.jsonl").documents)
    assert Graph.load(output / "both.json").snapshot == expanded.snapshot
    assert (len(expanded.entities), len(expanded.facts)) == (3, 2)
    assert (output / "both.graphml").stat().st_size
    report = json.loads((output / "report.json").read_text(encoding="utf-8"))
    results = report["results"]
    assert set(results) == {"exact", "per_occurrence"}
    assert results["exact"]["metrics"]["facts"]["f1"] == 1
    assert results["per_occurrence"]["metrics"]["facts"]["f1"] == 0.5
    assert results["per_occurrence"]["shared_with"] == "exact"


def test_documented_yaml_exports_the_same_graph(run, tmp_path):
    usage = markdown(ROOT / "docs/usage.md")
    (example,) = re.findall(r"```yaml\n(.*?)```", usage, re.DOTALL)
    config = tmp_path / "config.yaml"
    config.write_text(example, encoding="utf-8")
    (tmp_path / "posts.jsonl").write_text(
        '{"id": "A", "text": "Alice works at Acme."}\n', encoding="utf-8"
    )
    run("-m", "kglab.cli", "--experiment", config, cwd=tmp_path)
    output = tmp_path / "posts-run"
    saved = Graph.load(output / "knowledge_graph.json")
    assert len(saved.snapshot.facts) == 1
    assert Graph.load(SQLiteStore(output / "knowledge_graph.db")).snapshot == saved.snapshot
    assert (output / "knowledge_graph.graphml").stat().st_size


def documented_commands(page: Path) -> list[str]:
    code = re.findall(r"```bash\n(.*?)```", markdown(page), re.DOTALL)
    return re.findall(r"(?m)^(?:uv run (?:--no-sync |--locked )?)?(kg-gen .*)$", "\n".join(code))


def test_every_example_is_listed_and_states_its_output():
    listing = (ROOT / "examples/README.md").read_text(encoding="utf-8")
    assert len(EXAMPLES) == 9
    for example in EXAMPLES:
        assert f"]({example.name})" in listing
        assert expected_output(example)


@pytest.mark.parametrize("page", [*EXAMPLES, *PAGES], ids=lambda path: path.name)
def test_code_is_valid_and_uses_public_names(page):
    """The recipe needs nothing private. Only the older pipelines take private settings."""
    if page in EXAMPLES:
        sources = [page.read_text(encoding="utf-8")]
    else:
        sources = [code for code, _, _ in blocks(page)]
    for source in sources:
        for node in ast.walk(ast.parse(source)):
            if not isinstance(node, ast.ImportFrom) or not node.module.startswith("kglab"):
                continue
            names = {alias.name for alias in node.names}
            if node.module == "kglab":
                assert names <= ROOT_NAMES
            elif node.module == "kglab._shared.stage_config":
                assert page not in EXAMPLES and "Baseline" in "\n".join(sources)
            else:
                assert "._" not in node.module
                module = __import__(node.module, fromlist=sorted(names))
                assert all(hasattr(module, name) for name in names)


def slugs(page: Path) -> set[str]:
    headings = re.findall(r"(?m)^#+ (.+)$", re.sub(r"(?s)```.*?```", "", markdown(page)))
    return {re.sub(r"[^\w\- ]", "", h.lower()).replace(" ", "-") for h in headings}


@pytest.mark.parametrize("page", PAGES, ids=lambda path: path.relative_to(ROOT).as_posix())
def test_local_links_resolve(page):
    text = re.sub(r"(?s)```.*?```", "", markdown(page))
    links = re.findall(r"\]\(([^)\s]+)\)", text) + re.findall(r'(?:src|href)="([^"]+)"', text)
    for link in links:
        if re.match(r"[a-z]+:", link):
            continue
        name, _, anchor = link.partition("#")
        target = (page.parent / name).resolve() if name else page
        assert target.exists(), link
        assert target.is_relative_to(ROOT), link
        if anchor:
            assert anchor in slugs(target), link


def test_readme_python_examples_also_work_independently(run, tmp_path):
    for index, (code, expected, _) in enumerate(blocks(ROOT / "README.md")):
        cwd = tmp_path / str(index)
        cwd.mkdir()
        script = tmp_path / f"{index}.py"
        script.write_text(code, encoding="utf-8")
        printed = run_offline(run, script, cwd=cwd)
        assert without_seconds(printed) == without_seconds(expected)


def test_site_links_to_maintained_pages():
    site = (ROOT / "docs/index.html").read_text(encoding="utf-8")
    readme = markdown(ROOT / "README.md")
    install = re.search(r"```bash\n(.*?)```", readme, re.DOTALL)[1].strip()
    assert install in site
    clone = install.splitlines()[0]
    assert clone in markdown(ROOT / "CONTRIBUTING.md")
    branch = re.search(r"git clone --branch (\S+)", clone)[1]
    linked = re.findall(rf"github\.com/victor99pekk/kglab/blob/{re.escape(branch)}/([^\"#]+)", site)
    assert set(linked) >= {"README.md", "examples/README.md", "docs/tutorial.md"}
    assert all(ROOT / name in GUIDES for name in linked)


@pytest.mark.parametrize("page", PAGES, ids=lambda path: path.relative_to(ROOT).as_posix())
def test_commands_are_current(page):
    for command in documented_commands(page):
        _, name, *options = command.split()
        assert name in COMMANDS, command
        assert {word for word in options if word.startswith("--")} == COMMANDS[name], command
    text = markdown(page)
    for script in re.findall(r"python (\S+\.py)", text):
        assert (ROOT / script).exists(), script
    targets = re.findall(r"(?m)^([\w-]+):", (ROOT / "Makefile").read_text(encoding="utf-8"))
    for target in re.findall(r"(?m)^make ([\w-]+)", text):
        assert target in targets, target
    for extra in re.findall(r"--extra (\S+)", text.replace("`", " ")):
        extra = extra.rstrip(",.")
        assert re.search(rf"(?m)^{extra} = \[", (ROOT / "pyproject.toml").read_text()), extra


def test_notebooks_have_no_saved_output_and_research_ones_are_labeled():
    assert len(NOTEBOOKS) == 4
    for notebook in NOTEBOOKS:
        cells = json.loads(notebook.read_text(encoding="utf-8"))["cells"]
        assert not any(cell.get("outputs") for cell in cells), notebook
        introduction = "".join(cells[0]["source"])
        assert ("not part of the supported workflow" in introduction) == (notebook.name in RESEARCH)
        if notebook.name in RESEARCH:
            assert all(reason for _, _, reason in blocks(notebook))


def test_gold_data_has_one_authoritative_copy():
    assert not (ROOT / "tutorial/benchmarks").exists()
    samples = ("data", "tutorial/data")
    first, second = (ROOT / name / "llm_demo/articles.jsonl" for name in samples)
    assert first.read_bytes() != second.read_bytes(), "these are two different samples"
