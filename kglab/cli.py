"""Offline commands over the public KGLab API."""

import argparse
import sys
from contextlib import suppress
from pathlib import Path

import yaml

from kglab import Graph, Mention, Pipeline, benchmark, datasets
from kglab.benchmark_pipeline import BenchmarkRunner, ExperimentConfig

_MIGRATION = (
    "For direct runs use 'kg-gen build --input FILE --output GRAPH.json'. "
    "Move --variant and --ontology to an experiment YAML file. "
    "Use the Python upload API separately for Neo4j. Database clearing is unsupported."
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="kg-gen",
        description="Build and compare knowledge graphs locally. Use fresh output paths.",
        epilog=(
            "Try 'kg-gen build --input posts.jsonl --output graph.json'. "
            "Run 'kg-gen build --help' for input formats and a sample row."
        ),
        allow_abbrev=False,
    )
    parser.add_argument(
        "--experiment",
        "-e",
        type=Path,
        metavar="FILE",
        help="Run YAML with input.paths or the tiny dataset. Paths are relative to FILE. Choose an unused output.dir.",
    )
    commands = parser.add_subparsers(dest="command")
    for name, description in (
        ("build", "Build a JSON snapshot from local documents."),
        ("add", "Add documents to a snapshot and save a new one."),
        ("export", "Export a JSON snapshot as GraphML."),
        ("benchmark", "Compare exact resolution with per_occurrence (one entity per mention)."),
    ):
        command = commands.add_parser(
            name, help=description, description=description, allow_abbrev=False
        )
        if name in ("add", "export"):
            command.add_argument("--graph", type=Path, required=True, help="Input JSON snapshot.")
        if name in ("build", "add"):
            command.add_argument(
                "--input",
                "-i",
                type=Path,
                nargs="+",
                required=True,
                help="English .jsonl, .json, .csv or .txt files or directories.",
            )
            command.epilog = 'Example .jsonl row: {"id":"A","text":"Alice works at Acme."}'
        if name == "benchmark":
            command.add_argument("--dataset", choices=["tiny"], required=True)
        command.add_argument(
            "--output",
            "-o",
            type=Path,
            required=True,
            help="New GraphML file." if name == "export" else "New JSON file.",
        )
    return parser


def _per_occurrence(mentions: tuple[Mention, ...]) -> dict[str, str]:
    return {mention.id: f"entity:{mention.id}" for mention in mentions}


def _experiment(path: Path) -> None:
    config = ExperimentConfig.from_yaml(path)
    runner = BenchmarkRunner.from_config(config)
    # The legacy runner replaces existing artifacts. Reserve a fresh directory
    # before it starts, including when another process runs the same experiment.
    out = config.output_dir
    try:
        out.mkdir(parents=True)
    except FileExistsError as exc:
        raise FileExistsError(f"{out} already exists. Choose a new output.dir") from exc
    try:
        runner.run()
    except BaseException:
        # Baseline finishes its manifest before the runner evaluates the graph.
        (out / "run_manifest.yaml").unlink(missing_ok=True)
        with suppress(OSError):
            out.rmdir()  # only if empty
        raise


def _run(args: argparse.Namespace) -> None:
    if args.experiment:
        _experiment(args.experiment)
        return
    if args.output.exists() or args.output.is_symlink():
        raise FileExistsError(f"{args.output} already exists. Choose a new --output path")
    if args.command == "export":
        Graph.load(args.graph).export(args.output)
        print(f"Wrote GraphML to {args.output}")
        return

    local = Pipeline.local()
    if args.command == "benchmark":
        report = benchmark.compare(
            {"exact": local, "per_occurrence": local.replace(resolver=_per_occurrence)},
            dataset=datasets.tiny(),
        )
        if any(result["status"] != "ok" for result in report.results.values()):
            raise RuntimeError(report.summary())
        report.save(args.output)
        print(report.summary())
        return

    documents = datasets.from_paths(args.input).documents
    if args.command == "add":
        graph = local.add(Graph.load(args.graph), documents=documents)
    else:
        graph = local.build(documents)
    graph.save(args.output)
    print(f"Wrote {args.output} (entities: {len(graph.entities)}, facts: {len(graph.facts)})")
    if not graph.facts:
        print(
            "No facts matched. The English rules recognize whole sentences like "
            '"Alice works at Acme." or "Alice founded Acme." '
            "For other patterns use Pipeline.local().replace(extractor=...) in Python.",
            file=sys.stderr,
        )


def main(argv: list[str] | None = None) -> None:
    parser = _parser()
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0].split("=")[0] in {
        "--input",
        "-i",
        "--output",
        "-o",
        "--variant",
        "--ontology",
        "--neo4j",
        "--clear-neo4j",
    }:
        parser.error(_MIGRATION)
    args = parser.parse_args(argv)
    if bool(args.command) == bool(args.experiment):
        parser.error("Choose one command or --experiment FILE")
    try:
        _run(args)
    except (OSError, ValueError, TypeError, ImportError, RuntimeError, yaml.YAMLError) as exc:
        parser.exit(1, f"{parser.prog}: {exc}\n")


if __name__ == "__main__":
    main()
