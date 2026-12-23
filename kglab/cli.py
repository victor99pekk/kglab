"""Command-line entry point for KGLab."""

import argparse
from pathlib import Path

from dotenv import load_dotenv

from kglab._shared.run_manifest import next_run_dir
from kglab.benchmark_pipeline import BenchmarkRunner, ExperimentConfig
from kglab.kg_eval import evaluate_kg
from kglab.pipelines import PIPELINE_REGISTRY


def _resolve_output_dir(output_arg: Path | None) -> Path:
    """Resolve the output directory for a pipeline run.

    If ``--output`` is explicitly provided, use it as-is (backward compatible).
    Otherwise, auto-increment under ``generated_KGs/KG_0``, ``generated_KGs/KG_1``, …
    """
    if output_arg is not None:
        return output_arg.resolve()
    return next_run_dir("generated_KGs").resolve()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        allow_abbrev=False,
        description="KGLab — build and evaluate knowledge graphs",
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--experiment",
        "-e",
        type=Path,
        default=None,
        help="Path to an experiment YAML config file. When provided, runs the "
        "full benchmark pipeline and writes a results_summary.json.",
    )
    source.add_argument(
        "--input",
        "-i",
        type=Path,
        nargs="+",
        help="Input data paths for a direct pipeline run.",
    )
    parser.add_argument(
        "--output",
        "-o",
        type=Path,
        default=None,
        help="Output directory.  When omitted, auto-increments under "
        "generated_KGs/ (KG_0, KG_1, …).  Ignored when --experiment is used.",
    )
    parser.add_argument(
        "--variant",
        default="surface",
        choices=list(PIPELINE_REGISTRY.keys()),
        help="Pipeline variant to run (ignored when --experiment is used).",
    )
    parser.add_argument(
        "--ontology",
        type=Path,
        default=None,
        help="Path to ontology YAML (default: packaged ontology).",
    )
    parser.add_argument(
        "--neo4j",
        action="store_true",
        default=False,
        help="Stream the KG directly into Neo4j while building (no in-memory graph).",
    )
    parser.add_argument(
        "--clear-neo4j",
        action="store_true",
        default=False,
        help="Wipe the Neo4j database before streaming (requires --neo4j).",
    )
    args = parser.parse_args(argv)
    if args.clear_neo4j and not args.neo4j:
        parser.error("--clear-neo4j requires --neo4j")

    load_dotenv(dotenv_path=Path.cwd() / ".env")
    if args.experiment:
        config = ExperimentConfig.from_yaml(args.experiment)
        runner = BenchmarkRunner.from_config(config)
        runner.run()

        if args.neo4j:
            runner.pipeline.upload_to_neo4j(clear=args.clear_neo4j)
        return

    # ── Direct pipeline mode (backward compatible) ─────────────
    pipeline_cls = PIPELINE_REGISTRY[args.variant]
    pipeline_kwargs: dict = {}
    if args.ontology:
        pipeline_kwargs["ontology_path"] = str(args.ontology)
    if args.neo4j:
        # Stream the KG directly into Neo4j during the build — no in-memory
        # graph, and the returned graph_store is a live Neo4jGraphStore.
        pipeline_kwargs["graph_store_backend"] = "neo4j"
        pipeline_kwargs["graph_store_options"] = {"clear": args.clear_neo4j}

    output_dir = _resolve_output_dir(args.output)
    pipeline = pipeline_cls(**pipeline_kwargs)
    kg = pipeline.execute(
        input_paths=[str(p) for p in args.input],
        output_dir=str(output_dir),
    )

    # Evaluation is external to the pipeline — score the built KG here.
    evaluate_kg(kg, output_dir=output_dir)


if __name__ == "__main__":
    main()
