"""Benchmark runner — run a pipeline and collect standardized results.

Simple usage (no YAML needed)::

    from kglab.benchmark_pipeline import BenchmarkRunner
    from kglab.pipelines import Baseline

    runner = BenchmarkRunner(
        pipeline=Baseline,
        input_paths=["data/wikipedia/"],
        output_dir="output/my_experiment/",
    )
    result = runner.run()
    print(result.num_entities, result.num_triples)

YAML config (for reproducibility)::

    config = ExperimentConfig.from_yaml("experiments/001_baseline/config.yaml")
    runner = BenchmarkRunner.from_config(config)
    result = runner.run()

``overall_score`` is a heuristic about the shape of the graph. It does not measure whether
the facts are correct. To compare pipelines, with labels if there are any, use
``kglab.benchmark_pipeline.paired.compare``. To test one stage, pass several pipelines into
``Benchmark.<Stage>.run(pipelines={...})``.

**Known limitation.** A stage block in an experiment config that spells out exactly the
default values cannot be told apart from an omitted one. A preset such as ``semantic`` then
keeps its own method. Check ``config_snapshot`` in the result for what was used, or pass the
stage config to ``BenchmarkRunner(...)`` directly.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from kglab.benchmark_pipeline.config import ExperimentConfig
from kglab.benchmark_pipeline.paired import _public
from kglab.benchmark_pipeline.report import BenchmarkResult, write_report
from kglab.pipelines import PIPELINE_REGISTRY, Pipeline

_STAGES = ("extraction", "resolution", "build")
_RESULT_FILES = ("metrics.json", "results_summary.json", "entity_duplicates.json")


class BenchmarkRunner:
    """Run a pipeline and collect standardized results.

    Two ways to use it:

    1. **Direct** — pass a pipeline class, input paths, and output dir::

        runner = BenchmarkRunner(
            pipeline=Baseline,
            input_paths=["data/"],
            output_dir="output/my_exp/",
        )
        result = runner.run()

    2. **From YAML** — for reproducible, version-controlled experiments::

        config = ExperimentConfig.from_yaml("experiments/001/config.yaml")
        runner = BenchmarkRunner.from_config(config)
        result = runner.run()

    The result is a ``BenchmarkResult`` with metrics, structural audit,
    artifact paths, and timestamps — everything you need to compare runs.
    """

    @classmethod
    def help(cls) -> str:
        """Return a guide to using BenchmarkRunner.

        Covers the two main usage modes (direct and YAML-config)
        and the difference between whole-pipeline benchmarks and
        stage-specific benchmarks.

        Example::

            print(BenchmarkRunner.help())
        """
        return (
            "BenchmarkRunner — Whole-Pipeline Benchmarking\n"
            "==============================================\n"
            "BenchmarkRunner runs an ENTIRE KG pipeline end-to-end and\n"
            "collects standardized results (metrics, structural audit,\n"
            "artifact paths, timestamps).\n\n"
            "This is different from stage-specific benchmarks\n"
            "(Benchmark.Dedup, Benchmark.Extraction, etc.) which test\n"
            "a single pipeline stage against a gold dataset.\n\n"
            "Two usage modes:\n\n"
            "  1. Direct (programmatic) — good for quick experiments:\n"
            "       runner = BenchmarkRunner(\n"
            "           pipeline=Baseline,\n"
            '           input_paths=["data/wikipedia/"],\n'
            '           output_dir="output/my_exp/",\n'
            "       )\n"
            "       result = runner.run()\n\n"
            "  2. YAML config — good for reproducible, version-controlled runs:\n"
            '       config = ExperimentConfig.from_yaml("experiments/001/config.yaml")\n'
            "       runner = BenchmarkRunner.from_config(config)\n"
            "       result = runner.run()\n\n"
            "Result output (per run):\n"
            "  • knowledge_graph.json  — the KG artifact\n"
            "  • metrics.json          — entities, triples, completeness, consistency,\n"
            "                            duplication and overall_score, a heuristic\n"
            "                            that does not measure correctness\n"
            "  • results_summary.json  — full BenchmarkResult serialized\n\n"
            "For stage-specific benchmarks (testing one component against\n"
            "gold data), see:\n"
            "  print(Benchmark.help())\n"
        )

    def __init__(
        self,
        pipeline: type[Pipeline] | None = None,
        input_paths: list[str | Path] | None = None,
        output_dir: str | Path = "output",
        *,
        ontology_path: str | Path | None = None,
        extraction: Any = None,
        resolution: Any = None,
        build: Any = None,
        extra: dict[str, Any] | None = None,
    ) -> None:
        """Create a benchmark runner directly (no YAML required).

        Args:
            pipeline: A ``Pipeline`` subclass (e.g. ``Baseline``).
            input_paths: Directories or files to load.
            output_dir: Where results are written.
            ontology_path: Path to a YAML ontology file (optional).
            extraction: ``ExtractionConfig`` for custom extraction settings.
            resolution: ``ResolutionConfig`` for custom resolution settings.
            build: ``BuildConfig`` for custom graph construction settings.
            extra: Additional kwargs forwarded to the pipeline constructor.
        """
        self._pipeline_cls = pipeline
        self._input_paths = [Path(p) for p in (input_paths or [])]
        self._output_dir = Path(output_dir)
        self._ontology_path = Path(ontology_path) if ontology_path else None
        self._extraction = extraction
        self._resolution = resolution
        self._build = build
        self._extra = extra or {}
        self._config: ExperimentConfig | None = None
        self.pipeline: Pipeline | None = None

    # ── Factory ─────────────────────────────────────────────────

    @classmethod
    def from_config(cls, config: ExperimentConfig) -> BenchmarkRunner:
        """Create a runner from a YAML-based experiment config."""
        runner = cls.__new__(cls)
        runner._config = config
        runner._pipeline_cls = None
        runner._input_paths = []
        runner._output_dir = Path("output")
        runner._ontology_path = None
        runner._extraction = None
        runner._resolution = None
        runner._build = None
        runner._extra = {}
        runner.pipeline = None
        return runner

    # ── Public API ──────────────────────────────────────────────

    def run(self) -> BenchmarkResult:
        """Run the pipeline and return aggregated results.

        If constructed from a YAML config, uses that config's settings.
        Otherwise uses the direct parameters passed to ``__init__``.
        """
        if self._config is not None:
            return self._run_from_config(self._config)

        return self._run_direct()

    # ── Direct execution ────────────────────────────────────────

    def _run_direct(self) -> BenchmarkResult:
        if self._pipeline_cls is None:
            raise ValueError(
                "No pipeline specified. Pass pipeline= to BenchmarkRunner() "
                "or use BenchmarkRunner.from_config()."
            )
        if not self._input_paths:
            raise ValueError("No input paths specified. Pass input_paths= to BenchmarkRunner().")

        return self._execute(
            self._pipeline_cls,
            self._pipeline_kwargs(
                self._ontology_path,
                self._extra,
                {name: getattr(self, f"_{name}") for name in _STAGES},
            ),
            input_paths=self._input_paths,
            output_dir=self._output_dir,
            pipeline_variant=self._pipeline_cls.__name__,
        )

    # ── Config-driven execution ─────────────────────────────────

    def _run_from_config(self, config: ExperimentConfig) -> BenchmarkResult:
        # 0. Resolve the pipeline before downloading anything for it
        pipeline_cls = self._resolve_pipeline(config.pipeline_variant)

        # 1. Ensure dataset is downloaded (cached if already present)
        if config.dataset_name:
            from kglab.data import Data

            if not config.input_paths:
                raise ValueError(
                    f"Experiment specifies dataset '{config.dataset_name}' "
                    "but has no input.paths to download to."
                )
            dataset_path = Path(config.input_paths[0])
            # The directory does not exist before the first download.
            if dataset_path.is_dir() or dataset_path.suffix.lower() != ".jsonl":
                dataset_path = dataset_path / "articles.jsonl"

            params = dict(config.dataset_params)
            sampler_cfg = params.pop("sampler", None)
            if sampler_cfg is not None:
                from kglab.data import sampler_from_config

                params["sampler"] = sampler_from_config(sampler_cfg)
            Data.download(
                config.dataset_name,
                path=str(dataset_path),
                **params,
            )

        # 2. A config always has a value for each stage. One that equals the default of
        #    ExperimentConfig counts as omitted, so that a preset such as Semantic keeps
        #    its own methods instead of getting the Baseline ones.
        defaults = ExperimentConfig(name=config.name)
        stages = {
            name: value
            for name in _STAGES
            if (value := getattr(config, name)) != getattr(defaults, name)
        }
        extra = dict(config.extra)
        # A YAML ``preprocess:`` block arrives as a raw dict via ``extra``;
        # flatten it into the pipeline's flat preprocessing knobs.
        raw_preprocess = extra.pop("preprocess", None)
        if isinstance(raw_preprocess, dict):
            extra.update(raw_preprocess)

        return self._execute(
            pipeline_cls,
            self._pipeline_kwargs(config.ontology_path, extra, stages),
            input_paths=config.input_paths,
            output_dir=config.output_dir,
            pipeline_variant=config.pipeline_variant,
        )

    # ── Shared execution and result collection ──────────────────

    @staticmethod
    def _pipeline_kwargs(
        ontology_path: Path | None, extra: dict[str, Any], stages: dict[str, Any]
    ) -> dict[str, Any]:
        """Collect only the arguments that were set.

        An unused ``None`` would look like a choice to a preset and replace its default.
        An ``extra`` key wins over the stage config of the same name.
        """
        kwargs: dict[str, Any] = {}
        if ontology_path:
            kwargs["ontology_path"] = str(ontology_path)
        kwargs.update(extra)
        for name, value in stages.items():
            if value is not None:
                kwargs.setdefault(name, value)
        return kwargs

    def _execute(
        self,
        pipeline_cls: type[Pipeline],
        pipeline_kwargs: dict[str, Any],
        *,
        input_paths: list[Path],
        output_dir: Path,
        pipeline_variant: str,
    ) -> BenchmarkResult:
        pipeline = pipeline_cls(**pipeline_kwargs)
        self.pipeline = pipeline

        output_dir.mkdir(parents=True, exist_ok=True)
        # Results of an earlier run must not survive a run that fails or writes none.
        for name in _RESULT_FILES:
            (output_dir / name).unlink(missing_ok=True)
        before = _file_states(output_dir)

        t0 = time.perf_counter()
        kg = pipeline.execute(
            input_paths=[str(p) for p in input_paths],
            output_dir=str(output_dir),
        )
        elapsed_s = time.perf_counter() - t0

        # Evaluation is external to pipelines — score the built KG here so
        # every variant is measured identically.
        self._evaluate_and_write(kg, output_dir)

        # Optional Neo4j upload
        upload = self._config is not None and self._config.upload_neo4j
        clear = self._config is not None and self._config.clear_neo4j
        if upload:
            pipeline.upload_to_neo4j(clear=clear)

        return self._collect_results(
            input_paths=input_paths,
            output_dir=output_dir,
            before=before,
            elapsed_s=elapsed_s,
            pipeline_variant=pipeline_variant,
            neo4j_uploaded=upload,
            neo4j_cleared=upload and clear,
        )

    def _evaluate_and_write(self, kg: dict[str, Any] | None, output_dir: Path) -> None:
        """Score the built KG and write ``metrics.json``.

        Delegates to ``kglab.kg_eval.evaluate_kg`` — pipelines only
        build + export, the runner measures.  Pipelines without an
        in-memory graph (e.g. Neo4j-backed streaming) have nothing to
        score here; if they wrote their own ``metrics.json``, it is
        respected.  A pipeline that returns nothing gets no metrics, since
        zeros would look like a measurement.
        """
        from kglab.kg_eval import evaluate_kg

        if not kg:
            return
        evaluate_kg(kg, output_dir=output_dir)

    def _collect_results(
        self,
        input_paths: list[Path],
        output_dir: Path,
        before: dict[str, tuple[int, int]],
        elapsed_s: float,
        pipeline_variant: str,
        neo4j_uploaded: bool,
        neo4j_cleared: bool,
    ) -> BenchmarkResult:
        """Read back metrics and assemble the BenchmarkResult."""
        metrics_path = output_dir / "metrics.json"
        metrics: dict[str, Any] = {}
        structural_audit: dict[str, Any] = {}
        if metrics_path.exists():
            loaded = json.loads(metrics_path.read_text(encoding="utf-8"))
            structural_audit = loaded.pop("structural_audit", {})
            metrics = loaded

        # Write full entity duplicate pairs to a separate file
        all_dupes = structural_audit.get("entity_duplication", {}).pop("all_duplicate_pairs", None)
        if all_dupes:
            dupes_path = output_dir / "entity_duplicates.json"
            dupes_path.write_text(json.dumps(all_dupes, indent=2, default=str))
            print(f"[benchmark] entity duplicates → {dupes_path}")

        metrics["wall_time_s"] = round(elapsed_s, 2)

        # List only what this run wrote. The graph keeps its short key.
        artifacts: dict[str, str] = {}
        for name, state in sorted(_file_states(output_dir).items()):
            path = output_dir / name
            if (
                (path.suffix in (".json", ".graphml") or name == "knowledge_graph.db")
                and name != "metrics.json"
                and before.get(name) != state
            ):
                key = path.suffix.lstrip(".") if path.stem == "knowledge_graph" else name
                artifacts["sqlite" if name == "knowledge_graph.db" else key] = str(path)

        # None means that the pipeline applied its own default for the stage.
        config_snapshot: dict[str, Any] = {
            name: _public(getattr(self.pipeline, name, None)) for name in _STAGES
        }
        if self._config is not None:
            config_snapshot |= {
                "description": self._config.description,
                "ontology_path": str(self._config.ontology_path)
                if self._config.ontology_path
                else None,
                "llm_judge": self._config.llm_judge,
            }

        result = BenchmarkResult(
            experiment_name=self._config.name if self._config else pipeline_variant,
            pipeline_variant=pipeline_variant,
            input_paths=[str(p) for p in input_paths],
            output_dir=str(output_dir),
            metrics=metrics,
            structural_audit=structural_audit,
            artifacts=artifacts,
            neo4j_uploaded=neo4j_uploaded,
            neo4j_cleared=neo4j_cleared,
            config_snapshot=config_snapshot,
        )

        report_path = write_report(result, output_dir)
        print(f"[benchmark] results_summary → {report_path}")
        return result

    # ── Internal ────────────────────────────────────────────────

    @staticmethod
    def _resolve_pipeline(variant: str) -> type[Pipeline]:
        """Look up a pipeline class by its registered variant name."""
        cls = PIPELINE_REGISTRY.get(variant)
        if cls is None:
            available = ", ".join(sorted(PIPELINE_REGISTRY.keys()))
            raise ValueError(f"Unknown pipeline variant: '{variant}'. Available: {available}")
        return cls


def _file_states(directory: Path) -> dict[str, tuple[int, int]]:
    """Return the modification time and size of each file, to tell which ones a run wrote."""
    return {
        path.name: (stat.st_mtime_ns, stat.st_size)
        for path in directory.iterdir()
        if path.is_file()
        for stat in (path.stat(),)
    }
