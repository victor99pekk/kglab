"""Benchmark pipeline — run and compare KG generation pipelines.

Paired comparison of whole pipelines on one dataset, scored if it has labels::

    from kglab import benchmark_pipeline as benchmark
    from kglab import data as datasets

    report = benchmark.compare({"base": base, "trial": trial}, dataset=datasets.tiny())
    print(report.summary())
    print(report.differences(limit=5))
    report.save("comparison.json")

See ``kglab.benchmark_pipeline.paired`` for what a pipeline must provide.

Targeted stage benchmarks (each tests one stage with gold data)::

    from kglab.benchmark_pipeline import Benchmark
    from kglab.pipelines import Baseline, Semantic
    from kglab._shared.stage_config import ResolutionConfig

    result = Benchmark.Dedup().run(
        pipelines={
            "surface": Baseline(),
            "semantic": Semantic(),
        }
    )

    result = Benchmark.Resolution().run(
        pipelines={
            "string": Baseline(),
            "embed": Baseline(resolution=ResolutionConfig(method="embedding")),
        }
    )

Single pipeline (with YAML config for reproducibility)::

    from kglab.benchmark_pipeline import BenchmarkRunner, ExperimentConfig

    config = ExperimentConfig.from_yaml("experiments/001_baseline/config.yaml")
    runner = BenchmarkRunner.from_config(config)
    result = runner.run()
"""

from typing import TYPE_CHECKING

from kglab.benchmark_pipeline._bundled import bundled_data_dir
from kglab.benchmark_pipeline.benchmark import Benchmark
from kglab.benchmark_pipeline.compare import compare_matrix, compare_variants
from kglab.benchmark_pipeline.config import ExperimentConfig
from kglab.benchmark_pipeline.paired import ComparisonReport
from kglab.benchmark_pipeline.render import format_stage, format_stages
from kglab.benchmark_pipeline.report import BenchmarkResult, StageResult, write_report
from kglab.benchmark_pipeline.runner import BenchmarkRunner

# The legacy compare submodule forwards calls to the typed paired comparison.
if TYPE_CHECKING:
    from kglab.benchmark_pipeline.paired import compare
else:
    from kglab.benchmark_pipeline import compare

__all__ = [
    "Benchmark",
    "BenchmarkResult",
    "BenchmarkRunner",
    "ComparisonReport",
    "ExperimentConfig",
    "StageResult",
    "bundled_data_dir",
    "compare",
    "compare_matrix",
    "compare_variants",
    "format_stage",
    "format_stages",
    "write_report",
]
