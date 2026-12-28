"""Local recipes and registered file-based pipelines.

Use LocalPipeline.local().replace(...) to customize the offline recipe.
PIPELINE_REGISTRY supplies named variants for the legacy BenchmarkRunner.
"""

from kglab.pipelines._base import Pipeline
from kglab.pipelines.baseline import Baseline
from kglab.pipelines.local import Semantic
from kglab.pipelines.local_pipeline import Pipeline as LocalPipeline
from kglab.pipelines.streaming import StreamingPipeline

PIPELINE_REGISTRY: dict[str, type[Pipeline]] = {
    # "baseline" is the canonical name used by ExperimentConfig defaults and
    # the example YAML configs; "surface" is a legacy alias kept for the
    # comparison tooling (compare_variants / compare_matrix).
    "baseline": Baseline,
    "surface": Baseline,
    "semantic": Semantic,
}

__all__ = [
    "Baseline",
    "LocalPipeline",
    "PIPELINE_REGISTRY",
    "Pipeline",
    "Semantic",
    "StreamingPipeline",
]
