"""Run registered pipelines on the same files, optionally with several resolvers.

Usage::

    from kglab.benchmark_pipeline import compare_matrix, compare_variants

    # Pairwise
    results = compare_variants(
        ["surface", "semantic"],
        input_paths=["data/wikipedia/"],
        output_dir="output/comparison/",
    )

    # Full matrix
    results = compare_matrix(
        variants=["surface", "semantic"],
        resolutions=["string", "embedding"],
        input_paths=["data/wikipedia/"],
        output_dir="output/matrix/",
    )

``comparison_summary.json`` lists entity and triple counts. It has no score, because the
``overall_score`` in each ``metrics.json`` describes the shape of a graph and not whether
its facts are correct.

To measure correctness, use :func:`kglab.benchmark_pipeline.paired.compare` with labels.
This module can be called as that function, so ``benchmark_pipeline.compare(...)`` works
although a function and a submodule share the name.
"""

from __future__ import annotations

import json
import sys
from collections.abc import Iterable, Mapping, Sequence
from itertools import product
from pathlib import Path
from types import ModuleType
from typing import Any

from kglab._shared.records import Dataset
from kglab._shared.stage_config import (
    ResolutionConfig,
)
from kglab._shared.types import Document
from kglab.benchmark_pipeline.paired import ComparisonReport
from kglab.benchmark_pipeline.paired import compare as _compare
from kglab.benchmark_pipeline.report import BenchmarkResult
from kglab.benchmark_pipeline.runner import BenchmarkRunner
from kglab.pipelines import PIPELINE_REGISTRY


def compare_variants(
    variants: Sequence[str],
    input_paths: Sequence[str | Path],
    output_dir: str | Path = "output/comparison",
    **pipeline_kwargs: Any,
) -> dict[str, BenchmarkResult]:
    """Run each pipeline variant on the same input and compare results.

    Args:
        variants: Pipeline variant names (e.g. ``["surface", "semantic"]``).
        input_paths: Data files or directories.
        output_dir: Root output directory — each variant gets a subdirectory.
        **pipeline_kwargs: Forwarded to ``BenchmarkRunner`` (extraction, resolution, …).

    Returns:
        ``{variant_name: BenchmarkResult}`` dict.

    Example::

        results = compare_variants(
            ["surface", "semantic"],
            input_paths=["data/wikipedia/"],
        )
        for name, r in results.items():
            print(f"{name}: entities={r.num_entities}, triples={r.num_triples}")
    """
    return compare_matrix(variants, input_paths, output_dir, **pipeline_kwargs)


def compare_matrix(
    variants: Sequence[str],
    input_paths: Sequence[str | Path],
    output_dir: str | Path = "output/matrix",
    *,
    resolutions: Sequence[str] | None = None,
    **pipeline_kwargs: Any,
) -> dict[str, BenchmarkResult]:
    """Run a parameter sweep — every combination of variant × resolution.

    Preprocessing architecture is not swept here: it is fixed per pipeline
    variant (override ``preprocess()`` in a subclass to change it).

    Args:
        variants: Pipeline variant names.
        input_paths: Data files or directories.
        output_dir: Root directory — each combination gets a subdirectory.
        resolutions: Resolution methods to sweep (e.g. ``["string", "embedding"]``).
        **pipeline_kwargs: Additional args forwarded to ``BenchmarkRunner``.

    Returns:
        ``{combo_name: BenchmarkResult}`` dict.

    Example::

        results = compare_matrix(
            variants=["surface", "semantic"],
            resolutions=["string", "embedding"],
            input_paths=["data/wikipedia/"],
        )
        # Runs 4 combinations: surface/string, surface/embedding, semantic/string, …
    """
    root = Path(output_dir)
    # Every run must get the same files, even if the caller passed a generator.
    paths = list(input_paths)

    res_methods = list(resolutions) if resolutions else [None]  # type: ignore[list-item]

    results: dict[str, BenchmarkResult] = {}

    for variant, res in product(variants, res_methods):
        # Build a descriptive combo name
        parts = [variant]
        if res:
            parts.append(f"res_{res}")
        combo_name = "__".join(parts)

        pipeline_cls = PIPELINE_REGISTRY[variant]
        combo_dir = root / combo_name
        runner_kwargs: dict[str, Any] = dict(pipeline_kwargs)

        if res:
            runner_kwargs["resolution"] = ResolutionConfig(method=res)

        runner = BenchmarkRunner(
            pipeline=pipeline_cls,
            input_paths=list(paths),
            output_dir=combo_dir,
            **runner_kwargs,
        )
        result = runner.run()
        results[combo_name] = result

    _write_comparison_summary(results, root)
    return results


def _write_comparison_summary(
    results: dict[str, BenchmarkResult],
    output_dir: Path,
) -> None:
    """Write the counts of all runs, without the heuristic score."""
    rows: list[dict[str, Any]] = []
    for name, r in results.items():
        rows.append(
            {
                "variant": name,
                "entities": r.num_entities,
                "triples": r.num_triples,
                "pipeline_variant": r.pipeline_variant,
            }
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    summary = {"comparison": rows}
    (output_dir / "comparison_summary.json").write_text(
        json.dumps(summary, indent=2, default=str), encoding="utf-8"
    )


class _CallableModule(ModuleType):
    """Let ``kglab.benchmark_pipeline.compare`` be both this module and the function.

    Importing a submodule rebinds its name on the package, so a function exported under
    the same name would be replaced by the module as soon as anything imported it.
    """

    def __call__(
        self, pipelines: Mapping[str, Any], *, dataset: Dataset | Iterable[Document]
    ) -> ComparisonReport:
        return _compare(pipelines, dataset=dataset)


sys.modules[__name__].__class__ = _CallableModule
