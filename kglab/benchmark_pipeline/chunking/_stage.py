"""Find the implementation of a stage that a pipeline really runs.

Shared by the stage runners. A stage is benchmarked only if it can be called alone:

1. A recipe has the stage as a callable field (``chunker``, ``extractor``, ``resolver``).
2. A pipeline runs :class:`Baseline`'s own ``preprocess`` or ``build_kg``, whose methods
   and settings are known.
3. A pipeline with its own ``preprocess`` names the method in ``preprocess_summary``,
   together with every setting of that method.

Anything else is unsupported. A default is never substituted for an unknown method.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

from kglab.pipelines import Baseline


class UnsupportedStageError(Exception):
    """The stage of this pipeline cannot be run alone. The message says why."""


def unsupported(reason: object) -> dict[str, Any]:
    """The result of a pipeline that was not benchmarked. It never contains a metric."""
    return {"status": "unsupported", "reason": str(reason)}


def stage_callable(pipeline: Any, field: str) -> Callable[..., Any] | None:
    """Return the pipeline's own callable for a recipe field, if it has one."""
    recipe = getattr(pipeline, "local_recipe", None)
    if (
        recipe is not None
        and runs_baseline(pipeline, "preprocess")
        and runs_baseline(pipeline, "build_kg")
    ):
        pipeline = recipe
    stage = getattr(pipeline, field, None)
    return stage if callable(stage) else None


def runs_baseline(pipeline: Any, method: str) -> bool:
    """Whether the pipeline inherits Baseline's *method* without overriding it."""
    bound = getattr(pipeline, method, None)
    return getattr(bound, "__func__", None) is getattr(Baseline, method)


def preprocess_method(
    pipeline: Any, key: str, baseline_method: str
) -> tuple[str, str, Mapping[str, Any]]:
    """Return a preprocessing method, how it is known, and the mapping with its settings."""
    summary = getattr(pipeline, "preprocess_summary", None) or {}
    declared = summary.get(key)
    name = type(pipeline).__name__
    if runs_baseline(pipeline, "preprocess"):
        if getattr(pipeline, "local_recipe", None) is not None:
            raise UnsupportedStageError(f"The local recipe does not run the legacy {key} stage")
        if declared not in (None, baseline_method):
            raise UnsupportedStageError(
                f"{name} declares {key}={declared!r}, but its inherited preprocess() runs "
                f"{baseline_method!r}"
            )
        return baseline_method, "baseline", vars(pipeline)
    if declared is None:
        raise UnsupportedStageError(
            f"{name} does not run Baseline.preprocess(), and does not name its method as "
            f"{key!r} in preprocess_summary"
        )
    return declared, "declared", summary


def required(settings: Mapping[str, Any], method: str, keys: list[str]) -> list[Any]:
    """Return the settings of a method, or refuse to guess the missing ones."""
    missing = [key for key in keys if settings.get(key) is None]
    if missing:
        raise UnsupportedStageError(
            f"preprocess_summary names the method {method!r} without {', '.join(missing)}"
        )
    return [settings[key] for key in keys]
