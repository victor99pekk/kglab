"""Resolution benchmark — compare entity merging accuracy against gold clusters.

Each pipeline's own resolver groups the gold items, and the groups are compared with the
gold clusters. The gold labels either names or occurrences, one kind per file.

Names (JSONL), for legacy pipelines only. The same name in two clusters stays two items::

    {"names": ["IBM", "International Business Machines", "IBM Corp"], "cluster_id": 1}
    {"names": ["Apple", "Apple Inc"], "cluster_id": 2}

Occurrences (JSONL), for every pipeline. ``key`` is the label, and is never passed to the
resolver. ``external_id`` is optional input::

    {"id": "a", "text": "Alex Kim works at Acme.",
     "mentions": [{"start": 0, "end": 8, "type": "PERSON", "key": "person:alex-kim-1"}]}
"""

from __future__ import annotations

import json
import time
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass
from math import comb
from pathlib import Path
from typing import Any

from kglab._shared import Document
from kglab._shared.records import Extraction, make_mention, validate
from kglab._shared.stage_config import ResolutionConfig
from kglab.benchmark_pipeline._bundled import bundled_data_dir
from kglab.benchmark_pipeline.chunking._stage import (
    UnsupportedStageError,
    runs_baseline,
    stage_callable,
    unsupported,
)
from kglab.benchmark_pipeline.report import StageResult
from kglab.data import Data
from kglab.kg_build import resolve
from kglab.kg_build.build.assemble import assemble
from kglab.kg_eval.comparison import _rates
from kglab.pipelines import Pipeline
from kglab.pipelines.checkpoint import _name

#: Default location for the gold resolution dataset when no ``dataset`` is passed —
#: the file bundled with the library (no cwd or repo-layout assumptions).
_DEFAULT_DATASET = str(bundled_data_dir() / "resolution_gold.jsonl")


class ResolutionRunner:
    """Benchmark entity resolution quality across pipeline instances.

    Compares how well each pipeline merges entity name variants into
    canonical clusters against gold entity groupings.

    Primary metric: cluster F1 (how well clusters match gold groups).
    """

    def __init__(self, dataset: str | Path = _DEFAULT_DATASET) -> None:
        self.dataset = Path(dataset)

    @classmethod
    def help(cls) -> str:
        """Return a human-readable description of this benchmark.

        Use this to understand what the benchmark measures, the gold
        dataset format, and the metrics it produces — without reading
        the source code.

        Example::

            print(ResolutionRunner.help())
        """
        return (
            "Entity Resolution Benchmark\n"
            "============================\n"
            "What it tests:\n"
            "  Whether a pipeline correctly merges different surface\n"
            "  forms of the same entity (e.g., 'IBM', 'International\n"
            "  Business Machines', 'IBM Corp') into a single canonical\n"
            "  entity. Compares resolved clusters against gold groupings.\n\n"
            "Why it matters:\n"
            "  Unresolved duplicates fragment the KG — the same real-world\n"
            "  entity appears under multiple names, splitting relations\n"
            "  and inflating entity counts. Good resolution produces a\n"
            "  cleaner, more connected graph.\n\n"
            "Gold dataset format (JSONL), one of:\n"
            '  {"names": ["Apple", "Apple Inc"], "cluster_id": 2}\n'
            '  {"text": "Alex Kim works at Acme.",\n'
            '   "mentions": [{"start": 0, "end": 8, "type": "PERSON", "key": "p1"}]}\n'
            "  A resolver(mentions) callable needs the second format, which can\n"
            "  also tell two people with one name apart.\n\n"
            "Primary metrics:\n"
            "  Cluster precision — how pure are the resolved clusters?\n"
            "  Cluster recall — how many gold clusters were recovered?\n"
            "  Cluster F1 — harmonic mean of cluster precision and recall.\n"
            "  Pairwise F1 — F1 over all pairs of items (more granular).\n"
        )

    def run(self, pipelines: dict[str, Pipeline]) -> StageResult:
        """Run resolution benchmark and return metrics per pipeline.

        Args:
            pipelines: ``{name: pipeline}``. A pipeline with a ``resolver(mentions)``
                callable has that callable run on occurrence-labeled gold. A pipeline
                that inherits ``Baseline.build_kg`` has its configured method run.

        Returns:
            A ``StageResult`` wrapping ``{pipeline_name: {method, threshold,
            precision, recall, f1, pairwise_precision, pairwise_recall,
            pairwise_f1, runtime_seconds}}`` — one entry per pipeline, keyed
            by the name given in ``pipelines``. Undefined pairwise rates are
            ``None``. An unsupported pipeline has only ``status`` and ``reason``.
        """
        Data.download("bench_resolution", path=str(self.dataset))
        gold = _load_gold(self.dataset)

        results: dict[str, Any] = {}
        for pipeline_name, pipeline in pipelines.items():
            try:
                method, threshold, options = _resolution_method(pipeline, gold)
            except UnsupportedStageError as reason:
                results[pipeline_name] = unsupported(reason)
                continue
            start = time.perf_counter()
            if callable(method):
                predicted = _run_resolver(method, gold)
                method = _name(method)
            else:
                predicted = _run_registered(gold.items, method, threshold, options)
            elapsed_s = time.perf_counter() - start
            results[pipeline_name] = {
                "status": "scored",
                "method": method,
                "threshold": threshold,
                **_score(gold.clusters, predicted),
                "gold": "names" if gold.extraction is None else "occurrences",
                "n_samples": len(gold.clusters),
                "runtime_seconds": elapsed_s,
            }
        return StageResult(stage="resolution", results=results, dataset=self.dataset)


@dataclass(frozen=True)
class _Gold:
    """Items to resolve, as legacy entities, and the gold cluster of each item ID."""

    items: list[dict[str, Any]]
    clusters: dict[str, Any]
    extraction: Extraction | None = None
    """The labeled occurrences, or None if the gold only has names."""


def _load_gold(path: str | Path) -> _Gold:
    """Load gold names or gold occurrences. See the module documentation.

    Records that share a ``cluster_id`` are merged into one cluster, in which names that
    differ only in case count once.

    Raises:
        FileNotFoundError: If the dataset file does not exist.
        ValueError: If a record is invalid, or the file mixes both formats or is empty.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Resolution gold dataset not found: {path}")
    with open(path, encoding="utf-8") as f:
        rows = [(n, json.loads(line)) for n, line in enumerate(f, start=1) if line.strip()]
    if not rows:
        raise ValueError(f"No gold records found in {path}")
    labeled = sum("mentions" in record for _, record in rows)
    if labeled not in (0, len(rows)):
        raise ValueError(f"{path}: 'names' and 'mentions' records cannot be mixed")
    return _load_occurrences(path, rows) if labeled else _load_names(rows)


def _load_names(rows: list[tuple[int, dict[str, Any]]]) -> _Gold:
    items: dict[tuple[Any, str], dict[str, Any]] = {}
    clusters: dict[str, Any] = {}
    for line_no, record in rows:
        names = record.get("names")
        cluster_id = record.get("cluster_id")
        if (
            not isinstance(names, list)
            or not names
            or not all(isinstance(n, str) and n.strip() for n in names)
        ):
            raise ValueError(
                f"Resolution gold record on line {line_no} has invalid 'names': {record!r}"
            )
        if cluster_id is None:
            raise ValueError(
                f"Resolution gold record on line {line_no} missing 'cluster_id': {record!r}"
            )
        for name in names:
            key = cluster_id, name.casefold().strip()
            if key not in items:
                items[key] = {"id": f"name:{len(items)}", "name": name}
                clusters[items[key]["id"]] = cluster_id
    return _Gold(list(items.values()), clusters)


def _load_occurrences(path: Path, rows: list[tuple[int, dict[str, Any]]]) -> _Gold:
    documents, mentions = [], []
    clusters: dict[str, Any] = {}
    for line_no, record in rows:
        try:
            document = Document(content=record["text"], doc_id=record.get("id", f"gold:{line_no}"))
            documents.append(document)
            for row in record["mentions"]:
                mention = make_mention(
                    document, row["start"], row["end"], row["type"], row.get("external_id")
                )
                if not isinstance(row["key"], str) or not row["key"].strip():
                    raise ValueError("'key' must be a nonempty string")
                mentions.append(mention)
                clusters[mention.id] = row["key"]
        except KeyError as exc:
            raise ValueError(f"{path}:{line_no} — missing {exc}") from exc
        except (AttributeError, TypeError, ValueError) as exc:
            raise ValueError(f"{path}:{line_no} — {exc}") from exc
    if not mentions:
        raise ValueError(f"No gold mentions found in {path}")
    extraction = Extraction(tuple(documents), (), tuple(mentions), (), None)
    validate(extraction)
    items = [{"id": m.id, "name": m.name, "type": m.type} for m in extraction.mentions]
    return _Gold(items, clusters, extraction)


def _resolution_method(pipeline: Any, gold: _Gold) -> tuple[Any, float | None, dict[str, Any]]:
    """Return the pipeline's resolver, or the registered method that Baseline would run."""
    resolver = stage_callable(pipeline, "resolver")
    if resolver is not None:
        if gold.extraction is None:
            raise UnsupportedStageError(
                "resolver(mentions) needs source occurrences, but this gold only has names. "
                "Use gold with 'text' and 'mentions'"
            )
        return resolver, None, {}
    if not runs_baseline(pipeline, "build_kg"):
        raise UnsupportedStageError(
            f"{type(pipeline).__name__} has no resolver callable and does not run "
            "Baseline.build_kg(), so its resolution method is unknown"
        )
    if getattr(pipeline, "local_recipe", None) is not None:
        raise UnsupportedStageError(
            "Custom preprocessing may return documents or pre-extracted records, which use "
            "different resolvers. Supply a resolver callable to benchmark it."
        )
    config = pipeline.resolution or ResolutionConfig.from_dict(pipeline._config.get("resolution"))
    return config.method, config.threshold, dict(config.options)


def _run_resolver(resolver: Any, gold: _Gold) -> dict[str, str]:
    """Resolve every occurrence, with the same checks as when a graph is built."""
    assert gold.extraction is not None
    return assemble(gold.extraction, resolver(gold.extraction.mentions)).membership


def _run_registered(
    items: list[dict[str, Any]], method: str, threshold: float | None, options: dict[str, Any]
) -> dict[str, str]:
    """Resolve the items as ``Baseline.build_kg`` does, and map each ID to its entity.

    The registered methods compare names and types, so they cannot separate namesakes.
    """
    _, targets = resolve.with_method_and_mapping(
        items, method=method, threshold=threshold, **options
    )
    return {item["id"]: targets.get(item["id"], item["id"]) for item in items}


def _score(gold: Mapping[str, Any], predicted: Mapping[str, Any]) -> dict[str, float | None]:
    """Compute cluster and pairwise precision/recall/F1 from the cluster of each item.

    Cluster metrics use the best match of each cluster on the other side:

    * precision — how pure the predicted clusters are (fraction of items that belong to
      the most common gold cluster of their predicted cluster).
    * recall — how much of the gold clusters was recovered (fraction of items that are in
      the most common predicted cluster of their gold cluster).

    Pairwise metrics count pairs of items — a pair is a true positive if its members share
    both a gold cluster and a predicted cluster, a false positive if they share only a
    predicted cluster, and a false negative if they share only a gold cluster.
    """
    shared = Counter((gold[item], predicted[item]) for item in gold)
    purest: Counter[Any] = Counter()
    fullest: Counter[Any] = Counter()
    for (reference, target), size in shared.items():
        purest[target] = max(purest[target], size)
        fullest[reference] = max(fullest[reference], size)
    precision = purest.total() / len(gold)
    recall = fullest.total() / len(gold)

    def pairs(sizes: Counter[Any]) -> int:
        return sum(comb(size, 2) for size in sizes.values())

    tp = pairs(shared)
    pairwise = _rates(
        tp,
        pairs(Counter(predicted[item] for item in gold)) - tp,
        pairs(Counter(gold.values())) - tp,
    )
    return {
        "precision": precision,
        "recall": recall,
        "f1": _f1(precision, recall),
        "pairwise_precision": pairwise["precision"],
        "pairwise_recall": pairwise["recall"],
        "pairwise_f1": pairwise["f1"],
    }


def _f1(precision: float, recall: float) -> float:
    """Harmonic mean of precision and recall.

    Returns 0.0 when both are zero (avoiding division by zero).
    """
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)
