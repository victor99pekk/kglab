"""Extraction benchmark — compare NER accuracy against gold entity annotations.

The entity method that each pipeline really runs extracts from the gold texts, and
span-level F1 is computed against gold entity spans. Each gold text is one chunk.

An ``extractor(document, chunk)`` callable reports exact offsets (``span_source`` is
``reported``). The legacy extractors return names without offsets, so each name is located
in the text, preferring a gold span (``located``). That favors them where a name occurs
more than once.

Gold dataset format (JSONL)::

    {"text": "...", "entities": [{"name": "IBM", "type": "ORG", "start": 0, "end": 3}]}
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from kglab._shared import Document
from kglab._shared.stage_config import ExtractionConfig
from kglab.benchmark_pipeline._bundled import bundled_data_dir
from kglab.benchmark_pipeline.chunking._stage import (
    UnsupportedStageError,
    runs_baseline,
    stage_callable,
    unsupported,
)
from kglab.benchmark_pipeline.report import StageResult
from kglab.data import Data
from kglab.kg_build.extract._base import Entity
from kglab.kg_build.extract.registry import create_entity_method, create_joint_method
from kglab.pipelines import Pipeline
from kglab.pipelines.checkpoint import _name, extract
from kglab.preprocess.local import whole

#: Default location of the CoNLL-2003-derived NER gold dataset — the file
#: bundled with the library (see also ``Data.download`` for other golds).
_DEFAULT_DATASET = str(bundled_data_dir() / "ner_gold.jsonl")

#: Gold-side label normalization — reconciles common label-name variants
#: (e.g. spaCy's OntoNotes ``"PERSON"`` vs CoNLL ``"PER"``) to a canonical
#: set before scoring. Defined once here, not per extractor: new extractors
#: need nothing; each gold's own label set decides what is scored.
NER_LABEL_ALIASES: dict[str, str] = {
    "PERSON": "PER",
    "GPE": "LOC",
    "LOC": "LOC",
    "NORP": "MISC",
    "ORG": "ORG",
    "FAC": "MISC",
    "PRODUCT": "MISC",
    "EVENT": "MISC",
    "WORK_OF_ART": "MISC",
    "LAW": "MISC",
    "LANGUAGE": "MISC",
}

#: Available extraction gold datasets — pick the one matching your extractor's
#: schema. Keys are ``Data.download`` names; prefer TEST splits for evaluation.
EXTRACTION_GOLDS: dict[str, dict[str, Any]] = {
    "bench_ner": {
        "description": "CoNLL-2003 NER — TRAIN split (in-library default; not a held-out evaluation).",
        "types": "PER / LOC / ORG / MISC",
        "fits": "extractors emitting PER/LOC/ORG/MISC (e.g. BERT-NER, Flair CoNLL)",
    },
    "bench_ner_test": {
        "description": "CoNLL-2003 NER — TEST split (held-out; what published numbers use).",
        "types": "PER / LOC / ORG / MISC",
        "fits": "extractors emitting PER/LOC/ORG/MISC",
    },
    "bench_ner_wikiann": {
        "description": "wikiann (English) NER — Wikipedia-derived, TEST split.",
        "types": "PER / ORG / LOC",
        "fits": "broad 3-type extractors; spaCy PERSON/GPE/LOC/ORG via aliases",
    },
    "bench_ner_fewnerd": {
        "description": "FewNERD NER — coarse fine-grained types, TEST split (gated on HF: accept license + set HF_TOKEN).",
        "types": "PER / ORG / LOC / ART / BUILDING / EVENT / PRODUCT / OTHER",
        "fits": "fine-grained extractors (coarse-level comparison)",
    },
}


class ExtractionRunner:
    """Benchmark entity extraction quality across pipeline instances.

    Compares extracted entity spans against gold annotations.
    Useful for evaluating different NER backends (spaCy, LLM-based, etc.).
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

            print(ExtractionRunner.help())
        """
        return (
            "Entity Extraction Benchmark\n"
            "============================\n"
            "What it tests:\n"
            "  Whether a pipeline correctly identifies entity spans\n"
            "  (name, type, position) in raw text. Compares extracted\n"
            "  entities against gold-standard annotations.\n\n"
            "Why it matters:\n"
            "  Entity extraction is the foundation of any KG. Missed\n"
            "  entities create gaps; spurious entities add noise.\n"
            "  Different backends (spaCy, LLM prompts, rule-based)\n"
            "  have different strengths and failure modes.\n\n"
            "Gold dataset format (JSONL):\n"
            '  {"text": "...", "entities": [{"name": "IBM", "type": "ORG", "start": 0, "end": 3}]}\n\n'
            "Primary metrics:\n"
            "  Span-level precision — how many extracted spans are correct.\n"
            "  Span-level recall — how many gold spans were found.\n"
            "  Span-level F1 — harmonic mean of precision and recall.\n"
            "  Entity-type accuracy — whether the entity type (PER/ORG/LOC/etc.) is correct.\n"
        )

    @classmethod
    def golds(cls) -> str:
        """List the available extraction gold datasets and which extractor each fits.

        Each entry is a ``Data.download`` key: fetch it with
        ``Data.download("<key>", path=...)`` and pass the path as ``dataset=``.
        Prefer the TEST-split golds for real evaluation — training-split golds
        are not held-out.
        """
        lines = [
            "Extraction gold datasets — pick the one matching your extractor:",
            "  fetch: Data.download('<key>', path=...)   then   Benchmark.Extraction(dataset=path)",
        ]
        for key, info in EXTRACTION_GOLDS.items():
            lines.append(f"\n  {key}")
            lines.append(f"    {info['description']}")
            lines.append(f"    types: {info['types']}")
            lines.append(f"    fits:  {info['fits']}")
        return "\n".join(lines)

    def run(
        self,
        pipelines: dict[str, Pipeline],
        *,
        max_records: int | None = None,
    ) -> StageResult:
        """Run extraction benchmark and return metrics per pipeline.

        Args:
            pipelines: ``{name: pipeline}``. A pipeline with an
                ``extractor(document, chunk)`` callable has that callable run. A
                pipeline that inherits both ``Baseline`` stages has its configured
                entity or joint method run, including paid model calls if it makes any.
            max_records: Cap the number of gold records scored to the
                first *N* (``None`` scores all of them).  The bundled
                CoNLL gold has ~14k records; capping keeps a demo fast
                while still scoring a slice of the bundled gold.

        Returns:
            A ``StageResult`` wrapping ``{pipeline_name: {precision, recall,
            f1, type_accuracy, runtime_seconds, entity_method, mode}}`` — one
            entry per pipeline, keyed by the name given in ``pipelines``. An
            unsupported pipeline has only ``status`` and ``reason``.
        """
        # Ensure the gold dataset is present (cached download if missing).
        Data.download("bench_ner", path=str(self.dataset))

        gold_records = _load_gold(self.dataset)
        if max_records is not None:
            gold_records = gold_records[:max_records]
        # The gold's own label set defines the schema — predictions whose
        # (aliased) label is not one of these are outside the gold and not scored.
        allowed_types = {g[2] for record in gold_records for g in _gold_spans(record)}
        results: dict[str, Any] = {}
        for name, pipeline in pipelines.items():
            try:
                results[name] = _benchmark_pipeline(pipeline, gold_records, allowed_types)
            except UnsupportedStageError as reason:
                results[name] = unsupported(reason)
        return StageResult(stage="extraction", results=results, dataset=self.dataset)


# ── Helpers ───────────────────────────────────────────────────


def _load_gold(path: Path) -> list[dict[str, Any]]:
    """Load gold NER records from a JSONL file.

    Each record is ``{"text": ..., "entities": [{"name", "type", "start", "end"}]}``.
    """
    records: list[dict[str, Any]] = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            records.append(json.loads(line))
    return records


def _legacy_method(pipeline: Any) -> tuple[str, str, Callable[[str], list[Entity]]]:
    """Return the mode, name and function of the entity method that ``Baseline`` would run."""
    if not (runs_baseline(pipeline, "build_kg") and runs_baseline(pipeline, "preprocess")):
        raise UnsupportedStageError(
            f"{type(pipeline).__name__} has no extractor callable and overrides build_kg() or "
            "preprocess(), which can both supply entities, so its method is unknown"
        )
    config = pipeline.extraction or ExtractionConfig.from_dict(pipeline._config.get("extraction"))
    if config.mode == "joint":
        joint = create_joint_method(
            config.joint_method, ontology=pipeline._load_ontology(), **config.options
        )
        return config.mode, config.joint_method, lambda text: joint.extract(text)[0]
    if config.mode != "composed":
        raise ValueError("extraction.mode must be one of: composed, joint")
    options = config.entity_options
    if options is None and config.entity_method == "spacy":
        options = {"model_name": "en_core_web_sm"}
    extractor = create_entity_method(config.entity_method, **(options or {}))
    return config.mode, config.entity_method, extractor.extract


def _gold_spans(record: dict[str, Any]) -> list[tuple[int, int, str, str]]:
    """Normalize a gold record's entities into ``(start, end, type, name)`` tuples."""
    spans: list[tuple[int, int, str, str]] = []
    for ent in record.get("entities", []):
        start = int(ent.get("start", -1))
        end = int(ent.get("end", -1))
        if start < 0 or end < start:
            continue
        spans.append((start, end, str(ent.get("type", "")), str(ent.get("name", ""))))
    return spans


def _occurrences(name: str, text: str) -> list[tuple[int, int]]:
    """Return every ``(start, end)`` occurrence of *name* in *text*."""
    occurrences: list[tuple[int, int]] = []
    start = 0
    while True:
        idx = text.find(name, start)
        if idx == -1:
            break
        occurrences.append((idx, idx + len(name)))
        start = idx + 1
    return occurrences


def _resolve_spans(
    entities: list[Entity],
    text: str,
    gold_spans: set[tuple[int, int]],
) -> list[tuple[int, int, str, str]]:
    """Resolve extracted entity names to ``(start, end, label, name)`` spans.

    Entity extractors return names, not offsets, so each name is located in
    the text. Occurrences that line up with a gold span are preferred; the
    first remaining unclaimed occurrence is used otherwise. Names that cannot
    be found in the text are skipped.
    """
    spans: list[tuple[int, int, str, str]] = []
    claimed: set[tuple[int, int]] = set()

    for entity in entities:
        name = entity.name
        if not name:
            continue
        occurrences = _occurrences(name, text)
        chosen: tuple[int, int] | None = None
        for occ in occurrences:
            if occ in gold_spans and occ not in claimed:
                chosen = occ
                break
        if chosen is None:
            for occ in occurrences:
                if occ not in claimed:
                    chosen = occ
                    break
        if chosen is None:
            continue
        claimed.add(chosen)
        spans.append((chosen[0], chosen[1], entity.label, name))

    return spans


def _count_record(
    gold: list[tuple[int, int, str, str]],
    predicted: list[tuple[int, int, str, str]],
    allowed_types: set[str],
    aliases: dict[str, str] | None = None,
) -> dict[str, int]:
    """Count TP/FP/FN/type matches for ONE record's gold and predicted spans.

    Only predictions whose label, or else its alias, is in the gold's label set are
    scored — labels outside it (noun-phrase ``CONCEPT``s, dates, ...) are
    neither true nor false positives. A span match counts as a true positive
    even when the type differs; only ``type_accuracy`` penalizes that.

    Spans are record-relative — the same ``(start, end)`` recurs across
    records (e.g. many articles start with "EU") — so matching happens per
    record; callers aggregate counts with ``_aggregate_metrics``.
    """
    aliases = aliases or {}
    gold_by_span = {(g[0], g[1]): g for g in gold}
    matched_gold: set[tuple[int, int]] = set()
    tp = 0
    type_correct = 0
    n_scored = 0

    for start, end, label, _text in predicted:
        mapped = label if label in allowed_types else aliases.get(label, label)
        if mapped not in allowed_types:
            continue
        n_scored += 1
        if (start, end) in gold_by_span and (start, end) not in matched_gold:
            tp += 1
            matched_gold.add((start, end))
            if mapped == gold_by_span[(start, end)][2]:
                type_correct += 1

    return {
        "tp": tp,
        "fp": n_scored - tp,
        "fn": len(gold) - len(matched_gold),
        "type_correct": type_correct,
        "n_predicted": len(predicted),
        "n_scored": n_scored,
        "n_dropped": len(predicted) - n_scored,
    }


def _aggregate_metrics(records: list[dict[str, int]]) -> dict[str, Any]:
    """Sum per-record counts into micro-averaged P/R/F1 + transparency keys."""
    tp = sum(r["tp"] for r in records)
    fp = sum(r["fp"] for r in records)
    fn = sum(r["fn"] for r in records)
    type_correct = sum(r["type_correct"] for r in records)
    n_predicted = sum(r["n_predicted"] for r in records)
    n_scored = sum(r["n_scored"] for r in records)

    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    type_accuracy = type_correct / tp if tp else 0.0

    return {
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "type_accuracy": round(type_accuracy, 4),
        "n_predicted": n_predicted,
        "n_scored": n_scored,
        "n_dropped": n_predicted - n_scored,
    }


def _span_metrics(
    gold: list[tuple[int, int, str, str]],
    predicted: list[tuple[int, int, str, str]],
    allowed_types: set[str] | None = None,
    aliases: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Metrics for a single record (convenience; used by tests)."""
    allowed = allowed_types or {g[2] for g in gold}
    return _aggregate_metrics([_count_record(gold, predicted, allowed, aliases)])


def _benchmark_pipeline(
    pipeline: Pipeline,
    gold_records: list[dict[str, Any]],
    allowed_types: set[str],
) -> dict[str, Any]:
    """Run one pipeline's entity extraction over the gold corpus and score it."""
    texts = [str(record.get("text", "")) for record in gold_records]
    gold = [_gold_spans(record) for record in gold_records]
    extractor = stage_callable(pipeline, "extractor")
    unlocated = 0
    if extractor is not None:
        mode, method, source = "callable", _name(extractor), "reported"
        t0 = time.perf_counter()
        predicted = _run_extractor(pipeline, extractor, texts)
        elapsed_s = time.perf_counter() - t0
    else:
        mode, method, find = _legacy_method(pipeline)
        source = "located"
        t0 = time.perf_counter()
        entities = [find(text) for text in texts]
        elapsed_s = time.perf_counter() - t0
        predicted = [
            _resolve_spans(found, text, {(g[0], g[1]) for g in spans})
            for found, text, spans in zip(entities, texts, gold, strict=True)
        ]
        unlocated = sum(map(len, entities)) - sum(map(len, predicted))

    return {
        "status": "scored",
        **_aggregate_metrics(
            [
                _count_record(spans, found, allowed_types, NER_LABEL_ALIASES)
                for spans, found in zip(gold, predicted, strict=True)
            ]
        ),
        "n_unalignable": unlocated,
        "span_source": source,
        "n_samples": len(gold_records),
        "runtime_seconds": round(elapsed_s, 4),
        "entity_method": method,
        "mode": mode,
    }


def _run_extractor(
    pipeline: Any, extractor: Any, texts: list[str]
) -> list[list[tuple[int, int, str, str]]]:
    """Run a recipe's extractor once per gold text and return its own offsets."""
    extraction = extract(
        (Document(content=text, doc_id=f"gold:{i}") for i, text in enumerate(texts)),
        transforms=getattr(pipeline, "transforms", ()),
        chunker=whole,
        extractor=extractor,
    )
    spans: dict[str, list[tuple[int, int, str, str]]] = {
        doc.doc_id: [] for doc in extraction.documents
    }
    for m in extraction.mentions:
        spans[m.doc_id].append((m.start, m.end, m.type, m.name))
    return list(spans.values())
