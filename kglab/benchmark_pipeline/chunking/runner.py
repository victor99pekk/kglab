"""Chunking benchmark — splits, entity preservation and optional boundary F1.

Each pipeline's own chunker is run on the gold texts. Two different questions are
answered, and they are never mixed:

* **Entity preservation** — did the splits keep the gold entities whole? This needs only
  entity names. It says nothing about whether the splits are in good places.
* **Boundary F1** — are the splits where the gold says they should be? This needs explicit
  gold offsets and is ``None`` without them.

Gold dataset format (JSONL)::

    {"text": "...", "chunks": [{"name": "EU", "type": "ORG"}, ...]}
    {"text": "...", "chunks": [], "boundaries": [67, 152]}
"""

from __future__ import annotations

import json
import re
import time
from bisect import bisect_left, bisect_right
from collections.abc import Sequence
from itertools import accumulate
from pathlib import Path
from typing import Any, TypeAlias

from kglab._shared import Document
from kglab.benchmark_pipeline._bundled import bundled_data_dir
from kglab.benchmark_pipeline.chunking._stage import (
    UnsupportedStageError,
    preprocess_method,
    required,
    stage_callable,
    unsupported,
)
from kglab.benchmark_pipeline.report import StageResult
from kglab.data import Data
from kglab.kg_eval.comparison import _rates
from kglab.pipelines import Pipeline
from kglab.pipelines.checkpoint import _name, extract
from kglab.preprocess.chunk import SemanticChunker, SentenceChunker, TextChunker
from kglab.preprocess.chunk.fixed import count_tokens

#: Default location for the gold chunking dataset when no ``dataset`` is passed —
#: the file bundled with the library (no cwd or repo-layout assumptions).
DEFAULT_CHUNKING_DATASET = str(bundled_data_dir() / "chunking_gold.jsonl")

#: Human-readable description of the gold dataset schema.
DATASET_FORMAT = """\
Each line of the gold JSONL is one object:
  "text"       — raw text to chunk.
  "chunks"     — gold entities that must stay intact within a single chunk,
                 as a list of {"name": str, "type": str}. Optional "start" and
                 "end" offsets select an exact occurrence.
  "boundaries" — optional. The offsets in "text" where a new chunk should start,
                 without 0. An empty list means that the text should not be split.
                 Records without this key are not used for boundary F1.
"""

#: Constructor options of each chunker, and the Baseline setting that provides them.
_BUDGET = {"target_tokens": "chunk_target_tokens", "overlap_tokens": "chunk_overlap_tokens"}
_OPTIONS: dict[str, dict[str, str]] = {
    "sentence": _BUDGET,
    "fixed": {"chunk_size": "chunk_target_tokens", "chunk_overlap": "chunk_overlap_tokens"},
    "semantic": _BUDGET
    | {"similarity_threshold": "chunk_semantic_threshold", "model_name": "chunk_semantic_model"},
}

#: The text of a chunk and its offsets in the gold text, or None if it cannot be located.
_Piece: TypeAlias = tuple[str, tuple[int, int] | None]


class ChunkingRunner:
    """Benchmark the chunker that each pipeline really runs.

    Primary metric: entity preservation, the fraction of gold entities that are whole in
    at least one chunk. It is ``None`` when nothing was split. Fewer splits make it
    easier to reach 1.0, so read it together with ``splits``.
    """

    def __init__(self, dataset: str | Path | None = None) -> None:
        self.dataset = Path(dataset) if dataset is not None else None

    @classmethod
    def help(cls) -> str:
        """Return a human-readable description of this benchmark.

        Use this to understand what the benchmark measures, the gold
        dataset format, and the metrics it produces — without reading
        the source code.

        Example::

            print(ChunkingRunner.help())
        """
        return (
            "Chunking Benchmark\n"
            "==================\n"
            "What it tests:\n"
            "  Whether the splits made by a pipeline's own chunker keep gold\n"
            "  entities whole, and whether they are at the gold boundaries if\n"
            "  the gold has any.\n\n"
            "Why it matters:\n"
            "  Chunk boundaries determine what context an entity extractor\n"
            "  sees. Poor chunking can split entities across chunks or\n"
            "  merge unrelated concepts, degrading KG quality.\n\n"
            f"Gold dataset format (JSONL):\n{DATASET_FORMAT}\n"
            "Primary metric:\n"
            "  Entity preservation — fraction of gold entities that are whole in\n"
            "  at least one chunk. None if nothing was split. It does not judge\n"
            "  where the splits are.\n"
            "Also reported:\n"
            "  splits, entities_scored, entities_unalignable, chunks_unalignable,\n"
            "  clean_split_rate (splits outside gold entities) and\n"
            "  token_budget_violations (chunks with more words than the budget).\n"
            "  boundary_precision, boundary_recall and boundary_f1 compare exact\n"
            "  offsets. They are None unless the gold has 'boundaries'.\n"
        )

    def run(
        self,
        pipelines: dict[str, Pipeline],
        *,
        max_records: int | None = None,
        max_tokens: int | None = None,
    ) -> StageResult:
        """Run chunking benchmark and return metrics per pipeline.

        Args:
            pipelines: ``{name: pipeline}``. A pipeline with a ``chunker(document)``
                callable has that callable run. See ``Benchmark`` for other pipelines.
            max_records: Cap the number of gold records scored to the
                first *N* (``None`` scores all of them).  Lets a demo use
                a slice of the bundled gold without creating custom data.
            max_tokens: Budget that every chunk is checked against, in
                whitespace-separated words. By default the pipeline's own token
                target is used. It is unknown for a ``chunker`` callable, and then
                ``token_budget_violations`` is ``None``.

        Returns:
            A ``StageResult`` with one entry per pipeline. ``status`` is ``scored``,
            ``no_splits``, ``no_entities``, ``unalignable`` or ``unsupported`` (with a
            ``reason``).
            Undefined rates are ``None``.
        """
        dataset = _resolve_dataset(self.dataset)
        gold = _load_gold(dataset)
        if max_records is not None:
            gold = gold[:max_records]

        results: dict[str, Any] = {}
        for name, pipeline in pipelines.items():
            try:
                results[name] = _benchmark_pipeline(pipeline, gold, max_tokens)
            except UnsupportedStageError as reason:
                results[name] = unsupported(reason)
        return StageResult(stage="chunking", results=results, dataset=dataset)


# ── Helpers ─────────────────────────────────────────────────────


def _resolve_dataset(dataset: Path | None) -> Path:
    """Resolve the gold dataset path, downloading it if missing.

    When ``dataset`` is ``None`` (the default), the gold bundled with the
    library is used; ``Data.download`` only fetches it if it is not present.
    """
    target = dataset if dataset is not None else Path(DEFAULT_CHUNKING_DATASET)
    Data.download("bench_chunking", path=str(target))
    return target


def _load_gold(path: Path) -> list[dict[str, Any]]:
    """Load gold chunking records from a JSONL file. See ``DATASET_FORMAT``.

    Raises:
        ValueError: If a record is malformed or the file has no records.
    """
    records: list[dict[str, Any]] = []
    with open(path, encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            if "text" not in record or "chunks" not in record:
                raise ValueError(f"{path}:{line_no} — record must have 'text' and 'chunks' keys")
            text, chunks = str(record["text"]), record["chunks"]
            if not isinstance(chunks, list):
                raise ValueError(f"{path}:{line_no} — 'chunks' must be a list")
            loaded: dict[str, Any] = {"text": text, "chunks": chunks}
            for entity in chunks:
                if not isinstance(entity, dict):
                    raise ValueError(f"{path}:{line_no} — every entity must be an object")
                if "start" in entity or "end" in entity:
                    start, end = entity.get("start"), entity.get("end")
                    if type(start) is not int or type(end) is not int:
                        raise ValueError(f"{path}:{line_no} — entity offsets must be integers")
                    if not 0 <= start < end <= len(text):
                        raise ValueError(f"{path}:{line_no} — entity offsets are outside the text")
            if "boundaries" in record:
                offsets = record["boundaries"]
                if not isinstance(offsets, list) or not all(
                    type(offset) is int and 0 < offset < len(text) for offset in offsets
                ):
                    raise ValueError(
                        f"{path}:{line_no} — 'boundaries' must be a list of offsets inside the text"
                    )
                loaded["boundaries"] = offsets
            records.append(loaded)
    if not records:
        raise ValueError(f"No gold records found in {path}")
    return records


def _benchmark_pipeline(
    pipeline: Pipeline, gold: list[dict[str, Any]], max_tokens: int | None
) -> dict[str, Any]:
    """Chunk the gold with the pipeline's own method and score the result."""
    chunker = stage_callable(pipeline, "chunker")
    options: dict[str, Any] = {}
    if chunker is not None:
        method, source = _name(chunker), "callable"
        t0 = time.perf_counter()
        predicted = _run_chunker(pipeline, chunker, gold)
    else:
        method, options, source = _chunk_config(pipeline)
        t0 = time.perf_counter()
        texts = _chunk_records(gold, method, options)
    elapsed_s = time.perf_counter() - t0
    if chunker is None:
        predicted = [
            _locate(record["text"], pieces) for record, pieces in zip(gold, texts, strict=True)
        ]

    target = options.get("target_tokens")
    return {
        **_score_all(gold, predicted, target if max_tokens is None else max_tokens),
        "method": method,
        "method_source": source,
        "runtime_seconds": round(elapsed_s, 4),
        "n_samples": len(gold),
        # A fixed chunker counts characters, not tokens.
        "target_tokens": target,
        "overlap_tokens": options.get("overlap_tokens"),
        "target_characters": options.get("chunk_size"),
        "overlap_characters": options.get("chunk_overlap"),
    }


def _run_chunker(pipeline: Any, chunker: Any, gold: list[dict[str, Any]]) -> list[list[_Piece]]:
    """Run a recipe's chunker with the same input checks as a real extraction."""
    extraction = extract(
        (Document(content=r["text"], doc_id=f"gold:{i}") for i, r in enumerate(gold)),
        transforms=getattr(pipeline, "transforms", ()),
        chunker=chunker,
        extractor=lambda document, chunk: ((), ()),
    )
    pieces: dict[str, list[_Piece]] = {doc.doc_id: [] for doc in extraction.documents}
    for chunk in extraction.chunks:
        pieces[chunk.doc_id].append((chunk.text, (chunk.start, chunk.end)))
    return list(pieces.values())


def _chunk_config(pipeline: Pipeline) -> tuple[str, dict[str, Any], str]:
    """Return the chunk method of a legacy pipeline, its options and how it is known."""
    method, source, settings = preprocess_method(pipeline, "chunk_method", "semantic")
    if method not in _OPTIONS:
        raise ValueError(f"Unknown chunk method '{method}'. Available: {', '.join(_OPTIONS)}")
    names = _OPTIONS[method]
    values = required(settings, method, list(names.values()))
    return method, dict(zip(names, values, strict=True)), source


def _chunk_records(
    gold: list[dict[str, Any]], method: str, options: dict[str, Any]
) -> list[list[str]]:
    """Chunk every gold text with one chunker, so that a model loads once per run."""
    classes = {"sentence": SentenceChunker, "fixed": TextChunker, "semantic": SemanticChunker}
    chunker = classes[method](**options)
    return [[c.content for c in chunker.chunk([Document(content=r["text"])])] for r in gold]


# ── Alignment ───────────────────────────────────────────────────


def _locate(text: str, pieces: Sequence[str]) -> list[_Piece]:
    """Find the offsets of chunks whose whitespace was changed by the chunker.

    Chunks are expected in order. Each one either follows the previous one or overlaps
    its end. A chunk with any other change to the text gets None.
    """
    words = [match.span() for match in re.finditer(r"\S+", text)]
    flat = " ".join(text[start:end] for start, end in words)
    origin: list[int] = []
    for start, end in words:
        origin.extend(range(start, end + 1))  # the last one stands for the joining space

    located: list[_Piece] = []
    previous, reach = -1, 0
    for piece in pieces:
        needle = " ".join(piece.split())
        if not needle:
            continue
        at = reach + flat.startswith(" ", reach)
        if not flat.startswith(needle, at):
            at = flat.find(needle, max(previous + 1, reach - len(needle) + 1))
        if at == -1:
            located.append((piece, None))
            continue
        previous, reach = at, at + len(needle)
        located.append((piece, (origin[at], origin[reach - 1] + 1)))
    return located


def _entity_spans(text: str, entities: list[dict[str, Any]]) -> list[tuple[int, int]]:
    """Locate the gold entities, taking repeated names in order. Others are left out."""
    spans: list[tuple[int, int]] = []
    after: dict[str, int] = {}
    for entity in entities:
        if "start" in entity:
            spans.append((entity["start"], entity["end"]))
            continue
        name = str(entity.get("name", "")).strip()
        span = _find_name(text, name, after.get(name, 0)) if name else None
        if span is not None:
            after[name] = span[1]
            spans.append(span)
    return spans


def _find_name(text: str, name: str, start: int) -> tuple[int, int] | None:
    """Find a whole name, or else a spelling with other case or whitespace."""
    at = text.find(name, start)
    while at != -1:
        end = at + len(name)
        inside_word = (name[0].isalnum() and text[at - 1 : at].isalnum()) or (
            name[-1].isalnum() and text[end : end + 1].isalnum()
        )
        if not inside_word:
            return at, end
        at = text.find(name, at + 1)
    pattern = re.compile(r"\s+".join(map(re.escape, name.split())), re.IGNORECASE)
    match = pattern.search(text, start)
    return match.span() if match else None


# ── Scoring ─────────────────────────────────────────────────────


def _split_offset(text: str, offset: int) -> int:
    """Name a split by the text after it, so that whitespace between chunks is ignored."""
    while offset < len(text) and text[offset].isspace():
        offset += 1
    return offset


def _score_all(
    gold: list[dict[str, Any]], predicted: list[list[_Piece]], budget: int | None = None
) -> dict[str, Any]:
    """Count splits, whole entities and boundary matches over all gold records.

    A split is a place inside the text where a chunk ends. A record with a chunk that
    cannot be located is not scored, since its splits are unknown. Its entities count as
    unalignable.
    """
    splits_total = inside_total = scored = intact = unalignable = 0
    chunks = chunks_unalignable = records_unalignable = 0
    boundary_records = tp = fp = fn = 0
    sizes: list[int] = []

    for record, pieces in zip(gold, predicted, strict=True):
        text = record["text"]
        sizes += [count_tokens(piece) for piece, _ in pieces]
        chunks += len(pieces)
        located = sorted(span for _, span in pieces if span is not None)
        if len(located) < len(pieces):
            chunks_unalignable += len(pieces) - len(located)
            records_unalignable += 1
            unalignable += len(record["chunks"])
            continue

        ends = {_split_offset(text, end) for _, end in located} - {len(text)}
        splits = sorted(ends)
        splits_total += len(splits)

        entities = _entity_spans(text, record["chunks"])
        unalignable += len(record["chunks"]) - len(entities)
        scored += len(entities)
        starts = [start for start, _ in located]
        reach = list(accumulate((end for _, end in located), max))
        inside: set[int] = set()
        for start, end in entities:
            chunk = bisect_right(starts, start) - 1
            intact += chunk >= 0 and reach[chunk] >= end
            inside.update(splits[bisect_right(splits, start) : bisect_left(splits, end)])
        inside_total += len(inside)

        if "boundaries" in record:
            expected = {_split_offset(text, offset) for offset in record["boundaries"]}
            boundary_records += 1
            tp += len(ends & expected)
            fp += len(ends - expected)
            fn += len(expected - ends)

    # Without a split, no entity was at risk. A chunker that drops text is still penalized.
    untested = not splits_total and intact == scored
    if records_unalignable == len(gold):
        status = "unalignable"
    elif untested:
        status = "no_splits"
    else:
        status = "scored" if scored else "no_entities"
    boundary = _rates(tp, fp, fn, "no_boundaries")
    return {
        "status": status,
        "chunks": chunks,
        "splits": splits_total,
        "entities_scored": scored,
        "entities_intact": intact,
        "entities_unalignable": unalignable,
        "chunks_unalignable": chunks_unalignable,
        "records_unalignable": records_unalignable,
        "entity_preservation": _rounded(intact / scored if scored and not untested else None),
        "clean_split_rate": _rounded(1 - inside_total / splits_total if splits_total else None),
        "splits_inside_entities": inside_total,
        "token_budget": budget,
        "token_budget_violations": None if budget is None else sum(n > budget for n in sizes),
        "longest_chunk_tokens": max(sizes, default=0),
        "boundary_status": boundary["status"] if boundary_records else "no_gold_offsets",
        "boundary_records": boundary_records,
        "boundary_precision": _rounded(boundary["precision"]),
        "boundary_recall": _rounded(boundary["recall"]),
        "boundary_f1": _rounded(boundary["f1"]),
    }


def _rounded(rate: float | None) -> float | None:
    return None if rate is None else round(rate, 4)
