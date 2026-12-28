"""Compare pipelines on the same documents, and show what each one changed.

Pass named pipelines and one dataset. The first pipeline is the control::

    report = compare({"base": base, "trial": trial}, dataset=datasets.tiny())
    print(report.summary())
    print(report.differences(limit=5))
    report.save("comparison.json")

A pipeline is any object with ``build(documents) -> Graph``. It receives a tuple of
documents and nothing else. Labels are used only to score the finished graphs. Every
graph goes through :func:`kglab.kg_eval.score` and is compared with the control by
:func:`kglab.kg_eval.differences`.

**Shared extraction.** A recipe can also have ``preparation_key()``, ``extract(documents)``
and ``from_extraction(extraction)``. Recipes with the same key, other than None, share one
extraction, and each then runs its own ``from_extraction``. All others run ``build``.

**Failures.** An error in one pipeline is recorded in its result and the others continue.
A graph that does not cover exactly the given documents is also a failure. If a shared
extraction fails, all recipes that need it fail, since it is not repeated.

**Results.** ``report.results[name]`` is plain JSON data:

* ``status``: ``"ok"`` or ``"failed"``, and ``error`` with its ``stage, type, message``.
* ``method``, ``settings`` from ``describe()`` if there is one, and ``preparation_key``.
* ``replayed``: whether the extraction came from another pipeline, named in
  ``shared_with``. ``skipped`` lists the stages that did not run.
* ``seconds``: the observed duration of each call that was made. Nothing is estimated.
* ``metrics``: the ``score`` result, or None after a failure. Its ``counts`` are the
  sample counts. Without labels the scored sections have the status ``no_labels``.
* ``differences``: the number of changes from the control and the settings that differ.

Two runs of deterministic pipelines give equal results except for ``seconds``. The graphs
themselves are in ``report.graphs`` and are written only if you save them.

**Known limitations.**

* Labels are treated as complete. A correct fact from an unlabeled document counts as an
  error, so compare on labeled documents only. ``more_documents`` is not used.
* Pipelines run once, one after another. ``seconds`` includes warm-up such as loading a
  model, which the first pipeline may pay for the others. A replayed time leaves out the
  extraction and must not be compared with a full build.
* A shared ``preparation_key`` is trusted. If a custom ``cache_key`` omits a setting that
  changes the output, two different methods share one extraction without an error.
* Seeds are recorded only if ``describe()`` or the dataset metadata contains them.
* Credentials are removed from settings, metadata and error messages by option name and by
  common text patterns. An unusual secret can be missed. Document IDs and cited passages
  are saved as they are.
* Older pipelines that read files and return a dictionary have no ``build(documents)``. Use
  ``compare_variants`` for those. It reports counts, not correctness.
"""

from __future__ import annotations

import math
import platform
import re
from collections import Counter
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field, fields, is_dataclass, replace
from pathlib import Path, PurePath
from time import perf_counter
from typing import Any

from kglab import __version__
from kglab._shared.identity import exact_digest
from kglab._shared.records import (
    SCHEMA_VERSION,
    Dataset,
    Extraction,
    Labels,
    Snapshot,
    input_digest,
    revision,
)
from kglab._shared.types import Document
from kglab.data.local import read_documents
from kglab.graph import Graph
from kglab.kg_eval import differences, score
from kglab.kg_export.snapshot import _write_json
from kglab.pipelines.checkpoint import _CREDENTIAL, _name

__all__ = ["ComparisonReport", "compare"]

REPORT_VERSION = 1

_PREPARATION = ("transforms", "chunker", "extractor")
_REDACTED = "<redacted>"
_SECRET_TEXT = (
    (re.compile(r"(?i)\b(bearer|basic)\s+[\w.~+/=-]{8,}"), rf"\1 {_REDACTED}"),
    (re.compile(r"(://[^/\s:@]*:)[^/\s@]+@"), rf"\1{_REDACTED}@"),
    (re.compile(r"\b(?:sk-|hf_|gh[opsu]_|AKIA)[\w-]{8,}"), _REDACTED),
    (
        re.compile(
            r"(?i)((?:api[_-]?key|token|password|passwd|secret|authorization)"
            r"[\"']?\s*[=:]\s*[\"']?)[^\s\"',;&<]+"
        ),
        rf"\1{_REDACTED}",
    ),
)


# ── Report ─────────────────────────────────────────────────────


@dataclass(frozen=True, eq=False)
class ComparisonReport:
    """Results by pipeline name, in the order given. See the module documentation."""

    control: str
    results: dict[str, dict[str, Any]]
    dataset: dict[str, Any]
    versions: dict[str, Any]
    graphs: dict[str, Graph] = field(repr=False)
    _differences: dict[str, list[dict[str, Any]]] = field(repr=False)

    def differences(self, limit: int | None = 5) -> list[dict[str, Any]]:
        """Return up to *limit* changes from the control for each pipeline, or all for None.

        Each record of :func:`kglab.kg_eval.differences`, with its source passages, also
        names the ``pipeline``, its ``method``, the ``control`` and the
        ``changed_settings``. The full number of changes is in
        ``results[name]["differences"]["total"]``. A pipeline that could not be compared
        has no records here, and the reason is in the same place.
        """
        if limit is not None and limit < 0:
            raise ValueError(f"limit must be None or at least 0, got {limit}")
        return [
            {
                "pipeline": name,
                "method": self.results[name]["method"],
                "control": self.control,
                "changed_settings": self.results[name]["differences"]["changed_settings"],
                **record,
            }
            for name, records in self._differences.items()
            for record in records[:limit]
        ]

    def summary(self) -> str:
        """Return a plain text table with failures, shared work and differences below it."""
        labels = self.dataset["labels"]
        lines = [
            f"{len(self.results)} pipeline(s) on {self.dataset['documents']} document(s). "
            f"Control: {self.control}",
            f"Labels: {labels['facts']} facts, {labels['occurrences']} occurrences"
            if labels
            else "No labels. These counts describe the graphs, not their correctness.",
            "",
            *_table(self.results),
            "",
        ]
        for name, result in self.results.items():
            error, changes = result["error"], result["differences"]
            if error:
                lines.append(
                    f"{name}: failed in {error['stage']}: {error['type']}: {error['message']}"
                )
            if result["replayed"]:
                lines.append(
                    f"{name}: used the extraction of {result['shared_with']}, so its time "
                    "excludes that work"
                )
            if changes["status"] == "compared":
                kinds = ", ".join(f"{n} {kind}" for kind, n in changes["kinds"].items())
                lines.append(
                    f"{name}: {changes['total']} difference(s) from {self.control}"
                    + (f" ({kinds})" if kinds else "")
                )
            elif changes["status"] == "unavailable":
                lines.append(f"{name}: not compared, {changes['reason']}")
        return "\n".join(lines).rstrip()

    __str__ = summary

    def to_dict(self) -> dict[str, Any]:
        """Return everything except the graphs as JSON data, with all differences."""
        return {
            "schema_version": REPORT_VERSION,
            "versions": self.versions,
            "dataset": self.dataset,
            "control": self.control,
            "results": self.results,
            "differences": self._differences,
        }

    def save(self, path: str | Path, *, overwrite: bool = False) -> Path:
        """Atomically write :meth:`to_dict` as JSON.

        Raises:
            FileExistsError: If *path* exists and *overwrite* is false.
        """
        return _write_json(self.to_dict(), Path(path), overwrite=overwrite)


def _table(results: Mapping[str, dict[str, Any]]) -> list[str]:
    rows = [["pipeline", "entities", "facts", "precision", "recall", "f1", "merges f1", "seconds"]]
    for name, result in results.items():
        metrics = result["metrics"]
        cells = ["-"] * 6
        if metrics:
            facts = metrics["facts"]
            rates = (facts["precision"], facts["recall"], facts["f1"], metrics["resolution"]["f1"])
            cells = [
                str(metrics["counts"]["entities"]),
                str(metrics["counts"]["facts"]),
                *("-" if rate is None else f"{rate:.3f}" for rate in rates),
            ]
        rows.append([name, *cells, f"{sum(result['seconds'].values()):.3f}"])
    widths = [max(map(len, column)) for column in zip(*rows, strict=True)]
    return [
        "  ".join([row[0].ljust(widths[0]), *map(str.rjust, row[1:], widths[1:])]) for row in rows
    ]


# ── Published data ─────────────────────────────────────────────


def _scrub(text: str) -> str:
    for pattern, replacement in _SECRET_TEXT:
        text = pattern.sub(replacement, text)
    return text


def _public(value: Any) -> Any:
    """Convert settings to JSON data without credentials, naming objects by type only."""
    if is_dataclass(value) and not isinstance(value, type):
        value = {f.name: getattr(value, f.name) for f in fields(value)}
    if isinstance(value, Mapping):
        return {
            str(key): _REDACTED
            if _CREDENTIAL.fullmatch(str(key).casefold().replace("-", "_"))
            else _public(item)
            for key, item in value.items()
        }
    if isinstance(value, list | tuple):
        return [_public(item) for item in value]
    if isinstance(value, set | frozenset):
        return sorted(map(_public, value), key=repr)
    if isinstance(value, str | PurePath):
        return _scrub(str(value))
    if isinstance(value, float):
        return value if math.isfinite(value) else str(value)
    if value is None or isinstance(value, bool | int):
        return value
    # A repr can contain option values.
    return _name(value)


def _error(stage: str, exc: Exception) -> dict[str, str]:
    return {"stage": stage, "type": type(exc).__name__, "message": _scrub(str(exc))}


# ── Inputs ─────────────────────────────────────────────────────


def _checked(pipelines: Mapping[str, Any]) -> dict[str, Any]:
    """Reject unusable arguments before any pipeline does expensive work."""
    if not isinstance(pipelines, Mapping):
        raise TypeError(f"pipelines must map names to pipelines, got {_name(type(pipelines))}")
    if not pipelines:
        raise ValueError("pipelines is empty. The first pipeline is the control")
    for name, pipeline in pipelines.items():
        if not isinstance(name, str) or not name.strip():
            raise ValueError(f"Pipeline names must be nonempty strings, got {name!r}")
        if isinstance(pipeline, type):
            raise TypeError(f"{name!r} is the class {pipeline.__name__}. Pass an instance")
        if not callable(getattr(pipeline, "build", None)):
            raise TypeError(
                f"{name!r} ({_name(type(pipeline))}) has no build(documents) method. Use "
                "compare_variants for registered pipelines that read files"
            )
    return dict(pipelines)


def _freeze(dataset: Dataset | Iterable[Document]) -> tuple[Dataset, dict[str, Document]]:
    """Read the input once. Return a private copy and its distinct documents by ID."""
    if isinstance(dataset, Dataset):
        if dataset.labels is not None and not isinstance(dataset.labels, Labels):
            raise TypeError(f"Expected Labels or None, got {_name(type(dataset.labels))}")
        documents: Iterable[Document] = dataset.documents
    elif isinstance(dataset, Iterable):
        documents = dataset
    else:
        raise TypeError(f"Expected a Dataset or Documents, got {_name(type(dataset))}")
    distinct = {doc.doc_id: doc for doc in read_documents(documents)}
    # Count and pass each document ID once, in first-seen order.
    batch = tuple(distinct.values())
    if isinstance(dataset, Dataset):
        return replace(dataset, documents=batch, more_documents=()), distinct
    return Dataset(batch), distinct


def _describe_dataset(dataset: Dataset) -> dict[str, Any]:
    labels = dataset.labels
    return {
        "documents": len(dataset.documents),
        "document_ids": [doc.doc_id for doc in dataset.documents],
        "input_digest": input_digest(dataset.documents),
        "metadata": _public(dataset.metadata),
        "labels": labels
        and {
            "facts": len(labels.facts),
            "occurrences": len(labels.clusters),
            "digest": exact_digest([labels.facts, labels.clusters]),
        },
    }


# ── Execution ──────────────────────────────────────────────────


@dataclass
class _Shared:
    """The one extraction for a preparation key, or the error it ended with."""

    owner: str
    extraction: Extraction | None = None
    error: dict[str, str] | None = None


def _preparation_key(pipeline: Any) -> str | None:
    declare = getattr(pipeline, "preparation_key", None)
    key = declare() if callable(declare) else None
    if key is not None and (not isinstance(key, str) or not key):
        raise TypeError(f"preparation_key() must return a string or None, got {_name(type(key))}")
    return key


def _can_replay(pipeline: Any) -> bool:
    return all(callable(getattr(pipeline, name, None)) for name in ("extract", "from_extraction"))


def _prepare(pipeline: Any) -> dict[str, Any]:
    """Start a result with what is known before running the pipeline."""
    result: dict[str, Any] = {
        "status": "ok",
        "error": None,
        "method": _name(type(pipeline)),
        "settings": None,
        "preparation_key": None,
        "replayed": False,
        "shared_with": None,
        "skipped": [],
        "seconds": {},
        "metrics": None,
    }
    stage = "describe"
    try:
        describe = getattr(pipeline, stage, None)
        if callable(describe):
            result["settings"] = _public(describe())
        stage = "preparation_key"
        result["preparation_key"] = _preparation_key(pipeline)
    except Exception as exc:
        result.update(status="failed", error=_error(stage, exc))
    return result


def _timed(seconds: dict[str, float], name: str, call: Callable[[Any], Any], argument: Any) -> Any:
    start = perf_counter()
    try:
        return call(argument)
    finally:
        seconds[name] = perf_counter() - start


def _check_corpus(graph: Any, expected: Mapping[str, Document]) -> Snapshot:
    """Return the snapshot of a graph that covers exactly the documents in the request."""
    if not isinstance(graph, Graph):
        raise TypeError(f"Expected a Graph, got {_name(type(graph))}")
    snapshot = graph.snapshot
    found = {doc.doc_id: doc for doc in snapshot.extraction.documents}

    def differs(old: Document, new: Document) -> bool:
        url = old.metadata.get("url")
        return (
            revision(old) != revision(new)
            or old.source != new.source
            or (url is not None and url != new.metadata.get("url"))
        )

    problems = {
        "missing": [key for key in expected if key not in found],
        "unexpected": [key for key in found if key not in expected],
        "with another text, source or URL": [
            key for key, doc in expected.items() if key in found and differs(doc, found[key])
        ],
    }
    listed = "; ".join(
        f"{len(keys)} {problem}, such as {keys[0]!r}" for problem, keys in problems.items() if keys
    )
    if listed:
        raise ValueError(f"The graph does not cover the documents of this comparison: {listed}")
    return snapshot


def _run(
    name: str,
    pipeline: Any,
    result: dict[str, Any],
    dataset: Dataset,
    expected: Mapping[str, Document],
    shared: _Shared | None,
) -> tuple[Graph, Snapshot] | None:
    """Fill in *result* and return the graph, or record the failure and return None."""

    def documents() -> tuple[Document, ...]:
        # Metadata is mutable, so a pipeline must not hand its edits to the next one.
        return tuple(replace(doc) for doc in dataset.documents)

    seconds = result["seconds"]
    stage = "build"
    try:
        if shared is None:
            graph = _timed(seconds, stage, pipeline.build, documents())
        else:
            stage = "extract"
            if shared.owner != name:
                result.update(shared_with=shared.owner, skipped=list(_PREPARATION))
                if shared.error is not None:
                    message = f"The extraction shared with {shared.owner!r} failed: "
                    error = {**shared.error, "message": message + shared.error["message"]}
                    result.update(status="failed", error=error)
                    return None
            else:
                try:
                    extraction = _timed(seconds, stage, pipeline.extract, documents())
                    if not isinstance(extraction, Extraction):
                        raise TypeError(f"Expected an Extraction, got {_name(type(extraction))}")
                    if extraction.fingerprint != result["preparation_key"]:
                        raise ValueError(
                            "The extraction does not have the fingerprint declared by "
                            "preparation_key(), so it cannot be shared"
                        )
                except Exception as exc:
                    shared.error = _error(stage, exc)
                    raise
                shared.extraction = extraction
            assert shared.extraction is not None
            result["replayed"] = shared.owner != name
            stage = "from_extraction"
            # Copying the record also detaches its documents.
            graph = _timed(seconds, stage, pipeline.from_extraction, replace(shared.extraction))
        stage = "corpus"
        snapshot = _check_corpus(graph, expected)
        stage = "score"
        result["metrics"] = score(snapshot, dataset.labels)
        return graph, snapshot
    except Exception as exc:
        result.update(status="failed", error=_error(stage, exc))
        return None


# ── Comparison ─────────────────────────────────────────────────


def _changed_settings(control: Any, other: Any) -> list[str] | None:
    """Name the top-level settings that differ, or None if either side is unknown."""
    if not isinstance(control, dict) or not isinstance(other, dict):
        return None
    missing = object()
    return [
        key
        for key in dict.fromkeys([*control, *other])
        if control.get(key, missing) != other.get(key, missing)
    ]


def compare(
    pipelines: Mapping[str, Any], *, dataset: Dataset | Iterable[Document]
) -> ComparisonReport:
    """Run each pipeline on the same documents and compare the graphs with the first one.

    Args:
        pipelines: Named pipelines. The first is the control.
        dataset: A ``Dataset``, or any iterable of documents, which has no labels. It is
            read once, so a generator works.

    Raises:
        TypeError: If a pipeline has no ``build(documents)`` or the dataset has another type.
        ValueError: If there are no pipelines, or the documents are empty or invalid.
            An error inside a pipeline is recorded in its result instead.
    """
    arms = _checked(pipelines)
    frozen, expected = _freeze(dataset)
    results = {name: _prepare(pipeline) for name, pipeline in arms.items()}

    keys = {
        name: result["preparation_key"]
        for name, result in results.items()
        if result["preparation_key"] and _can_replay(arms[name])
    }
    uses = Counter(keys.values())
    shared: dict[str, _Shared] = {}
    graphs: dict[str, Graph] = {}
    snapshots: dict[str, Snapshot] = {}
    for name, pipeline in arms.items():
        if results[name]["error"]:
            continue
        key = keys.get(name)
        group = None
        if key is not None and uses[key] > 1:
            group = shared.setdefault(key, _Shared(name))
        built = _run(name, pipeline, results[name], frozen, expected, group)
        if built is not None:
            graphs[name], snapshots[name] = built

    control = next(iter(arms))
    records: dict[str, list[dict[str, Any]]] = {}
    for name, result in results.items():
        outcome: dict[str, Any] = {
            "status": "control",
            "reason": None,
            "total": None,
            "kinds": {},
            "changed_settings": None,
        }
        if name != control:
            outcome["changed_settings"] = _changed_settings(
                results[control]["settings"], result["settings"]
            )
            failed = next((n for n in (control, name) if n not in snapshots), None)
            if failed is None:
                records[name] = differences(snapshots[control], snapshots[name])
                outcome.update(
                    status="compared",
                    total=len(records[name]),
                    kinds=dict(Counter(record["kind"] for record in records[name])),
                )
            else:
                outcome.update(status="unavailable", reason=f"{failed} failed")
        result["differences"] = outcome

    return ComparisonReport(
        control=control,
        results=results,
        dataset=_describe_dataset(frozen),
        versions={
            "kglab": __version__,
            "python": platform.python_version(),
            "record_schema": SCHEMA_VERSION,
        },
        graphs=graphs,
        _differences=records,
    )
