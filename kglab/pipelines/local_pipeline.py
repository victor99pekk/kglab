"""Compose a local graph recipe from ordinary synchronous callables."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, replace
from functools import partial
from inspect import isasyncgenfunction, iscoroutinefunction, signature
from os import PathLike
from typing import Any, cast

from kglab._shared.records import Extraction, Mention, validate
from kglab._shared.run_manifest import redact
from kglab._shared.types import Document
from kglab.graph import Graph, _Store, combine_extractions, restore_manual
from kglab.kg_build.build.assemble import assemble
from kglab.kg_build.extract.local import rules
from kglab.kg_build.resolve.local import exact
from kglab.pipelines import checkpoint
from kglab.preprocess.local import sentences, whole

__all__ = ["Pipeline"]


def _check(stage: object, kind: str, *args: str, **kwargs: Any) -> None:
    if not callable(stage):
        raise TypeError(f"{kind} must be callable")
    method = stage.func if isinstance(stage, partial) else stage
    declared = getattr(method, "stage_kind", getattr(method, "kind", None))
    if method is sentences or method is whole:
        declared = "chunker"
    elif method is exact:
        declared = "resolver"
    elif method is rules:
        declared = "extractor"
    if declared is not None and declared != kind:
        raise TypeError(f"Expected a {kind}, got a declared {declared} stage")
    for callback in (stage, type(stage).__call__):
        if iscoroutinefunction(callback) or isasyncgenfunction(callback):
            raise TypeError(f"{kind} must be synchronous")
    try:
        parameters = signature(stage)
    except (ValueError, TypeError):
        return  # Some extension callables expose no signature.
    try:
        parameters.bind(*args, **kwargs)
    except TypeError as exc:
        raise TypeError(f"Expected {kind}({', '.join(args)}): {exc}") from exc


def _describe(stage: Callable) -> dict[str, Any]:
    method = stage.func if isinstance(stage, partial) else stage
    owner = getattr(method, "__self__", method)
    options = {}
    try:
        params = signature(method)
    except (TypeError, ValueError):
        pass
    else:
        options = {
            name: param.default
            for name, param in params.parameters.items()
            if param.default is not param.empty
        }
        if isinstance(stage, partial) and stage.args:
            options.update(params.bind_partial(*stage.args).arguments)
    declared = getattr(owner, "options", None)
    if isinstance(declared, Mapping):
        options.update(declared)
    if isinstance(stage, partial):
        options.update(stage.keywords)
    info = {"name": checkpoint._name(method), "options": options}
    key = getattr(stage, "cache_key", getattr(owner, "cache_key", None))
    if key is not None:
        info["cache_key"] = key
    return cast(dict[str, Any], redact(info))


@dataclass(frozen=True, slots=True)
class Pipeline:
    """An immutable recipe. Inputs, stores and results belong to a single call.

    Custom stages can declare a stage_kind of transform, chunker, extractor or
    resolver. Declare a stable upstream cache_key to support incremental builds
    and automatic checkpoint sharing.
    """

    transforms: tuple[checkpoint.Transform, ...] = ()
    chunker: checkpoint.Chunker = sentences
    extractor: checkpoint.Extractor = rules
    resolver: Callable[[tuple[Mention, ...]], Mapping[str, str]] = exact

    def __post_init__(self) -> None:
        if not isinstance(self.transforms, list | tuple):
            raise TypeError("transforms must be an ordered list or tuple of callables")
        object.__setattr__(self, "transforms", tuple(self.transforms))
        for transform in self.transforms:
            _check(transform, "transform", "document")
        _check(self.chunker, "chunker", "document")
        _check(self.extractor, "extractor", "document", "chunk")
        _check(self.resolver, "resolver", "mentions")

    @classmethod
    def local(cls) -> Pipeline:
        """Use sentence chunks, English extraction rules and exact resolution."""
        return cls()

    def replace(self, **changes: Any) -> Pipeline:
        """Return a new recipe, validating all stages before any documents are read."""
        return replace(self, **changes)

    def describe(self) -> dict[str, Any]:
        """Return the stage names and settings recorded in a comparison report."""
        return {
            "transforms": [_describe(stage) for stage in self.transforms],
            "chunker": _describe(self.chunker),
            "extractor": _describe(self.extractor),
            "resolver": _describe(self.resolver),
        }

    def preparation_key(self) -> str | None:
        """Identify the steps before resolution, or return None for an unkeyed stage."""
        return checkpoint.preparation_key(
            transforms=self.transforms, chunker=self.chunker, extractor=self.extractor
        )

    def extract(self, documents: Iterable[Document]) -> Extraction:
        """Prepare documents once for reuse with different resolvers."""
        return checkpoint.extract(
            documents, transforms=self.transforms, chunker=self.chunker, extractor=self.extractor
        )

    def from_extraction(self, extraction: Extraction) -> Graph:
        """Replay a validated extraction with this resolver, skipping preparation."""
        if not isinstance(extraction, Extraction):
            raise TypeError("Expected an Extraction")
        validate(extraction)
        return self._resolve(extraction)

    def _resolve(self, extraction: Extraction) -> Graph:
        return Graph(assemble(extraction, self.resolver(extraction.mentions)))

    def build(
        self, documents: Iterable[Document], *, store: str | PathLike[str] | _Store | None = None
    ) -> Graph:
        """Build a graph from an iterable of documents such as ``datasets.tiny().documents``.

        Pass a JSON path or a store such as ``SQLiteStore("graph.db")`` to save
        the result. Existing files are protected. Use ``add`` to extend a graph.
        """
        if store is not None and not isinstance(store, str | PathLike):
            _check(getattr(store, "save", None), "store.save", "snapshot", overwrite=False)
        graph = self._resolve(self.extract(documents))
        if store is not None:
            graph.save(store)
        return graph

    def add(self, graph: Graph, *, documents: Iterable[Document]) -> Graph:
        """Resolve the union of saved and new occurrences, keeping reviewed facts."""
        if not isinstance(graph, Graph):
            raise TypeError("Expected a Graph. Load a saved snapshot with Graph.load first")
        saved = graph.snapshot.extraction
        key = self.preparation_key()
        if key is None or saved.fingerprint is None:
            raise ValueError("Unknown preparation fingerprint. Declare stage cache keys or rebuild")
        if saved.fingerprint != key:
            raise ValueError("Incompatible preparation fingerprints. Rebuild with the same stages")
        combined = combine_extractions(saved, self.extract(documents))
        return restore_manual(graph, self._resolve(combined))
