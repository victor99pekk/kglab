"""Public API for dataset download and enrichment.

.. code-block:: python

    from kglab.data import Data, RandomSampler

    Data.list()
    Data.download("wikipedia", path="data/wikipedia.jsonl", sampler=RandomSampler(count=100))
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from importlib import import_module
from pathlib import Path
from typing import Any, TypedDict

from kglab.data._snapshot import SnapshotError, iter_rows, require_jsonl_path

logger = logging.getLogger(__name__)


class DatasetEntry(TypedDict):
    description: str
    download: str
    enrich: str | None


class Data:
    """Download and enrich supported datasets for KGLab pipelines.

    All methods are static.  Supported datasets are registered in
    ``DATASET_REGISTRY`` — each entry maps a short name to a description,
    a download function, and an optional enrich function.

    Adding support for a new dataset means:

    1. Write a module under ``kglab.data/`` with a ``download_*``
       (and optionally ``enrich_*``) function.
    2. Add an entry to ``DATASET_REGISTRY`` in ``kglab.data.__init__``.
    """

    @staticmethod
    def list() -> list[dict[str, str]]:
        """Return all supported datasets with name and description.

        Returns:
            List of ``{"name": ..., "description": ...}`` dicts.
        """
        from kglab.data import DATASET_REGISTRY

        return [
            {"name": name, "description": info["description"]}
            for name, info in DATASET_REGISTRY.items()
        ]

    @staticmethod
    def info(name: str) -> dict[str, Any]:
        """Return metadata for a supported dataset.

        Args:
            name: Dataset short name (e.g., ``"wikipedia"``).

        Returns:
            Dict with ``name``, ``description``, ``has_enrich``, ``has_download``.
        """

        entry = _resolve(name)
        return {
            "name": name,
            "description": entry["description"],
            "has_download": entry.get("download") is not None,
            "has_enrich": entry.get("enrich") is not None,
        }

    @staticmethod
    def download(
        name: str,
        path: str | Path | None = None,
        force: bool = False,
        enrich: bool = False,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Download a supported dataset to one JSONL file.

        By default, skips download if the target already has records.  Every
        row must be valid JSON; a damaged file is rejected.  The cache does not
        record which arguments produced the file.  Set ``force=True`` to
        always re-download.

        Live enrichment (e.g., Wikipedia hyperlinks) sends one or more
        requests per record, so it only runs with ``enrich=True``.

        Args:
            name: Dataset short name (e.g., ``"wikipedia"``).
            path: One output ``.jsonl`` file, not a directory.  Defaults to
                ``data/{name}.jsonl``.
            force: If ``True``, re-download even if the file already has data.
            enrich: If ``True``, run the dataset's live enrichment step on
                records that do not have its fields yet.
            **kwargs: Passed to the dataset-specific download function
                      (e.g., ``sampler=RandomSampler(count=100)`` for
                      ``"wikipedia"``).  With ``enrich=True``, ``language``
                      is also forwarded to the enrichment step and ``delay``
                      is used only there.

        Returns:
            Dict with ``dataset``, ``path``, ``cached`` (``True`` if skipped),
            and ``downloaded`` (record count, 0 if cached).  With
            ``enrich=True`` it also has ``enriched``, the number of records
            enriched by this call.

        Raises:
            ValueError: If the dataset name is unknown, ``path`` is not one
                ``.jsonl`` file, the existing file is damaged, or ``enrich``
                is set for a dataset without an enrichment step.
        """

        entry = _resolve(name)
        enrich_path = entry["enrich"]
        if enrich and not enrich_path:
            raise ValueError(f"Dataset '{name}' does not support enrichment.")
        target = require_jsonl_path(path if path is not None else Path("data") / f"{name}.jsonl")
        enrich_kwargs: dict[str, Any] = {}
        if enrich:
            if "language" in kwargs:
                enrich_kwargs["language"] = kwargs["language"]
            if "delay" in kwargs:
                enrich_kwargs["delay"] = kwargs.pop("delay")
        result: dict[str, Any] = {"dataset": name, "path": str(target)}

        # Cache check: skip if file already has data (unless forced)
        if not force and _file_has_records(target):
            result["cached"] = True
            result["downloaded"] = 0
            logger.info(
                "Skipping download — %s already has data (use force=True to re-download)", target
            )
        else:
            download_fn = _import_fn(entry["download"])
            count = download_fn(path=target, **kwargs)
            result["downloaded"] = count
            result["cached"] = False

        if enrich and enrich_path:
            enrich_fn = _import_fn(enrich_path)
            result["enriched"] = enrich_fn(input_path=target, force=force, **enrich_kwargs)

        return result

    @staticmethod
    def enrich(
        name: str,
        input_path: str | Path,
        output_path: str | Path | None = None,
        force: bool = False,
        **kwargs: Any,
    ) -> int:
        """Enrich an already-downloaded dataset.

        By default, skips enrichment if records already contain the expected
        enrichment fields (e.g., ``links``).  Set ``force=True`` to always
        re-enrich.

        Args:
            name: Dataset short name (e.g., ``"wikipedia"``).
            input_path: Path to the existing JSONL file.
            output_path: Where to write enriched output (defaults to overwriting input).
            force: If ``True``, re-enrich even if records already have links.
            **kwargs: Passed to the dataset-specific enrich function.

        Returns:
            Number of records enriched (0 if cached).

        Raises:
            ValueError: If the dataset name is unknown or has no enrich step.
        """

        entry = _resolve(name)
        enrich_path = entry["enrich"]
        if not enrich_path:
            raise ValueError(f"Dataset '{name}' does not support enrichment.")
        enrich_fn = _import_fn(enrich_path)
        return enrich_fn(input_path=input_path, output_path=output_path, force=force, **kwargs)


def _resolve(name: str) -> DatasetEntry:
    """Look up a dataset in the registry."""
    from kglab.data import DATASET_REGISTRY

    try:
        return DATASET_REGISTRY[name]
    except KeyError:
        available = ", ".join(sorted(DATASET_REGISTRY))
        raise ValueError(f"Unknown dataset '{name}'. Available: {available}") from None


def _import_fn(import_path: str) -> Callable[..., int]:
    """Lazy-import a function from a ``"module.path:function_name"`` string."""
    module_name, function_name = import_path.split(":", maxsplit=1)
    module = import_module(module_name)
    fn: Callable[..., int] = getattr(module, function_name)
    if not callable(fn):
        raise TypeError(f"Dataset entry {import_path} must be callable")
    return fn


def _file_has_records(path: Path) -> bool:
    """Return whether *path* has records, after checking that every row is valid."""
    if not path.exists():
        return False
    try:
        return sum(1 for _ in iter_rows(path)) > 0
    except SnapshotError as exc:
        raise SnapshotError(f"{exc}. Pass force=True to download it again.") from exc
