"""Offline storage for JSONL downloads and their provenance sidecars.

Everything here is local and uses only the standard library, so a cached
snapshot can be checked and reused without optional clients or a network.

A snapshot is two files: ``sample.jsonl`` and ``sample.jsonl.manifest``.
The manifest records the request, the resolved source and digests of both files.
"""

from __future__ import annotations

import hashlib
import json
import os
import uuid
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

MANIFEST_VERSION = 1


class SnapshotError(ValueError):
    """Raised when a local JSONL file or snapshot is damaged or does not match."""


def require_jsonl_path(path: str | Path) -> Path:
    """Return *path* as a ``Path``, rejecting anything but one ``.jsonl`` file."""
    raw = str(path)
    target = Path(path)
    if raw.endswith(("/", os.sep)) or target.is_dir() or target.suffix.lower() != ".jsonl":
        example = (target if not target.suffix or target.is_dir() else target.parent) / (
            "sample.jsonl"
        )
        raise ValueError(
            f"path must be one .jsonl file, got {raw!r}. For example: {str(example)!r}"
        )
    return target


def manifest_path(path: str | Path) -> Path:
    """Return the sidecar path for a snapshot data file."""
    target = Path(path)
    return target.with_name(f"{target.name}.manifest")


def encode_rows(rows: Iterable[dict[str, Any]]) -> bytes:
    """Encode rows as deterministic UTF-8 JSONL."""
    return "".join(
        json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows
    ).encode("utf-8")


def iter_rows(path: str | Path) -> Iterator[dict[str, Any]]:
    """Yield every JSON object in *path*, naming the line of the first damaged row."""
    with Path(path).open("rb") as handle:
        for number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except ValueError as exc:
                raise SnapshotError(f"invalid JSONL at {path}:{number}: {exc}") from exc
            if not isinstance(row, dict):
                raise SnapshotError(f"invalid JSONL at {path}:{number}: expected an object")
            yield row


def write_atomic(path: Path, data: bytes) -> None:
    """Replace *path* with *data*, leaving any previous file intact on failure."""
    temporary = _write_temporary(path, data)
    try:
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def publish(path: Path, rows: list[dict[str, Any]], manifest: dict[str, Any]) -> None:
    """Write and validate both snapshot files, then move them into place.

    The data file moves first. If the process dies between the two moves, the
    digest no longer matches and the next read is rejected.
    """
    sidecar = manifest_path(path)
    if sidecar.is_dir():
        raise SnapshotError(f"cannot write the manifest: {sidecar} is a directory")

    data = encode_rows(rows)
    complete = {
        **manifest,
        "schema_version": MANIFEST_VERSION,
        "page_ids": [row["page_id"] for row in rows],
        "digests": {"algorithm": "sha256", "data": hashlib.sha256(data).hexdigest()},
    }
    complete["digests"]["manifest"] = _manifest_digest(complete)
    encoded = json.dumps(complete, ensure_ascii=False, indent=2, sort_keys=True) + "\n"

    temporary: list[Path] = []
    try:
        temporary.append(_write_temporary(path, data))
        temporary.append(_write_temporary(sidecar, encoded.encode("utf-8")))
        _validate_files(temporary[0], temporary[1], manifest["request"])
        os.replace(temporary[0], path)
        os.replace(temporary[1], sidecar)
    finally:
        for item in temporary:
            item.unlink(missing_ok=True)


def validate(path: Path, request: dict[str, Any]) -> dict[str, Any]:
    """Check a whole local snapshot against *request* and return its manifest."""
    try:
        return _validate_files(path, manifest_path(path), request)
    except (SnapshotError, OSError) as exc:
        raise SnapshotError(
            f"cannot reuse snapshot {path}: {exc}. "
            "Choose another path, or pass force=True to replace it."
        ) from exc


def _validate_files(data_file: Path, sidecar: Path, request: dict[str, Any]) -> dict[str, Any]:
    if not data_file.is_file():
        raise SnapshotError("the data file is missing")
    if not sidecar.is_file():
        raise SnapshotError(f"the manifest {sidecar.name} is missing")

    try:
        manifest = json.loads(sidecar.read_bytes())
    except ValueError as exc:
        raise SnapshotError(f"the manifest is not valid JSON: {exc}") from exc
    if not isinstance(manifest, dict) or manifest.get("schema_version") != MANIFEST_VERSION:
        raise SnapshotError(f"the manifest is not schema version {MANIFEST_VERSION}")
    digests = manifest.get("digests")
    if not isinstance(digests, dict) or digests.get("manifest") != _manifest_digest(manifest):
        raise SnapshotError("the manifest does not match its digest")

    _check_request(manifest, request)

    rows = list(iter_rows(data_file))
    prefix = f"wikipedia:{request['language']}:"
    for number, row in enumerate(rows, start=1):
        text = row.get("text")
        if row.get("id") != f"{prefix}{row.get('page_id')}" or not isinstance(text, str):
            raise SnapshotError(f"record {number} does not have the expected id and text")
        if len(text) < request["min_chars"]:
            raise SnapshotError(f"record {number} is shorter than min_chars")
    page_ids = [row["page_id"] for row in rows]
    if len(set(page_ids)) != len(page_ids):
        raise SnapshotError("the data contains duplicate page IDs")
    if len(rows) != request["count"] or page_ids != manifest.get("page_ids"):
        raise SnapshotError("the records do not match the manifest page IDs and count")
    if hashlib.sha256(data_file.read_bytes()).hexdigest() != digests.get("data"):
        raise SnapshotError("the data file does not match its digest")
    return manifest


def _check_request(manifest: dict[str, Any], request: dict[str, Any]) -> None:
    cached = manifest["request"]
    different = [
        f"{key} is {cached.get(key)!r}, requested {value!r}"
        for key, value in request.items()
        if key != "revision" and cached.get(key) != value
    ]
    # An unpinned request accepts any recorded revision. A pinned one must match
    # either the name used for the download or the commit it resolved to.
    known = (None, cached["revision"], manifest["source"]["revision"])
    if request["revision"] not in known:
        different.append(
            f"revision is {manifest['source']['revision']!r}, requested {request['revision']!r}"
        )
    if different:
        raise SnapshotError("the request differs: " + "; ".join(different))


def _manifest_digest(manifest: dict[str, Any]) -> str:
    digests = {key: value for key, value in manifest["digests"].items() if key != "manifest"}
    body = json.dumps({**manifest, "digests": digests}, ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(body.encode("utf-8")).hexdigest()


def _write_temporary(path: Path, data: bytes) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with temporary.open("xb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
    return temporary
