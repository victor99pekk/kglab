"""Local sources: the packaged tiny dataset, files, and any iterable of Documents.

Everything here is offline. A third-party source needs no registration. Yield
``Document`` objects and pass them to :func:`read_documents`::

    posts = (Document(content=p.body, source="forum", doc_id=f"posts:{p.id}") for p in feed)
    for document in read_documents(posts): ...

File rows use ``text`` (or ``content``), ``id``, ``url``, ``source`` and ``language``
(or ``lang``). Every other field is kept in ``Document.metadata``, and so is ``url``.
The document ID is the first available of:

1. ``id``
2. ``url``
3. ``file:<name>#<row>``, or ``file:<name>`` for a text file

``<name>`` is the file name, or the path below the directory that was passed in. It
does not depend on the working directory or machine, but moving a row changes its ID.
"""

from __future__ import annotations

import csv
import json
import os
from collections import Counter
from collections.abc import Iterable, Iterator
from dataclasses import replace
from importlib.resources import files
from pathlib import Path
from typing import Any

from kglab._shared.identity import exact_digest
from kglab._shared.records import (
    Dataset,
    Labels,
    make_mention,
    revision,
    source_key,
    unique_fields,
    validate_document,
)
from kglab._shared.text import matches_language
from kglab._shared.types import Document

_SUFFIXES = (".jsonl", ".json", ".csv", ".txt")


def read_documents(
    documents: Iterable[Document], *, languages: Iterable[str] | None = None
) -> Iterator[Document]:
    """Validate documents one at a time, reading *documents* only once.

    Yields independent copies in order. An identical record that repeats an ID is
    a replay and is skipped. Equal text under different IDs is kept.

    Args:
        documents: Any iterable, including a generator.
        languages: Accepted tags, including regional variants of each code. ``None`` accepts every language.

    Raises:
        TypeError: If an item is not a ``Document``.
        ValueError: If a record is malformed, has an unsupported language or changes
            an ID that was already read, or if there are no documents at all.
    """
    if isinstance(documents, Dataset):
        raise TypeError(
            "Pass dataset.documents to the pipeline. Use the full Dataset for benchmark.compare."
        )
    if isinstance(documents, Document):
        raise TypeError("Expected an iterable of documents. Pass a single Document as [document].")
    if isinstance(documents, str | os.PathLike):
        raise TypeError(
            f"document 1: expected a Document, got {type(documents).__name__}. "
            "For files use datasets.from_paths(path).documents."
        )
    items = ((f"document {number}", item) for number, item in enumerate(documents, start=1))
    return _read(items, languages, "no documents to read. A generator can be read only once")


def from_paths(
    paths: str | os.PathLike[str] | Iterable[str | os.PathLike[str]],
    *,
    languages: Iterable[str] | None = ("en",),
) -> Dataset:
    """Read ``.jsonl``, ``.json``, ``.csv`` and ``.txt`` files into a Dataset.

    Directories are searched recursively in sorted order, and each file is read once.
    See the module documentation for field names and fallback IDs. ``source`` falls
    back to the URL and then to the document ID, so a record stays equal when its
    file moves. The paths are kept in ``metadata["machine_path"]``.

    For a two-batch JSON object with ``documents`` and ``more_documents`` lists,
    file-based experiments read only the initial ``documents`` batch. Use
    ``tiny()`` to get the packaged example's second batch and labels.

    Known limitation: a row without an ``id`` or ``url`` gets its ID from the file name
    and row number. Inserting, removing or reordering rows therefore changes the IDs of
    later rows, and renaming the file changes all of them. Files with the same name read
    in separate calls also share these IDs. Give every row an explicit ``id`` if the
    file will change or its graph will be extended later.

    Args:
        paths: Files or directories.
        languages: Accepted tags, including regional variants of each code. Pass ``("vi",)`` for Vietnamese input, or
            ``None`` to accept every language. A row without a language is ``"en"``.

    Raises:
        FileNotFoundError: If a path does not exist.
        ValueError: If nothing was selected, or a row is malformed. The message names
            the file and row.
    """
    selected = _files(paths)
    names = [str(path) for path, _ in selected]
    documents = tuple(_read(_file_documents(selected), languages, f"no records in {names}"))
    return Dataset(documents, metadata={"name": "local", "machine_path": names})


def tiny() -> Dataset:
    """Return the packaged two-document dataset with labels and two later documents."""
    fixtures = files("kglab.data") / "fixtures"
    rows = json.loads((fixtures / "tiny.json").read_text(encoding="utf-8"))
    gold = json.loads((fixtures / "tiny_labels.json").read_text(encoding="utf-8"))
    documents, more = (
        tuple(_document(row, f"tiny.json {key}", None) for row in rows[key])
        for key in ("documents", "more_documents")
    )
    by_id = {document.doc_id: document for document in documents}
    clusters = {
        make_mention(by_id[m["doc_id"]], m["start"], m["end"], m["type"]).id: m["key"]
        for m in gold["mentions"]
    }
    return Dataset(
        documents,
        labels=Labels(facts=tuple(gold["facts"]), clusters=clusters),
        more_documents=more,
        metadata={"name": "tiny"},
    )


def read_rows(path: Path) -> Iterator[tuple[int, dict[str, Any]]]:
    """Yield numbered objects from a JSONL, JSON or CSV file.

    JSONL rows have their physical line number. JSON items and CSV records are
    counted from 1, without the CSV header.
    """
    suffix = path.suffix.lower()
    if suffix == ".jsonl":
        with path.open("rb") as handle:
            for number, line in enumerate(handle, start=1):
                if line.strip():
                    yield number, _object(line, f"{path}:{number}")
    elif suffix == ".json":
        data = _parse(path.read_bytes(), str(path))
        if isinstance(data, dict) and data.keys() == {"documents", "more_documents"}:
            for field in ("documents", "more_documents"):
                if not isinstance(data[field], list):
                    raise ValueError(f"{path}: {field} must be a list of documents")
            data = data["documents"]
        for number, item in enumerate(data if isinstance(data, list) else [data], start=1):
            yield number, _object(item, f"{path}:{number}")
    elif suffix == ".csv":
        yield from _csv_rows(path)
    else:
        raise ValueError(f"{path}: not a JSONL, JSON or CSV file")


def _csv_rows(path: Path) -> Iterator[tuple[int, dict[str, Any]]]:
    number = 0
    try:
        with path.open(encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle, strict=True)
            fields = reader.fieldnames or []
            if len(fields) != len(set(fields)):
                number = 1
                raise ValueError("Duplicate CSV column")
            for number, row in enumerate(reader, start=1):
                if None in row or None in row.values():
                    raise ValueError("the number of cells does not match the header")
                yield number, row
    except (csv.Error, UnicodeDecodeError) as exc:
        raise ValueError(f"{path}:{number + 1}: invalid CSV: {exc}") from exc
    except ValueError as exc:
        raise ValueError(f"{path}:{number}: {exc}") from exc


def _parse(data: bytes, where: str) -> Any:
    try:
        return json.loads(data.decode("utf-8-sig"), object_pairs_hook=unique_fields)
    except ValueError as exc:
        raise ValueError(f"{where}: invalid JSON: {exc}") from exc


def _object(value: Any, where: str) -> dict[str, Any]:
    if isinstance(value, bytes):
        value = _parse(value, where)
    if not isinstance(value, dict):
        raise ValueError(f"{where}: expected an object, got {type(value).__name__}")
    return value


def _files(paths: Any) -> list[tuple[Path, str | None]]:
    """Return each selected file with its portable name, or None if that is ambiguous."""
    if isinstance(paths, str | os.PathLike):
        paths = (paths,)
    found: dict[Path, tuple[Path, str]] = {}
    for path in map(Path, paths):
        if path.is_dir():
            members = sorted(
                p for p in path.rglob("*") if p.is_file() and p.suffix.lower() in _SUFFIXES
            )
            if not members:
                raise ValueError(f"no {', '.join(_SUFFIXES)} files in {path}")
        elif not path.exists():
            raise FileNotFoundError(f"no such file or directory: {path}")
        elif path.suffix.lower() not in _SUFFIXES:
            raise ValueError(f"{path}: unsupported format. Use {', '.join(_SUFFIXES)}")
        else:
            members = [path]
        base = path if path.is_dir() else path.parent
        for member in members:
            found.setdefault(member.resolve(), (member, member.relative_to(base).as_posix()))
    if not found:
        raise ValueError("no paths were given")
    counts = Counter(name for _, name in found.values())
    return [(path, name if counts[name] == 1 else None) for path, name in found.values()]


def _file_documents(selected: list[tuple[Path, str | None]]) -> Iterator[tuple[str, Document]]:
    for path, name in selected:
        if path.suffix.lower() == ".txt":
            where = str(path)
            try:
                # Decoding bytes keeps the original line endings.
                row = {"text": path.read_bytes().decode("utf-8-sig")}
            except UnicodeDecodeError as exc:
                raise ValueError(f"{where}: invalid text: {exc}") from exc
            yield where, _document(row, where, name and f"file:{name}")
        else:
            for number, row in read_rows(path):
                where = f"{path}:{number}"
                yield where, _document(row, where, name and f"file:{name}#{number}")


def _document(row: dict[str, Any], where: str, fallback: str | None) -> Document:
    """Build a Document from one row, keeping unused fields as metadata."""
    row = dict(row)
    text = row.pop("text") if "text" in row else row.pop("content", None)
    if not isinstance(text, str):
        raise ValueError(f"{where}: 'text' must be a string, got {type(text).__name__}")
    doc_id = row.pop("id", None)
    if type(doc_id) is int:
        doc_id = str(doc_id)
    url = row.get("url")
    for name, value in (("id", doc_id), ("url", url)):
        if value is not None and not isinstance(value, str):
            raise ValueError(f"{where}: {name!r} must be a string, got {type(value).__name__}")
    for field in ("source", "language", "lang"):
        if row.get(field) is not None and not isinstance(row[field], str):
            raise ValueError(f"{where}: Invalid document field {field!r}, expected a string")
    url = url if url and url.strip() else None
    doc_id = doc_id if doc_id and doc_id.strip() else url or fallback
    if doc_id is None:
        raise ValueError(
            f"{where}: this record has no 'id' or 'url', and another selected file has the "
            "same name. Add explicit IDs, or pass the common parent directory"
        )
    return Document(
        content=text,
        source=row.pop("source", None) or url or doc_id,
        doc_id=doc_id,
        language=row.pop("language", None) or row.pop("lang", None) or "en",
        metadata=row,
    )


def _read(
    items: Iterable[tuple[str, Document]], languages: Iterable[str] | None, empty: str
) -> Iterator[Document]:
    """Yield validated copies of located documents, with one record for each ID."""
    if languages is not None:
        languages = {languages} if isinstance(languages, str) else set(languages)
    seen: dict[str, tuple[str, str, str]] = {}
    for where, item in items:
        if not isinstance(item, Document):
            raise TypeError(f"{where}: expected a Document, got {type(item).__name__}")
        document = replace(item)
        try:
            validate_document(document)
            if not document.content.strip():
                raise ValueError(f"document {document.doc_id!r} has no text")
            if not document.language.strip():
                raise ValueError(f"document {document.doc_id!r} has no language")
            if languages is not None and not any(
                matches_language(document.language, code) for code in languages
            ):
                raise ValueError(
                    f"document {document.doc_id!r} has unsupported language "
                    f"{document.language!r}. Accepted: {sorted(languages)}"
                )
            text = revision(document)
            record = exact_digest(source_key(document))
        except ValueError as exc:
            raise ValueError(f"{where}: {exc}") from exc
        if document.doc_id not in seen:
            seen[document.doc_id] = (where, text, record)
            yield document
            continue
        first, first_text, first_record = seen[document.doc_id]
        if record != first_record:
            changed = "text" if text != first_text else "source, language or metadata"
            raise ValueError(
                f"{where}: document {document.doc_id!r} has different {changed} than at {first}"
            )
    if not seen:
        raise ValueError(empty)
