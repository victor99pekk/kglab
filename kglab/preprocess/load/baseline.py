"""Baseline data loading from files and directories.

Exports: DataLoader
"""

from __future__ import annotations

import logging
from collections.abc import Iterator
from pathlib import Path

from kglab._shared import Document
from kglab.data.local import read_rows

logger = logging.getLogger(__name__)

_DEFAULT_FIELD_MAPPING: dict[str, str] = {
    "text": "text",
    "id": "id",
    "url": "url",
    "title": "title",
}


class DataLoader:
    """Loads text data from files and directories.

    Args:
        supported_formats: File extensions to scan for in directories.
        field_mapping: Map canonical field names to user-defined field names
            in the source data. Example: ``{"text": "body", "id": "doc_id"}``
            means source records use ``body`` and ``doc_id`` instead of
            ``text`` and ``id``. Unknown fields are passed through to
            ``Document.metadata`` unchanged.

    The document ID is the ``id`` field, then ``url``, then ``<path>#<index>``.
    A damaged row raises ``ValueError`` with its file and row. This loader accepts
    empty text and repeated IDs, and logs a warning when a repeated ID has different
    text. :func:`kglab.data.from_paths` rejects both.
    """

    def __init__(
        self,
        supported_formats: list[str] | None = None,
        field_mapping: dict[str, str] | None = None,
    ) -> None:
        self.supported = supported_formats or ["txt", "json", "csv", "jsonl"]
        self._mapping: dict[str, str] = {**_DEFAULT_FIELD_MAPPING, **(field_mapping or {})}

    def _field(self, name: str) -> str:
        """Return the user-facing field name for a canonical field."""
        return self._mapping.get(name, name)

    def load(self, paths: list[Path]) -> list[Document]:
        """Load documents from a list of file/directory paths."""
        documents = list(self.iter_documents(paths))
        logger.info(f"Loaded {len(documents)} documents from {len(paths)} path(s)")
        return documents

    def iter_documents(self, paths: list[Path]) -> Iterator[Document]:
        """Yield documents one at a time from file/directory paths.

        Unlike ``load()``, which accumulates all documents in a list,
        this method streams each document as it is read.  Use this for
        large datasets where materialising the full document list would
        exhaust memory.

        .. note::
           JSON files (``.json``) are still read entirely into memory
           because the format requires it.  Prefer JSONL (``.jsonl``)
           or CSV for true streaming.
        """
        first_text: dict[str, int] = {}
        for path in paths:
            for document in self._iter_path(path):
                text = hash(document.content)
                if first_text.setdefault(document.doc_id, text) != text:
                    logger.warning(
                        "Document ID %r in %s was already read with different text",
                        document.doc_id,
                        document.source,
                    )
                yield document

    def _iter_path(self, path: Path) -> Iterator[Document]:
        """Yield documents from one file, or from a directory in sorted order."""
        if path.is_dir():
            for ext in self.supported:
                for file_path in sorted(path.rglob(f"*.{ext}")):
                    yield from self._iter_file(file_path)
        else:
            yield from self._iter_file(path)

    def _iter_file(self, path: Path) -> Iterator[Document]:
        """Yield documents from a single file without accumulating."""
        suffix = path.suffix.lower()

        if suffix == ".txt":
            yield from self._load_txt(path)
        elif suffix in (".json", ".jsonl", ".csv"):
            for number, row in read_rows(path):
                yield self._make_doc(row, path, number - 1)
        else:
            logger.warning(f"Unsupported format: {suffix} — skipping {path}")

    def _load_txt(self, path: Path) -> list[Document]:
        text = path.read_text(encoding="utf-8")
        return [Document(content=text, source=str(path), doc_id=str(path))]

    def _load_json(self, path: Path) -> list[Document]:
        return [self._make_doc(row, path, number - 1) for number, row in read_rows(path)]

    def _make_doc(self, item: dict, path: Path, index: int) -> Document:
        """Build a Document from a parsed record using the field mapping."""
        text_key = self._field("text")
        id_key = self._field("id")
        url_key = self._field("url")

        content = str(item.get(text_key, item.get("content", "")))
        explicit = item.get(id_key)
        if explicit is None or explicit == "":
            explicit = item.get(url_key) or f"{path}#{index}"
        doc_id = str(explicit)

        # All fields except content source fields go into metadata
        skip_keys = {text_key, id_key, "content"}
        metadata: dict[str, object] = {}
        for k, v in item.items():
            if k not in skip_keys:
                metadata[k] = v
        metadata.setdefault("upload_date", "")

        # Ensure canonical keys exist in metadata for downstream consumers.
        # title and url are optional — auto-generate fallbacks when missing.
        title_key = self._field("title")
        metadata["title"] = item.get(title_key) or doc_id
        metadata["url"] = item.get(url_key) or f"kglab://{doc_id}"

        return Document(
            content=content,
            source=str(path),
            doc_id=doc_id,
            language=item.get("language", item.get("lang", "en")),
            metadata=metadata,
        )
