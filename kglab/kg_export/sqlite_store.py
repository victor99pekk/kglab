"""Transactional storage for complete, validated snapshots (separate from SQLiteGraph)."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterator
from contextlib import closing, contextmanager
from dataclasses import asdict
from pathlib import Path
from typing import cast

from kglab._shared.records import (
    SCHEMA_VERSION,
    Snapshot,
    from_record,
    input_digest,
    unique_fields,
    validate,
)
from kglab.kg_export.snapshot import _atomic_output, _check_format

__all__ = ["SQLiteStore"]

_APPLICATION_ID = 0x4B474C42  # KGLB
# Only nested values (metadata, aliases and a fact's citations) need JSON.
_COLUMNS = {
    "kglab_snapshot": "id INTEGER PRIMARY KEY CHECK(id=1), fingerprint TEXT, input_digest TEXT",
    "documents": "doc_id TEXT PRIMARY KEY, content TEXT, source TEXT, language TEXT, metadata TEXT",
    "chunks": "id TEXT PRIMARY KEY, doc_id TEXT, start INTEGER, end INTEGER, text TEXT",
    "mentions": (
        "id TEXT PRIMARY KEY, doc_id TEXT, start INTEGER, end INTEGER, "
        "name TEXT, type TEXT, external_id TEXT"
    ),
    "candidates": (
        "subject TEXT, predicate TEXT, object TEXT, chunk_id TEXT, start INTEGER, end INTEGER, "
        "PRIMARY KEY(subject, predicate, object, chunk_id, start, end)"
    ),
    "membership": "mention_id TEXT PRIMARY KEY, entity_id TEXT",
    "entities": "id TEXT PRIMARY KEY, name TEXT, type TEXT, aliases TEXT",
    "facts": "subject TEXT, predicate TEXT, object TEXT, evidence TEXT, PRIMARY KEY(subject, predicate, object)",
}
_SCHEMA = {
    name: f"CREATE TABLE {name} ({columns}) WITHOUT ROWID" for name, columns in _COLUMNS.items()
}


@contextmanager
def _transaction(path: Path, *, write: bool) -> Iterator[sqlite3.Connection]:
    # Both modes require an existing file. New databases start in a private temporary file.
    mode = "rw" if write else "ro"
    uri = f"{path.absolute().as_uri()}?mode={mode}"
    try:
        with closing(sqlite3.connect(uri, uri=True)) as db, db:
            # SELECT does not implicitly begin a transaction. Pin the same snapshot
            # across schema checks and all subsequent queries, even in WAL mode.
            db.execute("BEGIN IMMEDIATE" if write else "BEGIN")
            yield db
    except sqlite3.DatabaseError as exc:
        if getattr(exc, "sqlite_errorcode", None) in (
            sqlite3.SQLITE_NOTADB,
            sqlite3.SQLITE_CORRUPT,
        ):
            raise ValueError(f"Invalid SQLite snapshot database: {path}") from exc
        raise


def _check_schema(db: sqlite3.Connection) -> tuple[str | None, str]:
    if db.execute("PRAGMA application_id").fetchone()[0] != _APPLICATION_ID:
        raise ValueError("Expected a KGLab SQLite snapshot database")
    version = db.execute("PRAGMA user_version").fetchone()[0]
    if version != SCHEMA_VERSION:
        raise ValueError(f"Unsupported SQLite snapshot schema version {version}")
    # Verify the owned tables before any DELETE. A trigger on one of them
    # could also change unrelated data during replacement.
    tables = {}
    for kind, table, sql in db.execute("SELECT type, tbl_name, sql FROM sqlite_master"):
        if kind == "trigger" and table.lower() in _SCHEMA:
            raise ValueError(f"Unexpected trigger on SQLite snapshot table {table}")
        if kind == "table":
            tables[table] = sql
    for table, ddl in _SCHEMA.items():
        if tables.get(table) != ddl:
            raise ValueError(f"Missing or incompatible SQLite snapshot table {table}")
    header = db.execute("SELECT fingerprint, input_digest FROM kglab_snapshot").fetchone()
    if header is None:
        raise ValueError("Missing SQLite snapshot header")
    return header[0], header[1]


def _write(db: sqlite3.Connection, snapshot: Snapshot) -> None:
    ext = snapshot.extraction
    db.execute(
        "INSERT INTO kglab_snapshot VALUES (1, ?, ?)",
        (ext.fingerprint, input_digest(ext.documents)),
    )
    db.executemany(
        "INSERT INTO documents VALUES (?, ?, ?, ?, ?)",
        (
            (d.doc_id, d.content, d.source, d.language, json.dumps(d.metadata))
            for d in ext.documents
        ),
    )
    db.executemany(
        "INSERT INTO chunks VALUES (?, ?, ?, ?, ?)",
        ((c.id, c.doc_id, c.start, c.end, c.text) for c in ext.chunks),
    )
    db.executemany(
        "INSERT INTO mentions VALUES (?, ?, ?, ?, ?, ?, ?)",
        ((m.id, m.doc_id, m.start, m.end, m.name, m.type, m.external_id) for m in ext.mentions),
    )
    db.executemany(
        "INSERT INTO candidates VALUES (?, ?, ?, ?, ?, ?)",
        ((c.subject, c.predicate, c.object, c.chunk_id, c.start, c.end) for c in ext.candidates),
    )
    db.executemany("INSERT INTO membership VALUES (?, ?)", snapshot.membership.items())
    db.executemany(
        "INSERT INTO entities VALUES (?, ?, ?, ?)",
        ((e.id, e.name, e.type, json.dumps(e.aliases)) for e in snapshot.entities),
    )
    db.executemany(
        "INSERT INTO facts VALUES (?, ?, ?, ?)",
        (
            (f.subject, f.predicate, f.object, json.dumps([asdict(e) for e in f.evidence]))
            for f in snapshot.facts
        ),
    )


def _read(db: sqlite3.Connection) -> dict:
    fingerprint, digest = _check_schema(db)
    db.row_factory = sqlite3.Row

    def rows(query: str, nested: str | None = None) -> list[dict]:
        result = []
        for row in db.execute(query):
            data = dict(row)
            if nested:
                try:
                    data[nested] = json.loads(data[nested], object_pairs_hook=unique_fields)
                except (TypeError, ValueError) as exc:
                    raise ValueError(f"Invalid SQLite snapshot JSON in {nested}") from exc
            result.append(data)
        return result

    return {
        "schema_version": SCHEMA_VERSION,
        "extraction": {
            "schema_version": SCHEMA_VERSION,
            "fingerprint": fingerprint,
            "input_digest": digest,
            "documents": rows("SELECT * FROM documents ORDER BY doc_id", "metadata"),
            "chunks": rows("SELECT * FROM chunks"),
            "mentions": rows("SELECT * FROM mentions"),
            "candidates": rows("SELECT * FROM candidates"),
        },
        "membership": dict(db.execute("SELECT mention_id, entity_id FROM membership")),
        "entities": rows("SELECT * FROM entities", "aliases"),
        "facts": rows("SELECT * FROM facts", "evidence"),
    }


class SQLiteStore:
    """Save one snapshot per path. Every operation opens and closes its own connection."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)

    def save(self, snapshot: Snapshot, *, overwrite: bool = False) -> Path:
        """Publish a new database or transactionally replace only KGLab's records."""
        if not isinstance(snapshot, Snapshot):
            raise TypeError("Expected a Snapshot")
        _check_format(self.path, ".db")
        validate(snapshot)
        if self.path.exists():
            if not overwrite:
                raise FileExistsError(
                    f"{self.path} already exists. Choose a new path or pass overwrite=True."
                )
            with _transaction(self.path, write=True) as db:
                _check_schema(db)
                for table in _SCHEMA:
                    db.execute(f"DELETE FROM {table}")
                _write(db, snapshot)
        else:
            with _atomic_output(self.path, False) as temp, _transaction(temp, write=True) as db:
                db.execute(f"PRAGMA application_id={_APPLICATION_ID}")
                db.execute(f"PRAGMA user_version={SCHEMA_VERSION}")
                for ddl in _SCHEMA.values():
                    db.execute(ddl)
                _write(db, snapshot)
        return self.path

    def load(self) -> Snapshot:
        """Read a consistent snapshot and apply the same validation as JSON loading."""
        if not self.path.exists():
            raise FileNotFoundError(self.path)
        with _transaction(self.path, write=False) as db:
            record = _read(db)
        return cast(Snapshot, from_record(Snapshot, record))
