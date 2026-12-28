"""SQLite persistence checks at the same snapshot boundary as JSON."""

import sqlite3
import subprocess
import sys
from contextlib import closing
from dataclasses import replace

import pytest

from kglab._shared.records import (
    Candidate,
    Evidence,
    Extraction,
    make_chunk,
    make_mention,
    to_record,
)
from kglab._shared.types import Document
from kglab.kg_build.build.assemble import assemble
from kglab.kg_build.resolve.local import exact
from kglab.kg_export import sqlite_store
from kglab.kg_export.snapshot import save_json
from kglab.kg_export.sqlite_store import SQLiteStore


def _snapshot(*ids):
    documents, chunks, mentions, candidates = [], [], [], []
    for doc_id in ids:
        doc = Document(
            "🌱 Hà sáng lập Acme.",
            "https://example.test/" + doc_id,
            doc_id,
            "vi",
            {"tags": ["Hà Nội", None], "timestamp": 47},
        )
        documents.append(doc)
        chunk = make_chunk(doc, 0, len(doc.content))
        chunks.append(chunk)
        person = make_mention(doc, 2, 4, "PERSON", "staff:Hà")
        org = make_mention(doc, 14, 18, "ORG")
        mentions.extend((person, org))
        for predicate in ("founded", "works_at"):
            candidates.append(Candidate(person.id, predicate, org.id, chunk.id, 2, chunk.end))
    ext = Extraction(tuple(documents), tuple(chunks), tuple(mentions), tuple(candidates), "fixture")
    snapshot = assemble(ext, exact(ext.mentions))
    founded, works = snapshot.facts
    reviewed = replace(founded, evidence=(*founded.evidence, Evidence("người duyệt")))
    return replace(snapshot, facts=(reviewed, works))


def test_json_parity_in_another_process_and_keyed_rows(tmp_path):
    snapshot = _snapshot("a", "A")
    snapshot = replace(
        snapshot,
        entities=tuple(
            replace(e, aliases=("HÀ",)) if e.type == "PERSON" else e for e in snapshot.entities
        ),
    )
    path = tmp_path / "thư mục" / "dữ liệu?#%.db"
    store = SQLiteStore(str(path))
    assert store.save(snapshot) == path
    json_path = save_json(snapshot, tmp_path / "graph.json")
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
from kglab._shared.records import to_record
from kglab.kg_export.snapshot import load_json
from kglab.kg_export.sqlite_store import SQLiteStore
assert to_record(SQLiteStore(sys.argv[1]).load()) == to_record(load_json(sys.argv[2]))
""",
            path,
            json_path,
        ],
        check=True,
        cwd=tmp_path,
    )
    restored = store.load()
    assert to_record(restored) == to_record(snapshot)
    first, second = restored.facts
    assert {first.predicate, second.predicate} == {"founded", "works_at"}
    assert first.evidence[-1] == Evidence("người duyệt")
    ev = second.evidence[0]
    assert restored.extraction.documents[0].content[ev.start : ev.end] == "Hà sáng lập Acme."
    with closing(sqlite3.connect(path)) as db:
        assert dict(db.execute("SELECT * FROM membership")) == snapshot.membership
        assert db.execute("SELECT count(*) FROM candidates").fetchone() == (4,)
        assert db.execute(
            "SELECT predicate FROM facts WHERE subject=? AND object=? ORDER BY predicate",
            (first.subject, first.object),
        ).fetchall() == [("founded",), ("works_at",)]


def test_replace_after_append_retry_and_shrink_preserves_unrelated_table(tmp_path):
    path = tmp_path / "graph.db"
    first, expanded = _snapshot("A"), _snapshot("A", "D")
    store = SQLiteStore(path)
    store.save(first)
    with closing(sqlite3.connect(path)) as other, other:
        other.execute("CREATE TABLE notes AS SELECT 'keep me' AS note")
        with pytest.raises(FileExistsError):
            store.save(expanded)
        assert store.load() == first
        for expected in (expanded, expanded, first):
            store.save(expected, overwrite=True)
            assert SQLiteStore(path).load() == expected
            assert other.execute("SELECT note FROM notes").fetchone() == ("keep me",)
            assert other.execute("SELECT count(*) FROM mentions").fetchone()[0] == len(
                expected.membership
            )


def test_read_stays_consistent_during_concurrent_replacement(tmp_path, monkeypatch):
    path = tmp_path / "graph.db"
    first, expanded = _snapshot("A"), _snapshot("A", "D")
    store = SQLiteStore(path)
    store.save(first)
    with closing(sqlite3.connect(path)) as db:
        db.execute("PRAGMA journal_mode=WAL")
    check = sqlite_store._check_schema

    def replace_after_header(db):
        header = check(db)
        monkeypatch.setattr(sqlite_store, "_check_schema", check)
        SQLiteStore(path).save(expanded, overwrite=True)
        return header

    monkeypatch.setattr(sqlite_store, "_check_schema", replace_after_header)
    assert store.load() == first
    assert store.load() == expanded


def test_mid_write_rollback_and_retry(tmp_path, monkeypatch):
    path = tmp_path / "graph.db"
    store = SQLiteStore(path)
    first, expanded = _snapshot("A"), _snapshot("A", "D")
    store.save(first)
    connect = sqlite3.connect

    class Interrupted(sqlite3.Connection):
        def executemany(self, sql, parameters):
            result = super().executemany(sql, parameters)
            if "INSERT INTO mentions" in sql:
                assert self.execute("SELECT count(*) FROM mentions").fetchone() == (4,)
                raise sqlite3.DatabaseError("interrupted during replacement")
            return result

    with monkeypatch.context() as patch:
        patch.setattr(sqlite3, "connect", lambda *a, **kw: connect(*a, **kw, factory=Interrupted))
        with pytest.raises(sqlite3.DatabaseError, match="interrupted"):
            store.save(expanded, overwrite=True)
        with pytest.raises(sqlite3.DatabaseError, match="interrupted"):
            SQLiteStore(tmp_path / "new.db").save(expanded)
    assert list(tmp_path.iterdir()) == [path]
    assert store.load() == first
    store.save(expanded, overwrite=True)
    assert store.load() == expanded


def test_empty_snapshot_and_absent_fingerprint(tmp_path):
    store = SQLiteStore(tmp_path / "empty.db")
    snapshot = assemble(Extraction((), (), (), (), None), {})
    store.save(snapshot)
    assert store.load() == snapshot


def test_missing_and_invalid_records(tmp_path):
    path = tmp_path / "graph.db"
    store = SQLiteStore(path)
    with pytest.raises(FileNotFoundError):
        store.load()
    assert not path.exists()
    snapshot = _snapshot("A")
    invalid = replace(snapshot, membership={})
    with pytest.raises(ValueError, match="Membership"):
        store.save(invalid)
    assert not path.exists()
    store.save(snapshot)
    with pytest.raises(ValueError, match="Membership"):
        store.save(invalid, overwrite=True)
    assert store.load() == snapshot


@pytest.mark.parametrize(
    ("change", "error"),
    [
        ("UPDATE membership SET entity_id='missing'", "membership target"),
        ("UPDATE documents SET source='changed'", "digest mismatch"),
        ("UPDATE facts SET evidence=NULL", "JSON in evidence"),
    ],
)
def test_validate_on_load(tmp_path, change, error):
    path = tmp_path / "graph.db"
    store = SQLiteStore(path)
    store.save(_snapshot("A"))
    with closing(sqlite3.connect(path)) as db, db:
        db.execute(change)
    with pytest.raises(ValueError, match=error):
        store.load()


@pytest.mark.parametrize(
    ("damage", "error"),
    [
        ("PRAGMA user_version=999", "schema version 999"),
        ("ALTER TABLE facts ADD COLUMN extra TEXT", "table facts"),
        ("CREATE TRIGGER t AFTER DELETE ON FACTS BEGIN DELETE FROM notes; END", "trigger"),
    ],
)
def test_refuse_incompatible_schema_even_on_overwrite(tmp_path, damage, error):
    path = tmp_path / "graph.db"
    store = SQLiteStore(path)
    store.save(_snapshot("A"))
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("CREATE TABLE notes AS SELECT 'keep me' AS note")
        db.execute(damage)
    original = path.read_bytes()
    with pytest.raises(ValueError, match=error):
        store.load()
    with pytest.raises(ValueError, match=error):
        store.save(_snapshot("D"), overwrite=True)
    assert path.read_bytes() == original


@pytest.mark.parametrize("kind", ["unrelated", "empty", "text"])
def test_refuse_unknown_files_even_on_overwrite(tmp_path, kind):
    path = tmp_path / "unrelated.db"
    if kind == "text":
        path.write_text("unrelated data")
    else:
        with closing(sqlite3.connect(path)) as db:
            if kind == "unrelated":
                db.execute("CREATE TABLE facts AS SELECT 'keep me' AS note")
    original = path.read_bytes()
    store = SQLiteStore(path)
    with pytest.raises(ValueError, match="SQLite"):
        store.load()
    with pytest.raises(ValueError, match="SQLite"):
        store.save(_snapshot("A"), overwrite=True)
    assert path.read_bytes() == original


@pytest.mark.parametrize("kind", ["json", "sqlite"])
def test_snapshots_reject_duplicate_nested_keys_without_rewriting(tmp_path, kind):
    from kglab import Graph

    graph = Graph(_snapshot("a"))
    path = tmp_path / f"snapshot.{kind}"
    target = path if kind == "json" else SQLiteStore(path)
    graph.save(target)
    if kind == "json":
        text = path.read_text(encoding="utf-8").replace('"tags":', '"tags": null, "tags":')
        path.write_text(text, encoding="utf-8")
    else:
        with closing(sqlite3.connect(path)) as db, db:
            db.execute("""UPDATE documents SET metadata = '{"tags":null,' || substr(metadata,2)""")
    before = path.read_bytes()
    with pytest.raises(ValueError, match="Duplicate JSON field|Invalid SQLite snapshot JSON"):
        Graph.load(target)
    assert path.read_bytes() == before
