"""Tests for repeatable Wikipedia snapshots and interrupted live requests.

The suite uses fakes only. To check the real Hugging Face schema with at most
five streamed rows, run this file directly:

    uv run --isolated --locked --extra dev --extra data python tests/test_wikipedia_snapshot.py
"""

import json
import os
import socket
import subprocess
import sys
import tempfile
import textwrap
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import pytest

import kglab.data._snapshot as store
import kglab.data._wikipedia as wiki
from kglab.data._snapshot import SnapshotError, manifest_path
from kglab.data._wikipedia import HuggingFaceDownloadError, WikipediaAPIError, snapshot
from kglab.preprocess.load.baseline import DataLoader

ROOT = Path(__file__).resolve().parents[1]
SHA = "a" * 40


def make_row(number, text=None):
    return {
        "id": str(number),
        "title": f"Title {number}",
        "text": text or f"Article {number} — Việt\u2028" + "x" * 20,
        "url": f"https://en.wikipedia.org/wiki/Title_{number}",
    }


class FakeHub:
    """Stand-in for ``datasets`` and ``huggingface_hub`` over a fixed stream."""

    def __init__(self, rows):
        self.rows = rows
        self.sha = SHA
        self.fail_after = None
        self.loads = []
        self.pulled = 0
        self.closed = 0

    def stream(self):
        try:
            for row in self.rows:
                if self.pulled == self.fail_after:
                    raise ConnectionError("stream dropped")
                self.pulled += 1
                yield row
        finally:
            self.closed += 1

    def load_dataset(self, name, config, **kwargs):
        self.loads.append((name, config, kwargs))
        self.pulled = 0
        return self.stream()

    def dataset_info(self, name, revision=None, timeout=None):
        return SimpleNamespace(sha=self.sha)


@pytest.fixture
def hub(monkeypatch):
    fake = FakeHub([make_row(n) for n in range(50)])
    monkeypatch.setitem(sys.modules, "datasets", SimpleNamespace(load_dataset=fake.load_dataset))
    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(HfApi=lambda: fake))
    return fake


@pytest.fixture
def offline(monkeypatch):
    """Return a function that removes optional clients and blocks every socket."""

    def block():
        for name in ("datasets", "huggingface_hub", "requests"):
            monkeypatch.setitem(sys.modules, name, None)

        def refuse(*args, **kwargs):
            raise AssertionError("network access attempted")

        monkeypatch.setattr(socket, "socket", refuse)
        monkeypatch.setattr(socket, "getaddrinfo", refuse)

    return block


def take(path, **changes):
    return snapshot(path, **{"count": 5, "seed": 7, "min_chars": 10, **changes})


def read(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").split("\n") if line]


# ── Content and provenance ────────────────────────────────────


def test_same_request_writes_identical_bytes_and_another_seed_does_not(hub, tmp_path):
    first = take(tmp_path / "a.jsonl")
    second = take(tmp_path / "b.jsonl")
    other = take(tmp_path / "c.jsonl", seed=8)
    assert first == tmp_path / "a.jsonl"
    assert first.read_bytes() == second.read_bytes()
    assert {r["id"] for r in read(first)} != {r["id"] for r in read(other)}
    assert list(tmp_path.glob(".*")) == []


def test_manifest_records_the_request_source_and_result(hub, tmp_path):
    path = take(tmp_path / "a.jsonl", revision="main", max_scan=30)
    manifest = json.loads(manifest_path(path).read_text())
    rows = read(path)

    assert hub.loads[0][1] == "20231101.en"
    assert hub.loads[0][2]["revision"] == SHA  # streams the commit it recorded
    assert manifest["request"]["revision"] == "main"
    assert manifest["source"]["revision"] == SHA
    assert manifest["sampling"]["seed"] == 7
    assert manifest["sampling"]["filter"]["min_chars"] == 10
    assert manifest["counts"] == {"requested": 5, "scanned": 30, "eligible": 30, "written": 5}
    assert manifest["page_ids"] == [r["page_id"] for r in rows]
    assert manifest["language"] == "en"
    assert manifest["attribution"]["license"] == wiki.DATASET_LICENSE
    assert set(manifest["digests"]) == {"algorithm", "data", "manifest"}
    for row in rows:
        assert row["id"] == f"wikipedia:en:{row['page_id']}"
        assert row["url"].endswith(f"Title_{row['page_id']}")


def test_directory_loading_ignores_the_manifest(hub, tmp_path):
    take(tmp_path / "a.jsonl")
    loaded = DataLoader().load([tmp_path])
    assert len(loaded) == 5


def test_scan_is_bounded_and_the_stream_is_closed(hub, tmp_path):
    take(tmp_path / "a.jsonl", max_scan=9)
    assert (hub.pulled, hub.closed) == (9, 1)


def test_duplicate_source_ids_keep_the_first_row(hub, tmp_path):
    hub.rows = [make_row(1), make_row(1, "a different text"), make_row(2)]
    path = take(tmp_path / "a.jsonl", count=2)
    assert [r["text"] for r in read(path)] == [make_row(1)["text"], make_row(2)["text"]]
    assert json.loads(manifest_path(path).read_text())["counts"]["eligible"] == 2

    with pytest.raises(HuggingFaceDownloadError, match="found 2 usable articles after scanning 3"):
        take(tmp_path / "b.jsonl", count=3)
    assert not (tmp_path / "b.jsonl").exists()


@pytest.mark.parametrize(
    ("changes", "error"),
    [
        ({"count": 0}, ValueError),
        ({"count": 20, "max_scan": 10}, ValueError),
        ({"min_chars": -1}, ValueError),
        ({"language": "../x"}, ValueError),
        ({"snapshot_id": "latest"}, ValueError),
        ({"revision": " "}, ValueError),
        ({"seed": None}, TypeError),
        ({"count": True}, TypeError),
    ],
)
def test_invalid_requests_fail_before_any_download(hub, tmp_path, changes, error):
    with pytest.raises(error):
        take(tmp_path / "a.jsonl", **changes)
    assert hub.loads == []


def test_snapshot_rejects_a_directory(hub, tmp_path):
    with pytest.raises(ValueError, match=r"For example: .*sample\.jsonl"):
        take(tmp_path)


# ── Reuse ─────────────────────────────────────────────────────


def test_reuse_is_offline_and_needs_no_optional_clients(hub, offline, tmp_path):
    path = take(tmp_path / "a.jsonl", revision="main")
    before = path.read_bytes(), manifest_path(path).read_bytes()
    offline()
    assert take(path, revision="main") == path
    assert take(path, revision=SHA) == path
    assert take(path) == path  # an unpinned request accepts the recorded revision
    assert (path.read_bytes(), manifest_path(path).read_bytes()) == before
    assert len(hub.loads) == 1


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("count", 4),
        ("seed", 8),
        ("language", "vi"),
        ("snapshot_id", "20240101"),
        ("max_scan", 40),
        ("min_chars", 11),
        ("revision", "b" * 40),
    ],
)
def test_reuse_rejects_a_different_request(hub, tmp_path, name, value):
    path = take(tmp_path / "a.jsonl")
    before = path.read_bytes()
    with pytest.raises(SnapshotError, match=rf"request differs: {name} is .*force=True"):
        take(path, **{name: value})
    assert path.read_bytes() == before
    assert len(hub.loads) == 1


def truncate_last_row(path):
    path.write_bytes(path.read_bytes()[:-15])


def edit_last_row(path):
    path.write_bytes(path.read_bytes()[::-1].replace(b"x", b"y", 1)[::-1])


def drop_last_row(path):
    path.write_bytes(b"".join(path.read_bytes().splitlines(keepends=True)[:-1]))


def edit_manifest(path):
    sidecar = manifest_path(path)
    sidecar.write_text(sidecar.read_text().replace(SHA, "b" * 40))


@pytest.mark.parametrize(
    ("damage", "message"),
    [
        (truncate_last_row, r"a\.jsonl:5"),
        (edit_last_row, "data file does not match its digest"),
        (drop_last_row, "do not match the manifest page IDs"),
        (edit_manifest, "manifest does not match its digest"),
        (lambda path: manifest_path(path).write_text("{"), "manifest is not valid JSON"),
        (lambda path: manifest_path(path).unlink(), "manifest a.jsonl.manifest is missing"),
        (lambda path: path.unlink(), "data file is missing"),
    ],
)
def test_damaged_files_are_rejected_until_forced(hub, tmp_path, damage, message):
    path = take(tmp_path / "a.jsonl")
    original = path.read_bytes()
    damage(path)
    with pytest.raises(SnapshotError, match=message):
        take(path)
    assert len(hub.loads) == 1

    take(path, force=True)
    assert path.read_bytes() == original
    assert take(path) == path
    assert len(hub.loads) == 2


# ── Failed downloads ──────────────────────────────────────────


def test_interrupted_first_fetch_publishes_nothing_and_can_be_retried(hub, tmp_path):
    hub.fail_after = 20
    with pytest.raises(HuggingFaceDownloadError, match="interrupted after 20 rows: stream dropped"):
        take(tmp_path / "a.jsonl")
    assert list(tmp_path.iterdir()) == []
    assert hub.closed == 1

    hub.fail_after = None
    assert len(read(take(tmp_path / "a.jsonl"))) == 5


def test_failed_refresh_keeps_the_previous_snapshot(hub, monkeypatch, tmp_path):
    path = take(tmp_path / "a.jsonl")
    before = path.read_bytes(), manifest_path(path).read_bytes()

    hub.fail_after = 3
    with pytest.raises(HuggingFaceDownloadError):
        take(path, seed=8, force=True)
    hub.fail_after = None

    def disk_full(fd):
        raise OSError("disk full")

    with monkeypatch.context() as patch:
        patch.setattr(store.os, "fsync", disk_full)
        with pytest.raises(OSError, match="disk full"):
            take(path, seed=8, force=True)

    assert (path.read_bytes(), manifest_path(path).read_bytes()) == before
    assert sorted(p.name for p in tmp_path.iterdir()) == ["a.jsonl", "a.jsonl.manifest"]
    assert take(path) == path


def test_a_crash_between_the_two_moves_is_detected(hub, monkeypatch, tmp_path):
    path = take(tmp_path / "a.jsonl")
    replace = os.replace

    def crash_on_manifest(source, target):
        if target == manifest_path(path):
            raise OSError("crash")
        replace(source, target)

    with monkeypatch.context() as patch:
        patch.setattr(store.os, "replace", crash_on_manifest)
        with pytest.raises(OSError, match="crash"):
            take(path, seed=8, force=True)
    for seed in (7, 8):
        with pytest.raises(SnapshotError):
            take(path, seed=seed)


@pytest.mark.parametrize("missing", ["datasets", "huggingface_hub"])
def test_missing_extra_names_the_install_command(hub, monkeypatch, tmp_path, missing):
    monkeypatch.setitem(sys.modules, missing, None)
    with pytest.raises(HuggingFaceDownloadError, match="uv sync --extra data"):
        take(tmp_path / "a.jsonl")
    assert list(tmp_path.iterdir()) == []


# ── Live links ────────────────────────────────────────────────


class FakeWikipedia:
    """Serve queued ``requests.get`` results; an exception is raised instead."""

    def __init__(self, *results):
        self.results = list(results)
        self.params = []

    def get(self, url, params, timeout, headers):
        self.params.append(dict(params))
        result = self.results.pop(0)
        if isinstance(result, Exception):
            raise result
        return SimpleNamespace(raise_for_status=lambda: None, json=lambda: result)


def links_page(*titles, page_id="1", following=None):
    page = {"pageid": int(page_id)}
    if titles:
        page["links"] = [{"ns": 0, "title": title} for title in titles]
    result = {"query": {"pages": {page_id: page}}}
    if following:
        result["continue"] = {"plcontinue": following, "continue": "||"}
    return result


@pytest.fixture
def serve(monkeypatch):
    def install(*results):
        fake = FakeWikipedia(*results)
        monkeypatch.setitem(sys.modules, "requests", fake)
        return fake

    return install


def test_links_follow_pagination_and_report_true_zero(serve):
    fake = serve(links_page("A", following="1|0|B"), links_page("B"), links_page())
    assert wiki._fetch_outgoing_links("1") == ["A", "B"]
    assert fake.params[1]["plcontinue"] == "1|0|B"
    assert wiki._fetch_outgoing_links("1") == []


@pytest.mark.parametrize(
    "second",
    [
        ConnectionError("dropped"),
        {"error": {"code": "ratelimited"}},
        {"batchcomplete": ""},
        links_page("B", following="1|0|B"),
    ],
)
def test_interrupted_pagination_is_never_a_partial_or_empty_result(serve, second):
    serve(links_page("A", following="1|0|B"), second)
    with pytest.raises(WikipediaAPIError):
        wiki._fetch_outgoing_links("1")


def test_enrichment_saves_progress_reports_failure_and_resumes(serve, tmp_path):
    path = tmp_path / "a.jsonl"
    path.write_text("".join(json.dumps({"id": n, "page_id": n}) + "\n" for n in ("1", "2", "3")))

    serve(links_page(), ConnectionError("dropped"), links_page("A b", page_id="3"))
    with pytest.raises(WikipediaAPIError, match="1 of 3 records failed, 2 saved"):
        wiki.enrich_wikipedia(path, delay=0)
    one, two, three = read(path)
    assert one["links"] == []
    assert "links" not in two
    assert three["links"] == ["https://en.wikipedia.org/wiki/A_b"]

    fake = serve(links_page("C", page_id="2"))
    assert wiki.enrich_wikipedia(path, delay=0) == 1
    assert [p["pageids"] for p in fake.params] == ["2"]
    assert wiki.enrich_wikipedia(path, delay=0) == 0  # no response queued, so no request


def test_enrichment_leaves_deleted_pages_unknown(serve, tmp_path):
    path = tmp_path / "a.jsonl"
    path.write_text('{"id": "1", "page_id": "1"}\n')
    serve({"query": {"pages": {"1": {"pageid": 1, "missing": ""}}}})
    assert wiki.enrich_wikipedia(path, delay=0) == 0
    assert "links" not in read(path)[0]


def test_enrichment_without_requests_is_actionable(monkeypatch, tmp_path):
    path = tmp_path / "a.jsonl"
    path.write_text('{"id": "1", "page_id": "1"}\n')
    monkeypatch.setitem(sys.modules, "requests", None)
    with pytest.raises(ImportError, match="uv sync --extra scraper"):
        wiki.enrich_wikipedia(path, delay=0)


# ── Process behavior ──────────────────────────────────────────


def test_downloads_work_in_a_worker_thread(hub, tmp_path):
    # Installing a signal handler outside the main thread raises ValueError.
    sampler = wiki.RandomSampler(count=2, seed=1, min_chars=10)
    with ThreadPoolExecutor(1) as pool:
        assert pool.submit(take, tmp_path / "a.jsonl").result() == tmp_path / "a.jsonl"
        written = pool.submit(wiki.download_wikipedia, tmp_path / "b.jsonl", sampler).result()
    assert written == 2


def test_downloads_leave_signals_and_exit_status_alone(tmp_path):
    script = """
        import os, signal, sys
        from pathlib import Path
        from types import SimpleNamespace

        def forbidden(*args):
            raise AssertionError("global interpreter state changed")

        before = {s: signal.getsignal(s) for s in signal.valid_signals()}
        os._exit = signal.signal = forbidden
        if hasattr(signal, "alarm"):
            signal.alarm = signal.setitimer = forbidden

        rows = [{"id": str(n), "title": "T", "text": "text"} for n in range(9)]
        sys.modules["datasets"] = SimpleNamespace(load_dataset=lambda *a, **k: iter(rows))
        info = SimpleNamespace(dataset_info=lambda *a, **k: SimpleNamespace(sha="abc"))
        sys.modules["huggingface_hub"] = SimpleNamespace(HfApi=lambda: info)

        from kglab.data import Data, RandomSampler
        from kglab.data._wikipedia import snapshot

        folder = Path(sys.argv[1])
        snapshot(folder / "a.jsonl", count=2, seed=1, min_chars=1)
        Data.download("wikipedia", folder / "b.jsonl", sampler=RandomSampler(count=2, min_chars=1))
        assert before == {s: signal.getsignal(s) for s in signal.valid_signals()}
        print("finished")
        sys.exit(7)
    """
    result = subprocess.run(
        [sys.executable, "-c", textwrap.dedent(script), str(tmp_path)],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert (result.returncode, result.stdout) == (7, "finished\n"), result.stderr


def live_smoke():
    """Fetch one short article from at most five real rows, then reuse it."""
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "sample.jsonl"
        request = {"count": 1, "seed": 7, "language": "simple", "max_scan": 5, "min_chars": 1}
        snapshot(path, **request)
        snapshot(path, **request)
        manifest = json.loads(manifest_path(path).read_text(encoding="utf-8"))
        print(read(path)[0]["id"], manifest["source"], manifest["counts"])


if __name__ == "__main__":
    live_smoke()
