"""Tests for the Wikipedia sampler API (``kglab.data``)."""

import json
from functools import partial

import pytest

import kglab.data._wikipedia as wiki
from kglab.data import (
    Data,
    DegreeSampler,
    RandomSampler,
    SpecificSampler,
    _api,
    sampler_from_config,
)
from kglab.data._wikipedia import download_wikipedia

# ── Sampler config validation ─────────────────────────────────


def test_random_sampler_validates_fields():
    with pytest.raises(ValueError, match="count must be positive"):
        RandomSampler(count=0)
    with pytest.raises(ValueError, match="max_scan"):
        RandomSampler(max_scan=0)


def test_degree_sampler_validates_fields():
    with pytest.raises(ValueError, match="at least 2"):
        DegreeSampler(count=1)
    with pytest.raises(ValueError, match="target_degree"):
        DegreeSampler(target_degree=0)
    with pytest.raises(ValueError, match="max_articles"):
        DegreeSampler(count=10, max_articles=5)


def test_specific_sampler_defaults_to_no_urls():
    assert SpecificSampler().urls is None
    assert SpecificSampler(url_file="urls.txt").url_file == "urls.txt"


# ── sampler_from_config ───────────────────────────────────────


def test_sampler_from_config_accepts_name_string():
    assert isinstance(sampler_from_config("random"), RandomSampler)
    assert isinstance(sampler_from_config("degree"), DegreeSampler)
    assert isinstance(sampler_from_config("specific"), SpecificSampler)


def test_sampler_from_config_accepts_dict():
    sampler = sampler_from_config({"type": "degree", "count": 10, "target_degree": 5.0})
    assert isinstance(sampler, DegreeSampler)
    assert sampler.count == 10
    assert sampler.target_degree == 5.0


def test_sampler_from_config_passes_instances_through():
    original = RandomSampler(count=3)
    assert sampler_from_config(original) is original


def test_sampler_from_config_rejects_unknown_type():
    with pytest.raises(ValueError, match="Unknown sampler 'cluster'"):
        sampler_from_config({"type": "cluster", "count": 5})


# ── download_wikipedia dispatch ───────────────────────────────


def test_download_wikipedia_rejects_invalid_sampler_type(tmp_path):
    with pytest.raises(TypeError, match="RandomSampler, SpecificSampler, or DegreeSampler"):
        download_wikipedia(tmp_path / "out.jsonl", sampler="random")  # type: ignore[arg-type]


def test_download_wikipedia_rejects_old_flat_kwargs(tmp_path):
    # Old API (count=, strategy=, ...) must fail loudly, not be silently ignored.
    with pytest.raises(TypeError, match="count"):
        download_wikipedia(tmp_path / "out.jsonl", count=5)
    with pytest.raises(TypeError, match="strategy"):
        download_wikipedia(tmp_path / "out.jsonl", strategy="degree")


def test_download_wikipedia_specific_requires_urls(tmp_path):
    with pytest.raises(ValueError, match="requires either 'urls'"):
        download_wikipedia(tmp_path / "out.jsonl", sampler=SpecificSampler())


def test_download_wikipedia_defaults_to_random_sampler(monkeypatch, tmp_path):
    seen: dict = {}

    def fake_random(path, sampler, language, snapshot, append):
        seen.update(sampler=sampler, language=language, snapshot=snapshot, append=append)
        return 0

    monkeypatch.setattr(wiki, "_download_random", fake_random)
    download_wikipedia(tmp_path / "out.jsonl", language="vi")
    assert isinstance(seen["sampler"], RandomSampler)
    assert seen["language"] == "vi"
    assert seen["snapshot"] == wiki.DEFAULT_SNAPSHOT


def test_download_wikipedia_dispatches_specific_sampler(monkeypatch, tmp_path):
    seen: dict = {}

    def fake_specific(path, sampler, append):
        seen.update(sampler=sampler, append=append)
        return 0

    monkeypatch.setattr(wiki, "_download_specific", fake_specific)
    download_wikipedia(
        tmp_path / "out.jsonl", sampler=SpecificSampler(urls=["https://en.wikipedia.org/wiki/A"])
    )
    assert isinstance(seen["sampler"], SpecificSampler)


def test_specific_download_failure_keeps_the_existing_file(monkeypatch, tmp_path):
    out = tmp_path / "out.jsonl"
    out.write_text('{"id": "old"}\n')
    sampler = SpecificSampler(urls=["https://en.wikipedia.org/wiki/A"])

    # A missing article is not an error by itself, but an empty result is.
    monkeypatch.setattr(
        wiki, "_query_api", lambda *a: {"query": {"pages": {"-1": {"missing": ""}}}}
    )
    with pytest.raises(wiki.WikipediaAPIError, match="none of the 1 requested"):
        download_wikipedia(out, sampler=sampler)

    def interrupted(*args):
        raise wiki.WikipediaAPIError("timeout")

    monkeypatch.setattr(wiki, "_query_api", interrupted)
    with pytest.raises(wiki.WikipediaAPIError, match="timeout"):
        download_wikipedia(out, sampler=sampler)
    assert out.read_text() == '{"id": "old"}\n'


def test_specific_download_appends_and_skips_known_ids(monkeypatch, tmp_path):
    out = tmp_path / "out.jsonl"
    out.write_text('{"id": "wikipedia:en:1"}')  # no final newline
    pages = {"A": 1, "B": 2}

    def fake_query(params, language, subject):
        title = params["titles"]
        return {"query": {"pages": {"x": {"pageid": pages[title], "title": title, "extract": "T"}}}}

    monkeypatch.setattr(wiki, "_query_api", fake_query)
    urls = [f"https://en.wikipedia.org/wiki/{title}" for title in pages]
    assert download_wikipedia(out, sampler=SpecificSampler(urls=urls), append=True) == 1
    ids = [json.loads(line)["id"] for line in out.read_text().splitlines()]
    assert ids == ["wikipedia:en:1", "wikipedia:en:2"]


def test_degree_download_keeps_zero_links_and_omits_unknown_links(monkeypatch, tmp_path):
    seeds = [{"id": f"wikipedia:en:{n}", "title": n, "page_id": n} for n in ("1", "2", "3")]
    links = {"1": ["2", "3"], "2": [], "3": None}
    monkeypatch.setattr(wiki.HuggingFaceWikipediaClient, "fetch_random", lambda *a, **k: seeds)
    monkeypatch.setattr(wiki, "_fetch_outgoing_links", lambda page_id, language: links[page_id])
    monkeypatch.setattr(wiki, "REQUEST_DELAY", 0)

    out = tmp_path / "out.jsonl"
    assert download_wikipedia(out, sampler=DegreeSampler(count=6, target_degree=0.5)) == 3
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    assert len(rows[0]["links"]) == 2
    assert rows[1]["links"] == []
    assert "links" not in rows[2]


# ── Data.download ─────────────────────────────────────────────


@pytest.fixture
def data_calls(monkeypatch):
    """Replace the registered download and enrich functions with recorders."""
    calls: dict[str, list[dict]] = {"download": [], "enrich": []}

    def fake_import_fn(import_path):
        kind = "download" if "download" in import_path else "enrich"

        def record(**kwargs):
            calls[kind].append(kwargs)
            return 1

        return record

    monkeypatch.setattr(_api, "_import_fn", fake_import_fn)
    return calls


def test_data_download_forwards_sampler_without_live_enrichment(data_calls, tmp_path):
    out = tmp_path / "out.jsonl"
    result = Data.download("wikipedia", path=str(out), sampler=RandomSampler(count=3))
    assert data_calls["download"] == [{"path": out, "sampler": RandomSampler(count=3)}]
    assert data_calls["enrich"] == []
    assert result == {"dataset": "wikipedia", "path": str(out), "downloaded": 1, "cached": False}


def test_data_download_enriches_only_when_asked(data_calls, tmp_path):
    out = tmp_path / "out.jsonl"
    result = Data.download("wikipedia", path=out, language="vi", delay=0, enrich=True)
    assert data_calls["download"] == [{"path": out, "language": "vi"}]
    assert data_calls["enrich"] == [
        {"input_path": out, "force": False, "language": "vi", "delay": 0}
    ]
    assert result["enriched"] == 1

    with pytest.raises(ValueError, match="does not support enrichment"):
        Data.download("bench_ner", path=out, enrich=True)
    assert len(data_calls["download"]) == 1


def test_data_download_checks_every_cached_row(data_calls, tmp_path):
    out = tmp_path / "out.jsonl"
    out.write_text('{"id": "1"}\n{"id": "2"}\n')
    assert Data.download("wikipedia", path=out)["cached"] is True

    out.write_text('{"id": "1"}\n{"id": ')
    with pytest.raises(ValueError, match=r"out\.jsonl:2.*force=True"):
        Data.download("wikipedia", path=out)
    assert data_calls["download"] == []
    assert Data.download("wikipedia", path=out, force=True)["cached"] is False


@pytest.mark.parametrize("download", [partial(Data.download, "wikipedia"), download_wikipedia])
def test_downloads_reject_directories_with_an_example(download, data_calls, tmp_path):
    existing = tmp_path / "folder.jsonl"
    existing.mkdir()
    for path in (f"{tmp_path}/new/", tmp_path / "new", existing):
        with pytest.raises(ValueError, match=r"one \.jsonl file.*For example: .*sample\.jsonl"):
            download(path=path)
    assert data_calls["download"] == []
    assert not (tmp_path / "new").exists()
