"""Tests for local sources, public datasets, span-preserving chunkers and link lookup."""

import json
import os
import socket
import subprocess
import sys
from collections import namedtuple
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile

import pytest

from kglab import data as datasets
from kglab._shared.records import Dataset, Extraction, input_digest, make_mention, validate
from kglab._shared.types import Document
from kglab.data._snapshot import SnapshotError
from kglab.data.local import read_documents
from kglab.kg_build.extract.document_relation._helpers import doc_entity_id
from kglab.kg_build.extract.document_relation.hyperlink import HyperlinkExtractor
from kglab.preprocess.link.normalize import normalize_links
from kglab.preprocess.load.baseline import DataLoader
from kglab.preprocess.local import sentences, whole

ROOT = Path(__file__).resolve().parents[1]
CASES = ROOT / "tests" / "fixtures" / "kg"
TINY = ROOT / "kglab" / "data" / "fixtures" / "tiny.json"

ALICE, BOB, ACME = "person:alice", "person:bob", "org:acme"


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_rows(path, *rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    return path


def ids(documents):
    return [document.doc_id for document in documents]


def texts(chunks):
    return [chunk.text for chunk in chunks]


@pytest.fixture
def offline(monkeypatch):
    """Return a function that removes the online clients and blocks every socket."""

    def block():
        for name in ("datasets", "huggingface_hub", "requests"):
            monkeypatch.setitem(sys.modules, name, None)

        def refuse(*args, **kwargs):
            raise AssertionError("network access attempted")

        monkeypatch.setattr(socket, "socket", refuse)
        monkeypatch.setattr(socket, "getaddrinfo", refuse)

    return block


@pytest.fixture
def hub(monkeypatch):
    """Serve two articles through fakes of both Hugging Face clients."""
    rows = [
        {
            "id": str(number),
            "title": title,
            "text": f"{title} was a poet. {title} wrote in Vietnamese.",
            "url": f"https://en.wikipedia.org/wiki/{title.replace(' ', '_')}",
        }
        for number, title in ((1, "Nguyễn Trãi"), (2, "Hồ Xuân Hương"))
    ]
    api = SimpleNamespace(dataset_info=lambda *args, **kwargs: SimpleNamespace(sha="a" * 40))
    fake = SimpleNamespace(load_dataset=lambda *args, **kwargs: iter(rows))
    monkeypatch.setitem(sys.modules, "datasets", fake)
    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(HfApi=lambda: api))


# ── One contract for every source ─────────────────────────────


Post = namedtuple("Post", "key author body")


def forum(posts):
    """A third-party reader that knows only the public Document type."""
    for post in posts:
        yield Document(
            content=post.body,
            source="forum",
            doc_id=f"posts:{post.key}",
            metadata={"author": post.author},
        )


@pytest.mark.parametrize("source", ["tiny", "generator", "jsonl", "wikipedia"])
def test_every_source_meets_one_contract(source, tmp_path, hub, offline):
    if source == "wikipedia":
        datasets.wikipedia(tmp_path / "wiki.jsonl", count=2, seed=7, min_chars=10)
    elif source == "jsonl":
        write_rows(tmp_path / "rows.jsonl", *load(TINY)["documents"])
    offline()

    documents = {
        "tiny": lambda: datasets.tiny().documents,
        "generator": lambda: forum([Post(1, "an", "Alice founded Acme."), Post(2, "bo", "Hi")]),
        "jsonl": lambda: datasets.from_paths([tmp_path / "rows.jsonl"]).documents,
        "wikipedia": lambda: (
            datasets.wikipedia(tmp_path / "wiki.jsonl", count=2, seed=7, min_chars=10).documents
        ),
    }[source]
    first, second = tuple(read_documents(documents())), tuple(read_documents(documents()))

    assert len(first) == 2
    assert input_digest(first) == input_digest(second)
    for chunker in (whole, sentences):
        chunks = tuple(chunk for document in first for chunk in chunker(document))
        validate(Extraction(first, chunks, (), (), None))
        assert {chunk.doc_id for chunk in chunks} == set(ids(first))
    assert input_digest(first) == input_digest(second), "chunking must not change a document"


def test_third_party_posts_need_no_registration():
    before = dict(datasets.DATASET_REGISTRY)
    posts = iter([Post("a", "an", "Same text."), Post("b", "bo", "Same text.")])

    documents = list(datasets.read_documents(forum(posts)))

    assert ids(documents) == ["posts:a", "posts:b"]
    assert documents[0].metadata == {"author": "an"}
    assert before == datasets.DATASET_REGISTRY


# ── tiny ──────────────────────────────────────────────────────


def test_tiny_matches_the_shared_oracle():
    sample = datasets.tiny()

    assert isinstance(sample, Dataset)
    assert [(d.doc_id, d.content) for d in sample.documents] == [
        ("A", "Alice works at Acme."),
        ("B", "Bob works at Acme."),
    ]
    assert ids(sample.more_documents) == ["C", "D"]
    assert sample.labels.facts == ((ALICE, "works_at", ACME), (BOB, "works_at", ACME))
    a, b = sample.documents
    assert sample.labels.clusters == {
        make_mention(a, 0, 5, "PERSON").id: ALICE,
        make_mention(a, 15, 19, "ORG").id: ACME,
        make_mention(b, 0, 3, "PERSON").id: BOB,
        make_mention(b, 13, 17, "ORG").id: ACME,
    }


def test_experiment_source_uses_only_the_initial_batch(offline):
    offline()
    batch = datasets.from_paths(TINY)
    assert batch.documents == datasets.tiny().documents
    assert batch.labels is None
    assert batch.more_documents == ()


@pytest.mark.parametrize("key", ["documents", "more_documents"])
def test_experiment_source_rejects_malformed_batches(tmp_path, key):
    path = tmp_path / "input.json"
    batches = load(TINY)
    batches[key] = {"id": "bad", "text": "Missing list."}
    path.write_text(json.dumps(batches), encoding="utf-8")
    with pytest.raises(ValueError, match=key):
        datasets.from_paths(path)


def test_tiny_calls_are_independent_and_labels_stay_outside_the_documents():
    first = datasets.tiny()
    first.documents[0].metadata["changed"] = True
    first.labels.clusters.clear()

    second = datasets.tiny()
    assert all(document.metadata == {} for document in second.documents)
    assert len(second.labels.clusters) == 4


def test_tiny_reads_resources_from_an_installed_wheel(tmp_path):
    env = {**os.environ, "UV_OFFLINE": "1"}
    subprocess.run(
        ["uv", "build", "--wheel", "--python", sys.executable, "--out-dir", tmp_path],
        cwd=ROOT,
        env=env,
        check=True,
        capture_output=True,
    )
    (wheel,) = tmp_path.glob("kglab-*.whl")
    installed, empty = tmp_path / "installed", tmp_path / "empty"
    empty.mkdir()
    with ZipFile(wheel) as archive:
        archive.extractall(installed)
    script = """
import sys
sys.path.insert(0, sys.argv[1])
import kglab.data
assert kglab.data.__file__.startswith(sys.argv[1])
sample = kglab.data.tiny()
print(len(sample.documents), len(sample.more_documents), len(sample.labels.clusters))
print(any(name in sys.modules for name in ("datasets", "huggingface_hub", "requests")))
"""
    output = subprocess.run(
        [sys.executable, "-I", "-c", script, installed],
        cwd=empty,
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    assert output.split() == ["2", "2", "4", "False"]


# ── read_documents ────────────────────────────────────────────


def test_read_documents_is_lazy_single_pass_and_copies():
    pulled = []
    reused = Document("one", doc_id="1", metadata={"tags": []})

    def source():
        pulled.append(1)
        yield reused
        reused.content, reused.doc_id = "two", "2"
        reused.metadata["tags"].append("x")
        pulled.append(2)
        yield reused

    stream = read_documents(source())
    assert pulled == []
    first = next(stream)
    assert pulled == [1]
    second = next(stream)
    assert (first.content, first.metadata) == ("one", {"tags": []})
    assert (second.content, second.metadata) == ("two", {"tags": ["x"]})


def test_replays_collapse_but_equal_text_keeps_both_sources():
    a, d = (Document("Alice works at Acme.", doc_id=key) for key in "AD")
    later = Document(a.content, doc_id="A", metadata={"timestamp": "2026-01-01"})

    assert ids(read_documents([a, d, a, later])) == ["A", "D"]


@pytest.mark.parametrize(
    ("change", "field"),
    [
        ({"content": "Alice works at Beta."}, "text"),
        ({"content": "alice works at acme."}, "text"),
        ({"source": "https://example.org/2"}, "source, language or metadata"),
        ({"metadata": {"title": "New"}}, "source, language or metadata"),
    ],
)
def test_a_changed_record_with_the_same_id_is_rejected(change, field):
    fields = {"content": "Alice works at Acme.", "source": "https://example.org/1", "doc_id": "A"}
    stream = read_documents([Document(**fields), Document(**{**fields, **change})])

    assert next(stream).doc_id == "A"
    with pytest.raises(ValueError, match=f"document 2: document 'A' has different {field}"):
        next(stream)


@pytest.mark.parametrize(
    ("item", "message"),
    [
        (Document("text"), "document 1: document ID must be a nonempty string"),
        (Document("  \n", doc_id="x"), "document 1: document 'x' has no text"),
        (Document("text", doc_id="x", language=""), "document 'x' has no language"),
        (Document(None, doc_id="x"), "Invalid document fields for 'x'"),
        (Document("text", doc_id="x", metadata={"n": float("nan")}), "must be finite"),
        (Document("bad \ud800", doc_id="x"), "document 1: .*surrogates not allowed"),
    ],
)
def test_malformed_documents_are_rejected(item, message):
    with pytest.raises(ValueError, match=message):
        list(read_documents([item]))


def test_wrong_items_and_empty_input_are_rejected():
    with pytest.raises(TypeError, match="document 1: expected a Document, got str"):
        list(read_documents("text"))
    used = iter(datasets.tiny().documents)
    list(read_documents(used))
    with pytest.raises(ValueError, match="generator can be read only once"):
        list(read_documents(used))


def test_unsupported_languages_are_rejected_and_can_be_accepted(tmp_path):
    (row,) = load(CASES / "invalid.json")["unsupported_language"]["documents"]
    path = write_rows(tmp_path / "rows.jsonl", {"id": "1", "text": "Hi"}, row)

    with pytest.raises(ValueError, match=r"rows\.jsonl:2: .*'language-1'.*'fr'.*\['en'\]"):
        datasets.from_paths(path)
    accepted = datasets.from_paths(path, languages=("en", "fr"))
    assert [document.language for document in accepted.documents] == ["en", "fr"]
    assert datasets.from_paths(path, languages=None) == accepted
    with pytest.raises(ValueError, match="unsupported language 'fr'"):
        list(read_documents(accepted.documents, languages="en"))
    with pytest.raises(ValueError, match=r"supports 'en'.*'fr'.*whole\(\)"):
        sentences(accepted.documents[1])
    assert len(whole(accepted.documents[1])) == 1


# ── from_paths ────────────────────────────────────────────────


def test_jsonl_rows_become_the_same_documents_as_the_packaged_ones(tmp_path):
    path = write_rows(tmp_path / "rows.jsonl", *load(TINY)["documents"])

    dataset = datasets.from_paths([str(path)])

    assert input_digest(dataset.documents) == input_digest(datasets.tiny().documents)
    assert dataset.labels is None
    assert dataset == datasets.from_paths(path)


def test_explicit_ids_win_over_urls_and_unused_fields_are_kept(tmp_path):
    url = "https://example.org/Caf%C3%A9?a=1"
    path = write_rows(
        tmp_path / "rows.jsonl",
        {"id": "Post-1", "url": url, "text": " Hi \n", "title": "T", "author": "an"},
        {"url": url, "content": "Hello"},
        {"id": 0, "url": url, "text": "Zero", "source": "feed"},
    )

    first, second, third = datasets.from_paths(path).documents

    assert (first.doc_id, first.source, first.content) == ("Post-1", url, " Hi \n")
    assert first.metadata == {"url": url, "title": "T", "author": "an"}
    assert (second.doc_id, second.content) == (url, "Hello")
    assert (third.doc_id, third.source) == ("0", "feed")


def test_all_formats_and_fallback_ids_do_not_depend_on_location(tmp_path, monkeypatch):
    def build(root):
        write_rows(root / "b.jsonl", {"text": "one"}, {"text": "two"})
        (root / "a.json").write_text('[{"text": "one"}]')
        (root / "c.csv").write_text('text,topic\n"first\nline",x\n', encoding="utf-8-sig")
        (root / "sub").mkdir()
        (root / "sub" / "d.txt").write_bytes("Việt\r\nNam".encode())
        (root / "notes.md").write_text("ignored")
        return root

    first = datasets.from_paths(build(tmp_path / "one"))
    monkeypatch.chdir(build(tmp_path / "two"))
    second = datasets.from_paths(".")

    assert [(d.doc_id, d.content) for d in first.documents] == [
        ("file:a.json#1", "one"),
        ("file:b.jsonl#1", "one"),
        ("file:b.jsonl#2", "two"),
        ("file:c.csv#1", "first\nline"),
        ("file:sub/d.txt", "Việt\r\nNam"),
    ]
    assert first.documents[3].metadata == {"topic": "x"}
    assert input_digest(first.documents) == input_digest(second.documents)
    assert first == second
    assert first.metadata["machine_path"] != second.metadata["machine_path"]
    # A file reached twice is read once, and its first name wins.
    again = datasets.from_paths([tmp_path / "one", tmp_path / "one" / "sub" / "d.txt"])
    assert again == first


def test_two_files_with_one_name_need_explicit_ids(tmp_path):
    first = write_rows(tmp_path / "1" / "day.jsonl", {"text": "Same."})
    second = write_rows(tmp_path / "2" / "day.jsonl", {"text": "Same."})

    with pytest.raises(ValueError, match=r"1/day\.jsonl:1: .*same name.*explicit IDs"):
        datasets.from_paths([first, second])
    assert ids(datasets.from_paths(tmp_path).documents) == [
        "file:1/day.jsonl#1",
        "file:2/day.jsonl#1",
    ]
    write_rows(first, {"id": "a", "text": "Same."})
    write_rows(second, {"id": "b", "text": "Same."}, {"id": "a", "text": "Same."})
    assert ids(datasets.from_paths([first, second]).documents) == ["a", "b"]


def test_a_conflict_between_files_names_both_rows(tmp_path):
    case = load(CASES / "invalid.json")["changed_revision"]
    first = write_rows(tmp_path / "old.jsonl", case["existing"])
    second = write_rows(tmp_path / "new.jsonl", {"id": "Z", "text": "Hi"}, case["incoming"])

    with pytest.raises(ValueError, match=r"new\.jsonl:2: .*'A'.*different text.*old\.jsonl:1"):
        datasets.from_paths([first, second])


@pytest.mark.parametrize(
    ("name", "content", "message"),
    [
        ("a.jsonl", '{"text": "ok"}\n\n{"text": \n', r"a\.jsonl:3: invalid JSON"),
        ("a.jsonl", '{"text": "ok"}\n[1]\n', r"a\.jsonl:2: expected an object, got list"),
        ("a.jsonl", '{"id": "1"}\n', r"a\.jsonl:1: 'text' must be a string, got NoneType"),
        ("a.jsonl", '{"id": "1", "text": 5}\n', r"a\.jsonl:1: 'text' must be a string, got int"),
        ("a.jsonl", '{"id": true, "text": "x"}\n', r"a\.jsonl:1: 'id' must be a string, got bool"),
        ("a.jsonl", '{"url": [], "text": "x"}\n', r"a\.jsonl:1: 'url' must be a string, got list"),
        ("a.jsonl", '{"id": "1", "text": " "}\n', r"a\.jsonl:1: document '1' has no text"),
        ("a.jsonl", '{"id": "1", "text": "x", "n": NaN}', r"a\.jsonl:1: .*must be finite"),
        ("a.jsonl", '{"id": "1", "text": "x", "language": 3}', r"a\.jsonl:1: Invalid document"),
        ("a.jsonl", "\n", r"no records in .*a\.jsonl"),
        ("a.json", '{"text": ', r"a\.json: invalid JSON"),
        ("a.json", '[{"text": "ok"}, "x"]', r"a\.json:2: expected an object, got str"),
        ("a.csv", "id,text\n1,ok\n2\n", r"a\.csv:2: the number of cells"),
        ("a.csv", "id,text\n1,ok,extra\n", r"a\.csv:1: the number of cells"),
        ("a.csv", 'id,text\n1,ok\n2,"open\n', r"a\.csv:2: invalid CSV"),
        ("a.txt", "", r"a\.txt: document 'file:a\.txt' has no text"),
        ("a.pdf", "x", r"a\.pdf: unsupported format"),
    ],
)
def test_malformed_files_name_the_file_and_row(tmp_path, name, content, message):
    path = tmp_path / name
    path.write_text(content)
    with pytest.raises(ValueError, match=message):
        datasets.from_paths(path)


def test_invalid_utf8_and_empty_selections_are_rejected(tmp_path):
    for name in ("a.jsonl", "a.csv", "a.txt"):
        path = tmp_path / name
        path.write_bytes(b'{"text": "\xff"}')
        with pytest.raises(ValueError, match=rf"{name}.*invalid"):
            datasets.from_paths(path)
    (tmp_path / "empty").mkdir()
    with pytest.raises(ValueError, match="no .jsonl, .json, .csv, .txt files in .*empty"):
        datasets.from_paths(tmp_path / "empty")
    with pytest.raises(ValueError, match="no paths were given"):
        datasets.from_paths([])
    with pytest.raises(FileNotFoundError, match=r"missing\.jsonl"):
        datasets.from_paths(tmp_path / "missing.jsonl")


# ── Wikipedia ─────────────────────────────────────────────────


def test_wikipedia_downloads_once_then_reads_offline(tmp_path, hub, offline):
    request = {"path": tmp_path / "sample.jsonl", "count": 2, "seed": 7, "min_chars": 10}
    fetched = datasets.wikipedia(**request)
    offline()
    cached = datasets.wikipedia(**request)

    assert cached == fetched
    assert ids(cached.documents) == ["wikipedia:en:1", "wikipedia:en:2"]
    assert cached.documents[0].metadata["url"] == "https://en.wikipedia.org/wiki/Nguyễn_Trãi"
    assert "links" not in cached.documents[0].metadata
    assert cached.metadata["name"] == "wikipedia"
    assert cached.metadata["request"]["seed"] == 7
    assert cached.metadata["source"]["revision"] == "a" * 40
    with pytest.raises(SnapshotError, match="seed is 7, requested 8"):
        datasets.wikipedia(**{**request, "seed": 8})


def test_wikipedia_language_is_accepted_by_its_own_dataset(tmp_path, hub):
    dataset = datasets.wikipedia(
        tmp_path / "vi.jsonl", count=1, seed=1, min_chars=10, language="VI"
    )
    assert dataset.documents[0].language == "vi"


# ── Chunkers ──────────────────────────────────────────────────


@pytest.mark.parametrize("name", ["long_paragraph", "split_inside_entity"])
def test_sentences_match_the_hand_written_spans(name):
    case = load(CASES / "chunking.json")[name]
    (row,) = case["documents"]
    chunks = sentences(Document(row["text"], doc_id=row["id"]))

    assert [(c.doc_id, c.start, c.end, c.text) for c in chunks] == [
        (s["doc_id"], s["start"], s["end"], s["text"]) for s in case["expected_spans"]
    ]


def test_offsets_survive_repeated_text_paragraphs_and_unicode():
    text = "\n 😀 Zoë left. Zoë left.\r\n\r\nA heading\n\nNo final\nperiod "
    document = Document(text, doc_id="u", metadata={"k": [1]})

    chunks = sentences(document)

    assert texts(chunks) == ["😀 Zoë left.", "Zoë left.", "A heading", "No final\nperiod"]
    assert [text[c.start : c.end] for c in chunks] == texts(chunks)
    assert [c.start for c in chunks] == [2, 14, 27, 38]
    assert len({c.id for c in chunks}) == 4
    assert sentences(document) == chunks
    assert document == Document(text, doc_id="u", metadata={"k": [1]})
    (everything,) = whole(document)
    assert (everything.start, everything.end, everything.text) == (0, len(text), text)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Hi", ["Hi"]),
        ("Dr. J. R. Smith met Mr. Lee. He left.", ["Dr. J. R. Smith met Mr. Lee.", "He left."]),
        ("The U.S. Army came. It left.", ["The U.S. Army came.", "It left."]),
        ("Acme Inc. hired Bob. Bob left.", ["Acme Inc. hired Bob.", "Bob left."]),
        ('"Why?" she asked. "Go!" He went.', ['"Why?" she asked.', '"Go!"', "He went."]),
        ("See No. 5 now. He said no. Bob left.", ["See No. 5 now.", "He said no.", "Bob left."]),
        ("Pi is 3.14 here. Wait... Then go…", ["Pi is 3.14 here.", "Wait...", "Then go…"]),
        ("Born in 1999. Đặng left.", ["Born in 1999.", "Đặng left."]),
    ],
)
def test_sentence_boundaries(text, expected):
    assert texts(sentences(Document(text, doc_id="s"))) == expected


def test_long_sentences_are_bounded_without_losing_words():
    words = [f"w{number}" for number in range(250)]
    document = Document("  ".join(words) + ". Next one.", doc_id="long")

    chunks = sentences(document)

    assert [len(c.text.split()) for c in chunks] == [120, 120, 10, 2]
    assert " ".join(texts(chunks)).split() == document.content.split()
    assert [len(c.text.split()) for c in sentences(document, max_words=250)] == [250, 2]


def test_chunker_limits():
    assert whole(Document(" \n", doc_id="x")) == sentences(Document(" \n", doc_id="x")) == ()
    for value in (0, -1, True, 1.5):
        with pytest.raises(ValueError, match="max_words must be a positive integer"):
            sentences(Document("Hi", doc_id="x"), max_words=value)


# ── Link lookup ───────────────────────────────────────────────


def hyperlinks(link, target_url):
    documents = normalize_links(
        [
            Document("no links", doc_id="from", metadata={"links": [link]}),
            Document("no links", doc_id="to", metadata={"url": target_url}),
        ]
    )
    _, triples = HyperlinkExtractor().extract(documents)
    assert documents[1].metadata["url"] == target_url
    assert all(
        t[:4] == (doc_entity_id(documents[0]), "hyperlinks_to", doc_entity_id(documents[1]), link)
        for t in triples
    )
    return len(triples)


def test_equivalent_wikipedia_spellings_match_and_stay_unchanged():
    first, second = load(CASES / "wikipedia_urls.json")["equivalent"]
    spaced = "https://EN.wikipedia.org/wiki/Nguyễn Trãi#Life"

    for link in (first, second, spaced):
        for target in (first, second, spaced):
            assert hyperlinks(link, target) == 1


@pytest.mark.parametrize(
    ("link", "target"),
    [
        # Different pages, languages or letter case.
        ("https://en.wikipedia.org/wiki/AC;DC", "https://en.wikipedia.org/wiki/AC"),
        ("https://en.wikipedia.org/wiki/Who%3Fx", "https://en.wikipedia.org/wiki/Who?x"),
        ("https://en.wikipedia.org/wiki/A%2520B", "https://en.wikipedia.org/wiki/A_B"),
        ("https://vi.wikipedia.org/wiki/A_B", "https://en.wikipedia.org/wiki/A_B"),
        ("https://en.wikipedia.org/wiki/IT", "https://en.wikipedia.org/wiki/It"),
        # The equivalence does not apply to other sites.
        ("https://example.org/wiki/A_B", "https://example.org/wiki/A%20B"),
        ("https://notwikipedia.org/wiki/A_B", "https://notwikipedia.org/wiki/A%20B"),
        ("https://example.org/A%2FB", "https://example.org/A/B"),
    ],
)
def test_different_urls_do_not_match(link, target):
    assert hyperlinks(link, target) == 0
    assert hyperlinks(link, link) == 1


def test_normalize_links_copies_and_keeps_paired_parentheses():
    url = "https://en.wikipedia.org/wiki/Mercury_(planet)"
    document = Document(f"See ({url}) and (https://a.com/b).", doc_id="d", metadata={"k": [1]})

    (normalized,) = normalize_links([document])

    assert normalized.metadata == {"k": [1], "outgoing_urls": ["https://a.com/b", url]}
    assert document.metadata == {"k": [1]}
    assert normalized.content == document.content


# ── Legacy loader ─────────────────────────────────────────────


def test_legacy_loader_prefers_ids_reports_rows_and_warns_on_changed_text(tmp_path, caplog):
    path = write_rows(
        tmp_path / "b.jsonl",
        {"id": "1", "url": "https://a.com/1", "text": "old"},
        {"id": 0, "url": "https://a.com/0", "text": "zero"},
        {"id": "", "url": "https://a.com/2", "text": "url"},
        {"text": "neither"},
    )
    write_rows(tmp_path / "a.jsonl", {"id": "1", "text": "new"})

    documents = DataLoader().load([tmp_path])

    assert ids(documents) == ["1", "1", "0", "https://a.com/2", f"{path}#3"]
    assert documents[1].metadata["url"] == "https://a.com/1"
    assert "Document ID '1' in" in caplog.text
    assert ids(DataLoader().iter_documents([tmp_path])) == ids(documents)

    path.write_text('{"text": "ok"}\nbroken\n')
    with pytest.raises(ValueError, match=r"b\.jsonl:2: invalid JSON"):
        DataLoader().load([path])


@pytest.mark.parametrize(("field", "value"), [("source", False), ("language", 0), ("lang", [])])
def test_bad_provenance_fields_cannot_silently_take_defaults(tmp_path, field, value):
    path = write_rows(tmp_path / "input.jsonl", {"text": "Test.", field: value})
    with pytest.raises(ValueError, match=rf"input\.jsonl:1: .*{field}"):
        datasets.from_paths(path)


@pytest.mark.parametrize(
    ("suffix", "data"),
    [
        ("jsonl", '{"id":"A","id":"B","text":"Alice founded Acme."}'),
        ("csv", "id,text,text\nA,original,overwritten\n"),
    ],
)
def test_ambiguous_source_fields_are_rejected(tmp_path, suffix, data):
    path = tmp_path / f"rows.{suffix}"
    path.write_text(data, encoding="utf-8")
    with pytest.raises(ValueError, match=rf"rows\.{suffix}:1: .*uplicate"):
        datasets.from_paths(path)


def test_link_matching_keeps_non_wikipedia_path_parameters():
    assert hyperlinks("https://example.org/a;version=1", "https://example.org/a;version=2") == 0


def test_equivalent_titles_do_not_pick_the_last_document():
    url = "https://en.wikipedia.org/wiki/New_York"
    a = Document("First", doc_id="A", metadata={"url": url})
    b = Document("Other", doc_id="B", metadata={"url": url.replace("_", "%20")})
    source = Document("See", doc_id="C", metadata={"outgoing_urls": [url]})
    for docs in ([source, a, b], [source, b, a]):
        with pytest.raises(ValueError, match="Ambiguous"):
            HyperlinkExtractor().extract(docs)
