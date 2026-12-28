"""Tests for the extraction checkpoint: one preparation, stable keys and safe replay."""

import json
import os
import subprocess
import sys
from dataclasses import replace
from functools import partial
from pathlib import Path

import pytest

from kglab import data as datasets
from kglab._shared.config import Ontology
from kglab._shared.records import (
    Candidate,
    Extraction,
    input_digest,
    make_chunk,
    make_mention,
    to_record,
)
from kglab._shared.types import Document
from kglab.kg_build.build.assemble import assemble
from kglab.kg_build.extract.local import compose, rules
from kglab.kg_build.resolve.local import exact
from kglab.pipelines import checkpoint
from kglab.pipelines.checkpoint import (
    extract,
    load_extraction,
    preparation_key,
    rejection_reason,
    save_extraction,
)
from kglab.preprocess.local import sentences, whole

ROOT = Path(__file__).resolve().parents[1]
SECRET = "sk-do-not-store-this"


class Counted:
    """Count the calls to a stage and declare its identity."""

    def __init__(self, stage, **options):
        self.stage = stage
        self.calls = 0
        self.cache_key = {"method": stage.__name__, "revision": 1, **options}

    def __call__(self, *args):
        self.calls += 1
        return self.stage(*args)


def separate_mentions(mentions):
    return {m.id: f"entity:{m.id}" for m in mentions}


def tag_topic(document):
    return replace(document, metadata={**document.metadata, "topic": "work"})


def _key(extractor=rules, chunker=sentences, transforms=()):
    return preparation_key(transforms=transforms, chunker=chunker, extractor=extractor)


def _declared(cache_key):
    def method(document, chunk):
        return (), ()

    method.cache_key = cache_key
    return method


@pytest.fixture
def tiny():
    return datasets.tiny().documents


@pytest.fixture
def frozen(tiny):
    return extract(tiny, chunker=sentences, extractor=rules)


# ── Extraction ─────────────────────────────────────────────────


def test_tiny_oracle_replays_with_two_resolvers_without_calling_a_stage_again(tmp_path, tiny):
    chunker, extractor = Counted(sentences), Counted(rules)
    path = save_extraction(
        extract(tiny, chunker=chunker, extractor=extractor), tmp_path / "extraction.json"
    )
    assert (chunker.calls, extractor.calls) == (2, 2)

    loaded = load_extraction(path)
    base = assemble(loaded, exact(loaded.mentions))
    trial = assemble(loaded, separate_mentions(loaded.mentions))

    assert (chunker.calls, extractor.calls) == (2, 2)
    assert [len(x) for x in (loaded.documents, loaded.chunks, loaded.mentions)] == [2, 2, 4]
    assert len(base.entities) == 3 and len(trial.entities) == 4
    assert [f.predicate for f in base.facts] == ["works_at", "works_at"]
    assert base.extraction.fingerprint == trial.extraction.fingerprint == loaded.fingerprint
    assert loaded.fingerprint == _key(extractor, chunker)


def test_one_shot_input_is_read_once_and_never_changed(tiny):
    reads = []

    def feed():
        for document in tiny:
            reads.append(document.doc_id)
            yield document

    def intrusive(document, chunk):
        document.metadata["seen"] = True
        return rules(document, chunk)

    before = input_digest(tiny)
    result = extract(feed(), chunker=sentences, extractor=intrusive)

    assert reads == [d.doc_id for d in tiny]
    assert input_digest(tiny) == before == input_digest(result.documents)
    stream = feed()
    extract(stream, chunker=sentences, extractor=rules)
    with pytest.raises(ValueError, match="only once"):
        extract(stream, chunker=sentences, extractor=rules)


def test_transforms_run_in_order_before_chunking(tiny):
    def step(name):
        def transform(document):
            document.metadata.setdefault("steps", []).append(name)
            return document

        return transform

    result = extract(tiny, transforms=(step("a"), step("b")), chunker=sentences, extractor=rules)
    assert [d.metadata["steps"] for d in result.documents] == [["a", "b"]] * 2
    assert all("steps" not in d.metadata for d in tiny)
    assert len(result.candidates) == 2


@pytest.mark.parametrize(
    ("transform", "error", "message"),
    [
        (lambda d: replace(d, content=d.content.upper()), ValueError, "changed the ID, text"),
        (lambda d: replace(d, doc_id="new"), ValueError, "changed the ID, text"),
        (lambda d: replace(d, source="https://other"), ValueError, "changed the ID, text"),
        (lambda d: replace(d, metadata={"bad": object()}), ValueError, "JSON values"),
        (lambda d: None, TypeError, "must return a Document, got builtins.NoneType"),
        (lambda d: [d], TypeError, "must return a Document, got builtins.list"),
    ],
)
def test_incompatible_transforms_fail_before_extraction(tiny, transform, error, message):
    extractor = Counted(rules)
    with pytest.raises(error, match=message):
        extract(tiny, transforms=(transform,), chunker=sentences, extractor=extractor)
    assert extractor.calls == 0


def _foreign_chunk(document):
    return [make_chunk(Document("Bob works at Acme.", doc_id="elsewhere"), 0, 3)]


@pytest.mark.parametrize(
    ("chunker", "error", "message"),
    [
        (lambda d: None, TypeError, "chunker must return an iterable of Chunk"),
        (lambda d: [d], TypeError, "chunker must return Chunk records"),
        (lambda d: [replace(make_chunk(d, 0, 5), text="Wrong")], ValueError, "not a slice"),
        (lambda d: [replace(make_chunk(d, 0, 5), start=1)], ValueError, "not a slice"),
        (lambda d: [replace(make_chunk(d, 0, 5), end=999)], ValueError, "Invalid span"),
        (lambda d: [replace(make_chunk(d, 0, 5), id="chunk:1")], ValueError, "not a slice"),
        (_foreign_chunk, ValueError, "not a slice"),
    ],
)
def test_invalid_chunks_fail_before_extraction(tiny, chunker, error, message):
    extractor = Counted(rules)
    with pytest.raises(error, match=message):
        extract(tiny, chunker=chunker, extractor=extractor)
    assert extractor.calls == 0


def _person(document, start=0, end=5, external_id=None):
    return make_mention(document, start, end, "PERSON", external_id)


@pytest.mark.parametrize(
    ("extractor", "error", "message"),
    [
        (lambda d, c: None, TypeError, r"must return \(mentions, candidates\)"),
        (lambda d, c: ([{"name": "Alice"}], []), TypeError, "must return Mention records"),
        (lambda d, c: ([], ["fact"]), TypeError, "must return Candidate records"),
        (lambda d, c: ([replace(_person(d), name="Alicia")], []), ValueError, "Invalid mention"),
        (lambda d, c: ([replace(_person(d), doc_id="x")], []), ValueError, "outside chunk"),
        (lambda d, c: ([_person(d, 9, 14)], []), ValueError, "outside chunk"),
        (
            lambda d, c: ([_person(d)], [Candidate("?", "knows", "?", c.id, 0, 5)]),
            ValueError,
            "Unknown candidate endpoint",
        ),
        (
            lambda d, c: ([_person(d)], [Candidate("?", "knows", "?", "chunk:other", 0, 5)]),
            ValueError,
            "instead of",
        ),
    ],
)
def test_invalid_extractor_output_is_rejected(extractor, error, message):
    documents = [Document("Alice met Carol.", doc_id="d")]
    with pytest.raises(error, match=message):
        extract(documents, chunker=lambda d: [make_chunk(d, 0, 6)], extractor=extractor)


def test_overlapping_chunks_share_an_occurrence_but_cannot_disagree():
    def overlapping(document):
        return [make_chunk(document, 0, 20), make_chunk(document, 0, 39)]

    document = Document("Alice works at Acme. Bob works at Acme.", doc_id="d")
    result = extract([document], chunker=overlapping, extractor=rules)
    assert (len(result.chunks), len(result.mentions), len(result.candidates)) == (2, 4, 3)

    def disagree(document, chunk):
        return [_person(document, external_id=f"id:{chunk.end}")], []

    with pytest.raises(ValueError, match="Conflicting mention records"):
        extract([document], chunker=overlapping, extractor=disagree)


def test_conflicting_or_empty_documents_fail_before_any_stage(tiny):
    chunker = Counted(sentences)
    changed = replace(tiny[0], content="Alice left Acme.")
    with pytest.raises(ValueError, match="different text"):
        extract([*tiny, changed], chunker=chunker, extractor=rules)
    with pytest.raises(ValueError, match="no documents"):
        extract([], chunker=chunker, extractor=rules)
    with pytest.raises(TypeError, match="expected a Document"):
        extract(["text"], chunker=chunker, extractor=rules)
    assert chunker.calls == 0


def test_stages_must_be_callables(tiny):
    with pytest.raises(TypeError, match="transforms must be a tuple"):
        extract(tiny, transforms=tag_topic, chunker=sentences, extractor=rules)
    with pytest.raises(TypeError, match=r"callable stage, got builtins\.str"):
        extract(tiny, chunker="sentences", extractor=rules)


def test_composed_and_joint_methods_use_the_same_adapter(tiny):
    composed = compose(lambda d, c: rules(d, c)[0], lambda d, c, mentions: rules(d, c)[1])
    joint = extract(tiny, chunker=sentences, extractor=rules)
    result = extract(tiny, chunker=sentences, extractor=composed)

    assert result.fingerprint is None
    assert replace(result, fingerprint=joint.fingerprint) == joint


# ── Keys ───────────────────────────────────────────────────────


def test_known_stages_have_one_key_for_their_effective_options():
    assert _key() == _key(chunker=partial(sentences, max_words=120))
    keys = {_key(), _key(chunker=partial(sentences, max_words=5)), _key(chunker=whole)}
    assert len(keys) == 3 and None not in keys


def test_method_revision_changes_the_key(monkeypatch):
    before = _key()
    monkeypatch.setitem(checkpoint._VERSIONS, rules, "next")
    assert _key() != before


def test_seed_model_prompt_and_ontology_content_change_the_key():
    def ontology(description):
        return Ontology(entity_types={"PERSON": {"description": description}})

    settings = {"model": "m@1", "prompt": 1, "seed": 7, "ontology": ontology("a human")}
    base = _key(_declared(settings))
    assert base == _key(_declared({**settings, "ontology": ontology("a human")}))
    changes = ({"model": "m@2"}, {"prompt": 2}, {"seed": 8}, {"ontology": ontology("a name")})
    changed = {_key(_declared({**settings, **change})) for change in changes}
    assert len(changed | {base}) == 5


def test_transform_order_and_role_are_part_of_the_key():
    first, second = Counted(tag_topic, step=1), Counted(tag_topic, step=2)
    keys = [_key(transforms=t) for t in ((), (first,), (first, second), (second, first))]
    assert len(set(keys)) == 4 and None not in keys


def test_unknown_code_is_never_shareable():
    class Model:
        def __init__(self, seed):
            self.seed = seed

        def __call__(self, document, chunk):
            return (), ()

        def run(self, document, chunk):
            return (), ()

        run.cache_key = "shared by every instance"

    unknown = (
        lambda d, c: ((), ()),
        Model(1),
        Model(1).run,
        partial(Model(1), seed=2),
        compose(lambda d, c: (), lambda d, c, m: ()),
        partial(_declared("v1"), client=object()),
        partial(_declared("v1"), "positional"),
    )
    assert [_key(extractor) for extractor in unknown] == [None] * len(unknown)
    assert _key(transforms=(tag_topic,)) is None
    assert _key(chunker=lambda d: ()) is None


def test_instances_methods_and_partials_can_declare_their_identity():
    class Model:
        def __init__(self, seed):
            self.cache_key = {"seed": seed}

        def run(self, document, chunk):
            return (), ()

        def other(self, document, chunk):
            return (), ()

    assert _key(Model(1).run) == _key(Model(1).run)
    assert len({_key(Model(1).run), _key(Model(2).run), _key(Model(1).other)}) == 3

    method = _declared("v1")
    assert _key(partial(method, seed=1)) != _key(partial(method, seed=2))
    adapter = partial(method, client=object())
    adapter.cache_key = {"model": "m@1"}
    assert _key(adapter) is not None


@pytest.mark.parametrize("value", [object(), {"model": object()}, {1: "a"}, {"x": float("nan")}])
def test_a_declared_key_must_be_json(value):
    with pytest.raises(ValueError, match="cache_key of .*_declared.*must be JSON data"):
        _key(_declared(value))


def test_fresh_processes_agree_on_the_key():
    code = (
        "from functools import partial\n"
        "from kglab.pipelines.checkpoint import preparation_key, rules, sentences\n"
        "chunker = partial(sentences, max_words=9)\n"
        "print(preparation_key(chunker=chunker, extractor=rules))\n"
    )
    outputs = {
        subprocess.run(
            [sys.executable, "-c", code],
            cwd=ROOT,
            env={**os.environ, "PYTHONHASHSEED": seed},
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        for seed in ("1", "2")
    }
    assert outputs == {_key(chunker=partial(sentences, max_words=9))}


# ── Credentials ────────────────────────────────────────────────


@pytest.mark.parametrize(
    "name", ["api_key", "OPENAI_API_KEY", "token", "hf-token", "password", "client_secret"]
)
def test_credentials_do_not_change_the_key_or_reach_the_file(tmp_path, tiny, name):
    method = _declared("v1")
    for with_secret, rotated in (
        (_declared({"model": "m", name: SECRET}), _declared({"model": "m", name: "other"})),
        (partial(method, **{name: SECRET}), partial(method, **{name: "other"})),
    ):
        assert _key(with_secret) == _key(rotated) is not None

    path = save_extraction(
        extract(tiny, chunker=sentences, extractor=_declared({name: SECRET})), tmp_path / "e.json"
    )
    assert SECRET not in path.read_text(encoding="utf-8")


@pytest.mark.parametrize("name", ["max_tokens", "pad_token", "tokenizer", "seed"])
def test_settings_that_resemble_credentials_still_count(name):
    assert _key(_declared({name: "a"})) != _key(_declared({name: "b"}))


def test_an_ontology_type_named_like_a_credential_still_counts():
    def ontology(description):
        return {"ontology": Ontology(entity_types={"PASSWORD": {"description": description}})}

    assert _key(_declared(ontology("a"))) != _key(_declared(ontology("b")))


def test_errors_and_reasons_never_show_option_values(tiny, frozen):
    unknown = partial(lambda d, c, **options: None, api_key=SECRET, client=object())
    reason = rejection_reason(frozen, tiny, chunker=sentences, extractor=unknown)
    with pytest.raises(TypeError) as wrong_type:
        extract(tiny, chunker=sentences, extractor=unknown)
    with pytest.raises(ValueError, match="JSON data") as wrong_key:
        _key(_declared({"client": {SECRET: object()}}))
    for text in (reason, str(wrong_type.value), str(wrong_key.value)):
        assert SECRET not in text


# ── Reuse ──────────────────────────────────────────────────────


def test_only_the_same_method_and_input_can_reuse_an_extraction(tiny, frozen):
    def reason(documents=tiny, saved=frozen, extractor=rules, chunker=sentences):
        return rejection_reason(saved, documents, chunker=chunker, extractor=extractor)

    assert reason() is None
    assert reason(iter(tiny)) is None

    same_size = replace(tiny[0], content=tiny[0].content.replace("Alice", "Alina"))
    assert len(same_size.content) == len(tiny[0].content)
    other_url = replace(tiny[0], source="https://elsewhere")
    for documents in ([same_size, tiny[1]], [other_url, tiny[1]], tiny[::-1], tiny[:1]):
        assert "documents differ" in reason(documents)

    assert "used different transforms" in reason(chunker=whole)
    assert "Declare a cache_key" in reason(extractor=lambda d, c: ((), ()))
    assert "could not be identified" in reason(saved=replace(frozen, fingerprint=None))


def test_two_unknown_producers_are_not_equal_but_an_explicit_file_still_loads(tmp_path, tiny):
    def custom(document, chunk):
        return rules(document, chunk)

    saved = extract(tiny, chunker=sentences, extractor=custom)
    loaded = load_extraction(save_extraction(saved, tmp_path / "custom.json"))

    assert loaded == saved and loaded.fingerprint is None
    assert rejection_reason(loaded, tiny, chunker=sentences, extractor=custom) is not None
    assert len(assemble(loaded, exact(loaded.mentions)).facts) == 2


def test_reuse_compares_transformed_documents_without_chunking(tiny):
    transform, chunker, extractor = Counted(tag_topic), Counted(sentences), Counted(rules)
    stages = {"transforms": (transform,), "chunker": chunker, "extractor": extractor}
    saved = extract(tiny, **stages)

    assert input_digest(saved.documents) != input_digest(tiny)
    assert rejection_reason(saved, tiny, **stages) is None
    assert "documents differ" in rejection_reason(saved, tiny[:1], **stages)
    assert (chunker.calls, extractor.calls) == (2, 2)


# ── Files ──────────────────────────────────────────────────────


def test_file_round_trip_keeps_order_unicode_and_digests(tmp_path):
    documents = [
        Document("🎻 Zoë works at Acme.", "https://x/B", "b", metadata={"tags": ["α", None]}),
        Document("Bob founded Acme.", "https://x/a", "a", "en-GB", {"timestamp": 3}),
    ]
    saved = extract(documents, chunker=sentences, extractor=rules)
    path = save_extraction(saved, tmp_path / "new" / "extraction.json")
    record = json.loads(path.read_text(encoding="utf-8"))
    loaded = load_extraction(str(path))

    assert loaded == saved
    assert [d.doc_id for d in loaded.documents] == ["b", "a"]
    assert loaded.documents[1].metadata == {"timestamp": 3}
    assert record["schema_version"] == 1
    assert record["fingerprint"] == _key()
    assert record["input_digest"] == input_digest(documents)


def test_saving_never_replaces_a_file_silently(tmp_path, frozen):
    path = save_extraction(frozen, tmp_path / "e.json")
    before = path.read_bytes()
    with pytest.raises(FileExistsError):
        save_extraction(frozen, path)
    invalid = replace(frozen, chunks=())
    with pytest.raises(ValueError, match="Unknown chunk"):
        save_extraction(invalid, path, overwrite=True)
    with pytest.raises(TypeError, match="Expected an Extraction"):
        save_extraction(assemble(frozen, exact(frozen.mentions)), path, overwrite=True)
    assert path.read_bytes() == before
    save_extraction(replace(frozen, fingerprint=None), path, overwrite=True)
    assert load_extraction(path).fingerprint is None
    assert [p.name for p in tmp_path.iterdir()] == ["e.json"]


def _drop_candidate(record):
    record["candidates"].pop()


def _change_predicate(record):
    record["candidates"][0]["predicate"] = "founded"


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda r: r.update(schema_version=2), "Unsupported schema version 2"),
        (lambda r: r.pop("schema_version"), "Unsupported schema version"),
        (lambda r: r.update(extra=1), "Invalid extraction fields"),
        (lambda r: r["documents"].reverse(), "input digest mismatch"),
        (lambda r: r["documents"][0].update(source="x"), "input digest mismatch"),
        (lambda r: r["chunks"][0].update(text="Alina works at Acme."), "Invalid chunk"),
        (lambda r: r["mentions"][0].update(name="Alina"), "Invalid mention"),
        (_change_predicate, "record digest mismatch"),
        (_drop_candidate, "record digest mismatch"),
        (lambda r: r.update(fingerprint="0" * 64), "record digest mismatch"),
        (lambda r: r.pop("record_digest"), "record digest mismatch"),
    ],
)
def test_changed_files_are_rejected(tmp_path, frozen, change, message):
    path = save_extraction(frozen, tmp_path / "e.json")
    record = json.loads(path.read_text(encoding="utf-8"))
    change(record)
    path.write_text(json.dumps(record), encoding="utf-8")
    with pytest.raises(ValueError, match=f"e.json: cannot load.*{message}"):
        load_extraction(path)


def test_missing_truncated_and_foreign_files_are_rejected(tmp_path, frozen):
    with pytest.raises(FileNotFoundError):
        load_extraction(tmp_path / "missing.json")
    path = save_extraction(frozen, tmp_path / "e.json")
    snapshot = to_record(assemble(frozen, exact(frozen.mentions)))
    contents = (path.read_bytes()[:-20], b"", b"\xff\xfe", b"[]", json.dumps(snapshot).encode())
    for content in contents:
        path.write_bytes(content)
        with pytest.raises(ValueError, match="cannot load this extraction"):
            load_extraction(path)


def test_result_is_a_plain_validated_extraction(frozen):
    assert type(frozen) is Extraction
    assert to_record(frozen)["input_digest"] == input_digest(datasets.tiny().documents)


@pytest.mark.parametrize("new_metadata", [{}, {"url": "https://example.test/changed"}])
def test_transform_cannot_discard_the_input_url(tiny, new_metadata):
    doc = replace(tiny[0], metadata={"url": "https://example.test/original"})

    def rewrite(item):
        item.metadata = new_metadata
        return item

    with pytest.raises(ValueError, match="changed the source URL"):
        extract([doc], transforms=(rewrite,), chunker=sentences, extractor=rules)
    assert doc.metadata["url"] == "https://example.test/original"


def test_joint_extractor_cannot_borrow_endpoints_from_an_overlapping_chunk():
    doc = Document("Alice works at Acme. Bob works at Beta.", doc_id="d")

    def chunks(d):
        return make_chunk(d, 0, 20), make_chunk(d, 0, len(d.content))

    def incomplete(d, c):
        found, claims = rules(d, c)
        return (found if c.end == 20 else found[2:]), claims

    with pytest.raises(ValueError, match="Unknown candidate endpoint"):
        extract([doc], chunker=chunks, extractor=incomplete)


@pytest.mark.parametrize("bad", ["", b"", {}])
def test_empty_non_record_containers_are_not_abstentions(tiny, bad):
    with pytest.raises(TypeError, match="Mention"):
        extract(tiny, chunker=whole, extractor=lambda *_: (bad, ()))


def test_composed_validation_reuses_the_document_revision(monkeypatch):
    import hashlib

    original = hashlib.sha256

    def full_text_hashes(count):
        raw = "Alice works at Acme. " * count
        content = raw.encode()
        calls = 0

        def counted(data=b"", **kwargs):
            nonlocal calls
            if data == content:
                calls += 1
            return original(data, **kwargs)

        monkeypatch.setattr(hashlib, "sha256", counted)
        adapter = compose(lambda d, c: rules(d, c)[0], lambda d, c, m: rules(d, c)[1])
        result = extract([Document(raw, doc_id="s")], chunker=sentences, extractor=adapter)
        assert len(result.candidates) == count
        return calls

    assert full_text_hashes(32) == full_text_hashes(4)


def test_nested_credentials_do_not_invalidate_semantic_options():
    def model(secret, seed):
        return _declared({"models": [{"seed": seed, "client": {"api_key": secret}}]})

    assert _key(model("first", 1)) == _key(model("second", 1))
    assert _key(model("first", 1)) != _key(model("first", 2))


def test_plain_ontology_field_names_affect_preparation():
    def stage(rev):
        return _declared({"ontology": {"attributes": {"TOKEN": ["name", rev]}}})

    assert _key(stage("v1")) != _key(stage("v2"))


def test_duplicate_checkpoint_keys_cannot_override_a_verified_record(tmp_path, tiny):
    artifact = extract(tiny, chunker=sentences, extractor=rules)
    path = save_extraction(artifact, tmp_path / "checkpoint.json")
    path.write_text('{"fingerprint":"other",' + path.read_text()[1:])
    with pytest.raises(ValueError, match="Duplicate JSON field"):
        load_extraction(path)
