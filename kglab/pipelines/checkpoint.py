"""Extract once, save the result, and replay it with as many resolvers as needed.

``extract`` runs three kinds of stage, each a plain callable::

    transform(document) -> Document          # preserve ID, text, source and input URL
    chunker(document) -> iterable of Chunk
    extractor(document, chunk) -> (mentions, candidates)

A joint method and ``compose(entities, relations)`` use the same extractor call::

    frozen = extract(documents, chunker=sentences, extractor=rules)
    save_extraction(frozen, "extraction.json")
    frozen = load_extraction("extraction.json")   # no stage runs again

A loaded extraction can always be used explicitly. Automatic sharing also needs
proof that the saved work is what a request would produce. ``rejection_reason``
checks that, using ``preparation_key`` and the ordered input.

**Preparation keys.** ``preparation_key`` identifies the transforms in order, the
chunker and the extractor, with their versions and options. It does not depend on
the documents, the resolver or the store. It is ``None``, which never equals
another request, unless every stage is one of these:

* A KGLab stage: ``sentences``, ``whole`` or ``rules``.
* A callable with a ``cache_key``. This is JSON data that covers everything able to
  change the output, such as the model and prompt revisions, seed and ontology::

      extractor = compose(people, employment)
      extractor.cache_key = {"model": "ner@4f2a", "prompt": 3, "ontology": ontology}

  An ``Ontology`` is replaced by its content. If instances of a class have options,
  build ``cache_key`` from them in ``__init__`` or a property. A constant on the
  class declares that all of its instances are equivalent. A bound method uses the
  ``cache_key`` of its instance.
* A ``functools.partial`` of either, with JSON or ``Ontology`` keyword options. Those
  options are part of the key. For any other option, set ``cache_key`` on the partial.

Credentials do not belong in a ``cache_key``. As a safeguard, options named
like one (``api_key``, ``token``, ``password``, ``client_secret`` and similar) are left
out at every nesting level outside ontologies. Avoid those names for settings that
change the output. Only a digest of the stage options is written to a checkpoint.

**Known limitations.**

* The versions of ``sentences`` and ``whole`` are declared here in ``_VERSIONS``, not
  beside the chunkers in ``kglab.preprocess.local``. Anyone who changes the output of a
  chunker must raise its version here. Otherwise outdated extractions look reusable.
* A declared ``cache_key`` is trusted. If it omits something that changes the output,
  different methods share a key and the wrong extraction can be reused without an error.
* The digests in a saved file detect damage and accidental edits. They are not
  signatures and do not protect against deliberate forgery.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Iterable, Mapping
from dataclasses import asdict, replace
from functools import partial
from pathlib import Path
from types import MethodType
from typing import Any, TypeAlias, cast

from kglab._shared.config import Ontology
from kglab._shared.identity import exact_digest
from kglab._shared.records import (
    SCHEMA_VERSION,
    Candidate,
    Chunk,
    Extraction,
    Mention,
    _metadata,
    from_record,
    input_digest,
    make_chunk,
    to_record,
    unique_fields,
    validate,
)
from kglab._shared.types import Document
from kglab.data.local import read_documents
from kglab.kg_build.extract.local import RULES_VERSION, _check_mentions, _records, rules
from kglab.kg_export.snapshot import _write_json
from kglab.preprocess.local import sentences, whole

Transform: TypeAlias = Callable[[Document], Document]
Chunker: TypeAlias = Callable[[Document], Iterable[Chunk]]
Extractor: TypeAlias = Callable[[Document, Chunk], tuple[Iterable[Mention], Iterable[Candidate]]]

#: Raise a chunker's version whenever it can return different chunks for the same document.
_VERSIONS: dict[Callable, str] = {sentences: "1", whole: "1", rules: RULES_VERSION}

# Names such as max_tokens, pad_token and tokenizer are ordinary settings.
_CREDENTIAL = re.compile(
    r"(?:.*_)?(?:api_?key|password|passwd|private_key|secret(?:_.*)?)"
    r"|(?:(?:access|api|auth|bearer|hf|refresh)_)?token|credentials?|authorization"
)


# ── Identity ───────────────────────────────────────────────────


def _name(stage: Any) -> str:
    """Name a stage without its repr, which can contain option values."""
    if isinstance(stage, partial):
        return _name(stage.func)
    if isinstance(stage, MethodType):
        owner = stage.__self__
        return f"{_name(owner if isinstance(owner, type) else type(owner))}.{stage.__name__}"
    named = stage if hasattr(stage, "__qualname__") else type(stage)
    return f"{named.__module__}.{named.__qualname__}"


def _plain(value: Any, *, ontology: bool = False) -> Any:
    if type(value) is Ontology:
        # A domain type can be named PASSWORD or TOKEN. All ontology fields matter.
        value, ontology = asdict(value), True
    if isinstance(value, Mapping):
        return {
            key: _plain(item, ontology=ontology or key == "ontology")
            for key, item in value.items()
            if ontology or not _CREDENTIAL.fullmatch(str(key).casefold().replace("-", "_"))
        }
    if isinstance(value, list | tuple):
        return [_plain(item, ontology=ontology) for item in value]
    return value


def _settings(value: Any) -> Any:
    """Preserve semantic options and drop credentials before computing a key."""
    value = _plain(value)
    _metadata(value)
    return value


def _identity(stage: Any) -> dict[str, Any] | None:
    """Describe a stage by name, declared version and options, or None if it is unknown."""
    version = next((v for known, v in _VERSIONS.items() if known is stage), None)
    if version is not None:
        defaults = stage.__kwdefaults__ or {}
        return {"method": _name(stage), "key": version, "options": dict(defaults)}

    # Attributes of a method's function are shared by instances that may differ.
    owner = stage.__self__ if isinstance(stage, MethodType) else stage
    declared = getattr(owner, "cache_key", None)
    if declared is not None:
        try:
            key = _settings(declared)
        except ValueError as exc:
            raise ValueError(f"cache_key of {_name(stage)} must be JSON data: {exc}") from exc
        return {"method": _name(stage), "key": key, "options": {}}

    if isinstance(stage, partial) and not stage.args:
        inner = _identity(stage.func)
        if inner is None:
            return None
        try:
            options = _settings(stage.keywords)
        except ValueError:
            return None
        return {**inner, "options": {**inner["options"], **options}}
    return None


def _stages(transforms: Any, chunker: Any, extractor: Any) -> tuple[Any, ...]:
    if not isinstance(transforms, tuple | list):
        raise TypeError(f"transforms must be a tuple of callables, got {_name(type(transforms))}")
    stages = (*transforms, chunker, extractor)
    for stage in stages:
        if not callable(stage):
            raise TypeError(f"Expected a callable stage, got {_name(type(stage))}")
    return stages


def preparation_key(
    *, transforms: tuple[Transform, ...] = (), chunker: Chunker, extractor: Extractor
) -> str | None:
    """Return a stable digest of the preparation method, or None if a stage is unknown.

    Equal strings mean the same method with the same settings, in any process. None
    disallows automatic sharing, even with another None. See the module documentation
    for how a custom stage declares its ``cache_key``.

    Raises:
        TypeError: If a stage is not callable.
        ValueError: If a declared ``cache_key`` is not JSON data.
    """
    identities = [_identity(stage) for stage in _stages(transforms, chunker, extractor)]
    if None in identities:
        return None
    *before, chunking, extraction = identities
    return exact_digest(
        {
            "schema_version": SCHEMA_VERSION,
            "transforms": before,
            "chunker": chunking,
            "extractor": extraction,
        }
    )


def rejection_reason(
    extraction: Extraction,
    documents: Iterable[Document],
    *,
    transforms: tuple[Transform, ...] = (),
    chunker: Chunker,
    extractor: Extractor,
) -> str | None:
    """Explain why *extraction* cannot stand in for this request, or return None if it can.

    The chunker and extractor are not called. Transforms run, once the keys match,
    because the extraction stores transformed documents. A generator is consumed.
    """
    stages = _stages(transforms, chunker, extractor)
    key = preparation_key(transforms=transforms, chunker=chunker, extractor=extractor)
    if key is None:
        unknown = ", ".join(_name(stage) for stage in stages if _identity(stage) is None)
        return f"the requested stages cannot be identified. Declare a cache_key for {unknown}"
    if extraction.fingerprint is None:
        return "the saved extraction was made by stages that could not be identified"
    if extraction.fingerprint != key:
        return (
            "the saved extraction used different transforms, chunker, extractor or options "
            f"(saved key {extraction.fingerprint[:12]}, requested {key[:12]})"
        )
    if input_digest(_prepare(documents, transforms)) != input_digest(extraction.documents):
        return (
            "the documents differ from the saved ones in number, order, ID, text, source, "
            "language or metadata"
        )
    return None


# ── Extraction ─────────────────────────────────────────────────


def _transform(document: Document, transforms: Iterable[Transform]) -> Document:
    kept = document.doc_id, document.content, document.source
    original_url = document.metadata.get("url")
    for transform in transforms:
        document = transform(document)
        if not isinstance(document, Document):
            raise TypeError(
                f"{_name(transform)} must return a Document, got {_name(type(document))}"
            )
        if (document.doc_id, document.content, document.source) != kept:
            raise ValueError(
                f"{_name(transform)} changed the ID, text or source of document {kept[0]!r}. "
                "Offsets must refer to the original, so change the documents before extraction"
            )
        if original_url is not None and (
            not isinstance(document.metadata, dict) or document.metadata.get("url") != original_url
        ):
            raise ValueError(f"{_name(transform)} changed the source URL of document {kept[0]!r}")
    return document


def _prepare(
    documents: Iterable[Document], transforms: Iterable[Transform]
) -> tuple[Document, ...]:
    """Check every input before the first transform, and every output after the last."""
    originals = tuple(read_documents(documents))
    if not transforms:
        return originals
    return tuple(read_documents(_transform(document, transforms) for document in originals))


def _extract_chunk(
    extractor: Extractor, document: Document, chunk: Chunk
) -> tuple[tuple[Mention, ...], tuple[Candidate, ...]]:
    """Call a joint or composed extractor and check that it stays within its chunk."""
    result = extractor(document, chunk)
    if not isinstance(result, tuple) or len(result) != 2:
        raise TypeError(
            f"{_name(extractor)} must return (mentions, candidates), got {_name(type(result))}"
        )
    mentions = _records(result[0], Mention, "extractor")
    candidates = _records(result[1], Candidate, "extractor")
    _check_mentions(mentions, chunk)
    ids = {m.id for m in mentions}
    for candidate in candidates:
        if candidate.chunk_id != chunk.id:
            raise ValueError(f"Candidate cites {candidate.chunk_id!r} instead of {chunk.id!r}")
        for key in (candidate.subject, candidate.object):
            if key not in ids:
                raise ValueError(f"Unknown candidate endpoint {key!r} in chunk {chunk.id!r}")
    return mentions, candidates


def extract(
    documents: Iterable[Document],
    *,
    transforms: tuple[Transform, ...] = (),
    chunker: Chunker,
    extractor: Extractor,
) -> Extraction:
    """Validate, transform, chunk and extract, calling the extractor once per chunk.

    *documents* is read once, so a generator works. All documents are checked and
    chunked before the first extractor call, which may be expensive. The caller's
    documents are never changed. The result's ``fingerprint`` is the
    :func:`preparation_key`.

    Raises:
        TypeError: If a stage is not callable or returns the wrong type.
        ValueError: If the input is empty or invalid, a transform changes an ID, text
            or source, or a record conflicts with another or does not match its source.
    """
    _stages(transforms, chunker, extractor)
    fingerprint = preparation_key(transforms=transforms, chunker=chunker, extractor=extractor)
    prepared = _prepare(documents, transforms)

    work: list[tuple[Document, tuple[Chunk, ...]]] = []
    for original in prepared:
        # A stage that edits its argument must not change the checkpoint.
        document = replace(original)
        chunks = _records(chunker(document), Chunk, "chunker")
        for chunk in chunks:
            if chunk != make_chunk(document, chunk.start, chunk.end):
                raise ValueError(
                    f"Chunk {chunk.id!r} is not a slice of document {document.doc_id!r}"
                )
        work.append((document, chunks))

    mentions: dict[str, Mention] = {}
    candidates: list[Candidate] = []
    for document, chunks in work:
        for chunk in chunks:
            found, claims = _extract_chunk(extractor, document, chunk)
            for mention in found:
                # Overlapping chunks may report one occurrence twice, but must agree on it.
                if mentions.setdefault(mention.id, mention) != mention:
                    raise ValueError(f"Conflicting mention records for {mention.id!r}")
            candidates += claims

    extraction = Extraction(
        prepared,
        tuple(chunk for _, chunks in work for chunk in chunks),
        tuple(mentions.values()),
        tuple(candidates),
        fingerprint,
    )
    validate(extraction)
    return extraction


# ── Files ──────────────────────────────────────────────────────


def save_extraction(extraction: Extraction, path: str | Path, *, overwrite: bool = False) -> Path:
    """Validate and atomically save an extraction as JSON.

    The file holds the schema version, the preparation fingerprint, a digest of the
    ordered documents and a digest of the whole record. The documents are stored in
    full, including their metadata.

    Raises:
        FileExistsError: If *path* exists and *overwrite* is false.
    """
    if not isinstance(extraction, Extraction):
        raise TypeError(f"Expected an Extraction, got {_name(type(extraction))}")
    record = to_record(extraction)
    record["record_digest"] = exact_digest(record)
    return _write_json(record, Path(path), overwrite=overwrite)


def load_extraction(path: str | Path) -> Extraction:
    """Load an extraction, recomputing its source references and both digests.

    The digests detect damage and accidental edits. They are not signatures.

    Raises:
        FileNotFoundError: If *path* does not exist.
        ValueError: If the file is not JSON, has another schema or was changed.
    """
    data = Path(path).read_bytes()
    try:
        record = json.loads(data, object_pairs_hook=unique_fields)
        if not isinstance(record, dict):
            raise ValueError("expected a JSON object")
        digest = record.pop("record_digest", None)
        extraction = cast(Extraction, from_record(Extraction, record))
        if digest != exact_digest(record):
            raise ValueError("Extraction record digest mismatch")
    except ValueError as exc:
        raise ValueError(f"{path}: cannot load this extraction: {exc}") from exc
    return extraction


__all__ = [
    "extract",
    "load_extraction",
    "preparation_key",
    "rejection_reason",
    "save_extraction",
]
