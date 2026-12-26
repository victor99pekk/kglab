"""Hyperlink-based document-to-document relation extraction.

Reads canonical ``metadata["outgoing_urls"]`` (populated by
:func:`~kglab.preprocess.link.normalize.normalize_links`) and
matches them against other documents' ``metadata["url"]``.
"""

import logging
from typing import Any
from urllib.parse import unquote, urlsplit

from kglab._shared import Document
from kglab.kg_build.extract.document_relation._base import (
    DocTriple,
    DocumentRelationExtractor,
)
from kglab.kg_build.extract.document_relation._helpers import (
    doc_entity_id,
    make_document_entities,
)

logger = logging.getLogger(__name__)


class HyperlinkExtractor(DocumentRelationExtractor):
    """Extract ``hyperlinks_to`` relations by matching ``outgoing_urls`` on
    each document to other documents' canonical URLs.

    Requires that :func:`~kglab.preprocess.link.normalize.normalize_links`
    has been run during preprocessing — this populates the canonical
    ``metadata["outgoing_urls"]`` field from either structured input fields
    or content parsing.
    """

    def extract(self, documents: list[Document]) -> tuple[list[dict[str, Any]], list[DocTriple]]:
        doc_entities = make_document_entities(documents)
        url_index = _build_url_index(documents)
        triples: list[DocTriple] = []

        for doc in documents:
            subject_id = doc_entity_id(doc)
            outgoing_urls: list[str] = doc.metadata.get("outgoing_urls", [])
            for url in outgoing_urls:
                normalized = _normalize_url(url)
                if normalized not in url_index:
                    continue
                target_id = url_index[normalized]
                if target_id is None:
                    raise ValueError(
                        f"Ambiguous hyperlink from {doc.doc_id!r} matches multiple documents"
                    )
                if target_id != subject_id:
                    triples.append((subject_id, "hyperlinks_to", target_id, url, doc.doc_id))

        logger.info("[HyperlinkExtractor] %d docs, %d hyperlinks", len(documents), len(triples))
        return doc_entities, triples


def _build_url_index(documents: list[Document]) -> dict[str | tuple[str, ...], str | None]:
    """Retain collisions so lookup never depends on which document was last."""
    index: dict[str | tuple[str, ...], str | None] = {}
    for doc in documents:
        target = doc_entity_id(doc)
        for url in (doc.metadata.get("url"), doc.doc_id if doc.doc_id.startswith("http") else None):
            if url:
                key = _normalize_url(url)
                if index.setdefault(key, target) != target:
                    index[key] = None
    return index


def _normalize_url(url: str) -> str | tuple[str, ...]:
    """Return a lookup key: strip trailing slash and fragment, lowercase the host.

    Wikipedia article URLs also treat spaces, underscores and percent encoding as
    equivalent. No other site has that rule. The key never replaces the URL itself.
    """
    parts = urlsplit(url)
    host = parts.netloc.lower()
    if host.endswith(".wikipedia.org") and parts.path.startswith("/wiki/"):
        title = unquote(parts.path.removeprefix("/wiki/").rstrip("/")).replace("_", " ")
        return parts.scheme, host, " ".join(title.split()), parts.query

    return parts._replace(netloc=host, path=parts.path.rstrip("/"), fragment="").geturl()
