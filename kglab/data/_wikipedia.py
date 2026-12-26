"""Wikipedia data — download and enrich KGLab JSONL from HuggingFace + Wikipedia API.

Provides three functions:

* ``snapshot()`` — write or reuse a repeatable sample with a provenance manifest
* ``download_wikipedia()`` — sample articles, including live connected expansion
* ``enrich_wikipedia()`` — add outgoing hyperlinks via the live Wikipedia API

All write KGLab-compliant JSONL.  The enrichment step populates a
``links`` field that the preprocess ``normalize_links`` →
``HyperlinkExtractor`` pipeline uses to create ``hyperlinks_to`` edges.
"""

from __future__ import annotations

import contextlib
import logging
import random
import re
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import quote

from kglab.data._snapshot import (
    encode_rows,
    iter_rows,
    manifest_path,
    publish,
    require_jsonl_path,
    validate,
    write_atomic,
)

logger = logging.getLogger(__name__)

# ── Download constants ────────────────────────────────────────

DEFAULT_DATASET = "wikimedia/wikipedia"
DEFAULT_SNAPSHOT = "20231101"
DEFAULT_MAX_SCAN = 10_000
DATASET_LICENSE = "CC BY-SA 3.0 / GFDL"
DATASET_URL = "https://huggingface.co/datasets/wikimedia/wikipedia"

# ── Enrich constants ──────────────────────────────────────────

REQUEST_DELAY = 0.1  # seconds between Wikipedia API calls

# Wikipedia namespace prefixes to skip during degree expansion.
# These are meta/administrative pages, not encyclopedic articles.
_DEFAULT_EXCLUDE_NAMESPACES = ["Help:", "Template:"]


# ═══════════════════════════════════════════════════════════════
# Samplers
# ═══════════════════════════════════════════════════════════════


@dataclass(frozen=True)
class RandomSampler:
    """Reservoir-sample ``count`` random articles from HuggingFace.

    Args:
        count: Number of articles to sample.
        seed: Reservoir-sampling seed (random if ``None``).
        max_scan: Maximum streamed rows to inspect.
        min_chars: Skip articles shorter than this character count.
    """

    count: int = 20
    seed: int | None = None
    max_scan: int = DEFAULT_MAX_SCAN
    min_chars: int = 200

    def __post_init__(self) -> None:
        if self.count < 1:
            raise ValueError("count must be positive")
        if self.max_scan < 1:
            raise ValueError("max_scan must be positive")
        if self.min_chars < 0:
            raise ValueError("min_chars must be non-negative")


@dataclass(frozen=True)
class SpecificSampler:
    """Fetch articles from an explicit list of Wikipedia URLs.

    Args:
        urls: List of Wikipedia article URLs.
        url_file: Path to a text file with one URL per line.
    """

    urls: list[str] | None = None
    url_file: str | Path | None = None


@dataclass(frozen=True)
class DegreeSampler:
    """Grow a connected set of articles to a target average hyperlink degree.

    Args:
        count: Number of articles to sample.
        target_degree: Target average hyperlink degree.
        max_articles: Hard cap on total articles (defaults to ``count * 5``).
        exclude_namespaces: Wikipedia namespace prefixes to skip during degree
            expansion (e.g., ``["Help:", "Template:"]``).  Defaults to
            ``["Help:", "Wikipedia:", "Template:", "File:", "Category:",
            "Portal:"]``.  Pass an empty list to include all pages.
        seed: Reservoir-sampling seed for the seed set (random if ``None``).
        max_scan: Maximum streamed rows to inspect for the seed set.
        min_chars: Skip articles shorter than this character count.
    """

    count: int = 20
    target_degree: float = 3.0
    max_articles: int | None = None
    exclude_namespaces: list[str] | None = None
    seed: int | None = None
    max_scan: int = DEFAULT_MAX_SCAN
    min_chars: int = 200

    def __post_init__(self) -> None:
        if self.count < 2:
            raise ValueError("count must be at least 2 for degree sampling")
        if self.target_degree <= 0:
            raise ValueError("target_degree must be positive")
        if self.max_scan < 1:
            raise ValueError("max_scan must be positive")
        if self.min_chars < 0:
            raise ValueError("min_chars must be non-negative")
        if self.max_articles is not None and self.max_articles < self.count:
            raise ValueError("max_articles must be >= count")


#: Union of all built-in Wikipedia samplers.
Sampler = RandomSampler | SpecificSampler | DegreeSampler


_SAMPLER_REGISTRY: dict[str, type[Sampler]] = {
    "random": RandomSampler,
    "specific": SpecificSampler,
    "degree": DegreeSampler,
}


def sampler_from_config(sampler_cfg: str | dict[str, Any] | Sampler) -> Sampler:
    """Build a Wikipedia sampler from a config block.

    Accepts a sampler instance (returned unchanged), a strategy name string
    (``"random"``, ``"specific"``, ``"degree"``), or a dict with a ``type``
    key plus the sampler's fields::

        sampler_from_config("degree")
        sampler_from_config({"type": "degree", "count": 50, "target_degree": 5.0})

    Useful for YAML-driven configs (e.g. ``BenchmarkRunner``).

    Raises:
        ValueError: If the sampler type is unknown.
        TypeError: If the config is neither a name, dict, nor sampler instance.
    """
    if isinstance(sampler_cfg, RandomSampler | SpecificSampler | DegreeSampler):
        return sampler_cfg
    if isinstance(sampler_cfg, str):
        sampler_cfg = {"type": sampler_cfg}
    if not isinstance(sampler_cfg, dict):
        raise TypeError(
            "sampler config must be a name, dict, or sampler instance — "
            f"got {type(sampler_cfg).__name__}"
        )
    sampler_type = sampler_cfg.get("type", "random")
    if sampler_type not in _SAMPLER_REGISTRY:
        raise ValueError(
            f"Unknown sampler '{sampler_type}'. Available: {', '.join(sorted(_SAMPLER_REGISTRY))}"
        )
    fields = {key: value for key, value in sampler_cfg.items() if key != "type"}
    return _SAMPLER_REGISTRY[sampler_type](**fields)


# ═══════════════════════════════════════════════════════════════
# Errors
# ═══════════════════════════════════════════════════════════════


class HuggingFaceDownloadError(RuntimeError):
    """Raised when the public Hugging Face dataset cannot be read."""


class WikipediaAPIError(RuntimeError):
    """Raised when a live Wikipedia API request is interrupted or incomplete."""


# ═══════════════════════════════════════════════════════════════
# Download
# ═══════════════════════════════════════════════════════════════


class HuggingFaceWikipediaClient:
    """Stream one Wikimedia Wikipedia language split and reservoir-sample rows."""

    def __init__(
        self,
        language: str = "en",
        snapshot: str = DEFAULT_SNAPSHOT,
        seed: int | None = None,
        max_scan: int = DEFAULT_MAX_SCAN,
        revision: str | None = None,
    ) -> None:
        if not language.isalpha() or not 2 <= len(language) <= 12:
            raise ValueError("language must be a Wikipedia language code, for example 'en' or 'vi'")
        if not snapshot.isdigit():
            raise ValueError("snapshot must be a date-like dataset version, for example '20231101'")
        if max_scan < 1:
            raise ValueError("max_scan must be positive")

        self.language = language.lower()
        self.snapshot = snapshot
        self.config = f"{snapshot}.{self.language}"
        self.seed = seed if seed is not None else random.SystemRandom().randrange(2**32)
        self.max_scan = max_scan
        self.revision = revision

    def fetch_random(
        self,
        limit: int,
        min_chars: int = 200,
        excluded_ids: set[str] | None = None,
    ) -> list[dict[str, Any]]:
        """Reservoir-sample ``limit`` usable articles from at most ``max_scan`` rows."""
        if limit < 1:
            return []
        records, _ = self._sample(limit, min_chars, excluded_ids or set())
        return records

    def _sample(
        self, limit: int, min_chars: int, excluded_ids: set[str]
    ) -> tuple[list[dict[str, Any]], dict[str, int]]:
        """Return the sample and its scan counts. The first row with an ID wins."""
        try:
            from datasets import load_dataset
        except ImportError as exc:
            raise HuggingFaceDownloadError(_MISSING_DATASETS) from exc

        records: list[dict[str, Any]] = []
        seen = set(excluded_ids)
        scanned = eligible = 0
        rng = random.Random(self.seed)
        dataset: Any = None
        rows: Any = None
        try:
            dataset = load_dataset(
                DEFAULT_DATASET,
                self.config,
                split="train",
                streaming=True,
                revision=self.revision,
            )
            rows = iter(dataset)
            for scanned, row in enumerate(rows, start=1):
                record = self.row_to_record(
                    row,
                    language=self.language,
                    snapshot=self.snapshot,
                    downloaded_at=_utc_now(),
                    min_chars=min_chars,
                )
                if record is not None and record["id"] not in seen:
                    seen.add(record["id"])
                    eligible += 1
                    if len(records) < limit:
                        records.append(record)
                    else:
                        replacement = rng.randrange(eligible)
                        if replacement < limit:
                            records[replacement] = record
                if scanned >= self.max_scan:
                    break
        except Exception as exc:
            raise HuggingFaceDownloadError(
                f"could not stream {DEFAULT_DATASET}/{self.config}; "
                f"interrupted after {scanned} rows: {exc}"
            ) from exc
        finally:
            for resource in (rows, dataset):
                _close(resource)

        if len(records) < limit:
            raise HuggingFaceDownloadError(
                f"found {len(records)} usable articles after scanning {scanned} rows "
                f"(limit {self.max_scan}); wanted {limit}. Lower min_chars or raise max_scan."
            )
        return records, {"requested": limit, "scanned": scanned, "eligible": eligible}

    @staticmethod
    def row_to_record(
        row: dict[str, Any],
        language: str,
        snapshot: str,
        downloaded_at: str,
        min_chars: int = 200,
    ) -> dict[str, Any] | None:
        """Convert one Hugging Face row to the KGLab JSONL schema."""
        raw_id = row.get("id")
        title = str(row.get("title", "")).strip()
        text = str(row.get("text", "")).strip()
        if raw_id is None or not title or not text or len(text) < min_chars:
            return None

        page_id = str(raw_id)
        url = str(row.get("url", "")).strip() or _article_url(language, title)
        return {
            "id": f"wikipedia:{language}:{page_id}",
            "text": text,
            "title": title,
            "url": url,
            "source": f"huggingface:{DEFAULT_DATASET}",
            "dataset": DEFAULT_DATASET,
            "dataset_config": f"{snapshot}.{language}",
            "language": language,
            "page_id": page_id,
            "downloaded_at": downloaded_at,
            "license": DATASET_LICENSE,
            "license_url": DATASET_URL,
            "categories": [],
            "metadata_note": "HF Wikimedia Wikipedia rows do not include Wikipedia categories.",
        }


_MISSING_DATASETS = "Missing Hugging Face Datasets. Install with: uv sync --extra data"


def _resolve_revision(revision: str | None) -> str:
    """Resolve a dataset branch, tag or commit to an exact commit SHA."""
    try:
        from huggingface_hub import HfApi
    except ImportError as exc:
        raise HuggingFaceDownloadError(_MISSING_DATASETS) from exc
    try:
        sha = HfApi().dataset_info(DEFAULT_DATASET, revision=revision, timeout=30).sha
    except Exception as exc:
        raise HuggingFaceDownloadError(
            f"could not resolve {DEFAULT_DATASET} revision {revision or 'default'!r}: {exc}"
        ) from exc
    if not sha:
        raise HuggingFaceDownloadError(f"{DEFAULT_DATASET} did not report a source revision")
    return str(sha)


def snapshot(
    path: str | Path,
    *,
    count: int,
    seed: int,
    language: str = "en",
    snapshot_id: str = DEFAULT_SNAPSHOT,
    revision: str | None = None,
    max_scan: int = DEFAULT_MAX_SCAN,
    min_chars: int = 200,
    force: bool = False,
) -> Path:
    """Write a repeatable Wikipedia sample, or reuse a matching local one offline.

    The first call streams at most ``max_scan`` rows and writes ``path`` plus
    ``<path>.manifest``. Later calls check the whole file and the request
    without a network or optional clients. The same request against the same
    source revision writes identical JSONL bytes. This function never adds live
    links; see :func:`enrich_wikipedia`.

    Args:
        path: One ``.jsonl`` file.
        count: Exact number of articles.
        seed: Reservoir-sampling seed.
        language: Wikipedia language code.
        snapshot_id: Dated Wikimedia dump, for example ``"20231101"``.
        revision: Dataset branch, tag or commit. ``None`` uses the current
            default on download and accepts any recorded revision on reuse.
        max_scan: Maximum streamed rows to inspect.
        min_chars: Skip articles shorter than this character count.
        force: Download again and replace existing files once the new sample is
            complete. A failed download keeps the existing files.

    Returns:
        The path of the validated JSONL file.

    Raises:
        SnapshotError: If local files are damaged or match a different request.
        HuggingFaceDownloadError: If the download is interrupted or too small.
    """
    target = require_jsonl_path(path)
    for name, value in (
        ("count", count),
        ("seed", seed),
        ("max_scan", max_scan),
        ("min_chars", min_chars),
    ):
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError(f"{name} must be an integer, got {value!r}")
    RandomSampler(count=count, seed=seed, max_scan=max_scan, min_chars=min_chars)
    if count > max_scan:
        raise ValueError(f"count ({count}) cannot exceed max_scan ({max_scan})")
    if revision is not None and not revision.strip():
        raise ValueError("revision must be a branch, tag or commit, or None")
    client = HuggingFaceWikipediaClient(
        language=language, snapshot=snapshot_id, seed=seed, max_scan=max_scan
    )

    request = {
        "dataset": DEFAULT_DATASET,
        "snapshot_id": snapshot_id,
        "language": client.language,
        "revision": revision,
        "count": count,
        "seed": seed,
        "max_scan": max_scan,
        "min_chars": min_chars,
    }
    if not force and (target.exists() or manifest_path(target).exists()):
        validate(target, request)
        logger.info("Reusing validated snapshot %s", target)
        return target

    client.revision = _resolve_revision(revision)
    records, counts = client._sample(count, min_chars, set())
    for record in records:
        # The download time belongs in the manifest, so equal samples have equal bytes.
        del record["downloaded_at"]
    publish(
        target,
        records,
        {
            "request": request,
            "source": {
                "dataset": DEFAULT_DATASET,
                "config": client.config,
                "split": "train",
                "revision": client.revision,
            },
            "sampling": {
                "method": "reservoir",
                "seed": seed,
                "filter": {
                    "min_chars": min_chars,
                    "require": ["id", "title", "text"],
                    "strip_whitespace": True,
                    "duplicate_ids": "keep first",
                },
            },
            "counts": {**counts, "written": len(records)},
            "language": client.language,
            "attribution": {
                "creator": "Wikipedia contributors",
                "license": DATASET_LICENSE,
                "url": DATASET_URL,
            },
            "downloaded_at": _utc_now(),
        },
    )
    logger.info("Wrote %d Wikipedia articles to %s", len(records), target)
    return target


def download_wikipedia(
    path: str | Path,
    sampler: Sampler | None = None,
    language: str = "en",
    snapshot: str = DEFAULT_SNAPSHOT,
    append: bool = False,
) -> int:
    """Download Wikipedia articles and write KGLab JSONL.

    The ``sampler`` argument controls *how* articles are picked:

    * :class:`RandomSampler` — reservoir-sample from HuggingFace (default).
    * :class:`SpecificSampler` — fetch articles from a list of URLs or a file of URLs.
    * :class:`DegreeSampler` — grow a connected set of articles to hit a target
      average hyperlink degree.

    Each sampler is a small config object with only the fields its strategy
    needs, so irrelevant options can't be passed silently.

    Args:
        path: One output ``.jsonl`` file.
        sampler: How to sample articles.  Defaults to ``RandomSampler()``.
        language: Wikipedia language code (e.g., ``"en"``).
        snapshot: HuggingFace dataset snapshot (used by ``RandomSampler`` and
            ``DegreeSampler``).
        append: Append to existing file (skip already-present IDs).

    Returns:
        Number of records written.

    Raises:
        TypeError: If ``sampler`` is not a ``RandomSampler``, ``SpecificSampler``,
            or ``DegreeSampler``.
        ValueError: If ``path`` is not one ``.jsonl`` file.
        WikipediaAPIError: If a live request is interrupted.  An existing
            output file is left unchanged.
    """
    path = require_jsonl_path(path)
    if sampler is None:
        sampler = RandomSampler()
    if isinstance(sampler, RandomSampler):
        return _download_random(
            path=path,
            sampler=sampler,
            language=language,
            snapshot=snapshot,
            append=append,
        )
    if isinstance(sampler, SpecificSampler):
        return _download_specific(path=path, sampler=sampler, append=append)
    if isinstance(sampler, DegreeSampler):
        return _download_degree_targeted(
            path=path,
            sampler=sampler,
            language=language,
            snapshot=snapshot,
        )
    raise TypeError(
        "sampler must be a RandomSampler, SpecificSampler, or DegreeSampler — "
        f"got {type(sampler).__name__}"
    )


def _download_random(
    path: str | Path,
    sampler: RandomSampler,
    language: str,
    snapshot: str,
    append: bool,
) -> int:
    """Reservoir-sample random articles from HuggingFace (original behaviour)."""
    output = Path(path)
    existing_ids = _existing_ids(output) if append and output.exists() else set()

    client = HuggingFaceWikipediaClient(
        language=language,
        snapshot=snapshot,
        seed=sampler.seed,
        max_scan=sampler.max_scan,
    )
    candidates = client.fetch_random(
        sampler.count, min_chars=sampler.min_chars, excluded_ids=existing_ids
    )

    records = []
    for record in candidates:
        if record["id"] not in existing_ids:
            existing_ids.add(record["id"])
            records.append(record)
        if len(records) == sampler.count:
            break
    if len(records) < sampler.count:
        raise HuggingFaceDownloadError(
            f"downloaded {len(records)} new articles; wanted {sampler.count}. "
            "Increase --max-scan or use a different --seed."
        )

    _write_jsonl(output, records, append=append)

    logger.info("Wrote %d Wikipedia articles to %s", len(records), output)

    return len(records)


_WIKI_URL_RE = re.compile(r"https?://([a-z]{2,12})\.wikipedia\.org/wiki/(.+)", re.IGNORECASE)


def _parse_wiki_url(url: str) -> tuple[str, str] | None:
    """Extract (language, title) from a Wikipedia URL.  Returns ``None`` on failure."""
    m = _WIKI_URL_RE.match(url.strip())
    if not m:
        return None
    lang = m.group(1).lower()
    title = m.group(2).replace("_", " ").strip()
    return lang, title


def _query_api(params: dict[str, Any], language: str, subject: str) -> dict[str, Any]:
    """Run one MediaWiki query, raising when the response is not a usable result."""
    try:
        import requests
    except ImportError as exc:
        raise ImportError(
            "Live Wikipedia requests need requests. Install with: uv sync --extra scraper"
        ) from exc

    headers = {"User-Agent": "KGLab/0.2 (https://github.com/user/kglab; research KG construction)"}
    try:
        resp = requests.get(
            f"https://{language}.wikipedia.org/w/api.php",
            params={"action": "query", "format": "json", **params},
            timeout=30,
            headers=headers,
        )
        resp.raise_for_status()
        data = resp.json()
    except Exception as exc:
        raise WikipediaAPIError(f"Wikipedia request failed for {subject}: {exc}") from exc

    # MediaWiki reports many failures in the body of an HTTP 200 response.
    if not isinstance(data, dict) or "error" in data:
        detail = data.get("error") if isinstance(data, dict) else "unexpected response"
        raise WikipediaAPIError(f"Wikipedia request failed for {subject}: {detail}")
    return data


def _fetch_article_text(title: str, language: str = "en") -> dict[str, Any] | None:
    """Fetch article text + metadata from the Wikipedia API.

    Uses ``action=query&prop=extracts|info&exintro=0&explaintext``.
    Returns a dict with ``page_id``, ``title``, ``text``, ``url``, or ``None``
    when the article does not exist.  Raises ``WikipediaAPIError`` on failure.
    """
    data = _query_api(
        {
            "prop": "extracts|info",
            "titles": title,
            "explaintext": 1,
            "exintro": 0,
            "inprop": "url",
        },
        language,
        f"article '{title}'",
    )
    pages = data.get("query", {}).get("pages", {})
    page = next(iter(pages.values()), None)
    if page is None or "missing" in page or "invalid" in page:
        logger.warning("Article not found: %s", title)
        return None

    return {
        "page_id": str(page.get("pageid", "")),
        "title": page.get("title", title),
        "text": page.get("extract", ""),
        "url": page.get("fullurl", page.get("canonicalurl", "")),
    }


def _download_specific(
    path: str | Path,
    sampler: SpecificSampler,
    append: bool,
) -> int:
    """Download articles from a list of Wikipedia URLs or a URL file."""
    if sampler.urls:
        url_list = sampler.urls
    elif sampler.url_file:
        url_list = Path(sampler.url_file).read_text(encoding="utf-8").strip().splitlines()
    else:
        raise ValueError(
            "SpecificSampler requires either 'urls' (list of URLs) or "
            "'url_file' (path to a text file with one URL per line)."
        )

    url_list = [u.strip() for u in url_list if u.strip()]
    if not url_list:
        raise ValueError("No URLs provided (empty list or file).")

    output = Path(path)
    existing_ids = _existing_ids(output) if append and output.exists() else set()

    records: list[dict[str, Any]] = []
    duplicates = 0
    for url in url_list:
        parsed = _parse_wiki_url(url)
        if not parsed:
            logger.warning("Skipping unrecognised URL: %s", url)
            continue

        url_lang, title = parsed
        article = _fetch_article_text(title, language=url_lang)
        if article is None:
            continue
        if not article["text"]:
            logger.warning("Empty text for '%s' — skipping", title)
            continue

        page_id = article["page_id"]
        record_id = f"wikipedia:{url_lang}:{page_id}"
        if record_id in existing_ids:
            logger.info("Skipping duplicate: %s", record_id)
            duplicates += 1
            continue

        existing_ids.add(record_id)
        records.append(
            {
                "id": record_id,
                "text": article["text"],
                "title": article["title"],
                "url": article["url"],
                "source": "wikipedia_api",
                "dataset": "wikipedia_api",
                "dataset_config": f"specific.{url_lang}",
                "language": url_lang,
                "page_id": page_id,
                "downloaded_at": _utc_now(),
                "license": DATASET_LICENSE,
                "license_url": DATASET_URL,
                "categories": [],
            }
        )

    if not records and not duplicates:
        raise WikipediaAPIError(
            f"none of the {len(url_list)} requested URLs returned an article; "
            f"{output} was not changed"
        )
    _write_jsonl(output, records, append=append)

    logger.info("Wrote %d specific Wikipedia articles to %s", len(records), output)
    return len(records)


def _download_degree_targeted(
    path: str | Path,
    sampler: DegreeSampler,
    language: str,
    snapshot: str,
) -> int:
    """Grow a connected set of articles to meet a target average hyperlink degree.

    1. Seed with ``count // 2`` random articles from HuggingFace.
    2. Enrich to get outgoing link titles.
    3. Compute the average degree (edges within the downloaded set / article count).
    4. Iteratively add articles that are linked from the current set until the
       target degree is met or ``max_articles`` is reached.
    """
    import time as _time

    excluded = (
        sampler.exclude_namespaces
        if sampler.exclude_namespaces is not None
        else _DEFAULT_EXCLUDE_NAMESPACES
    )
    if excluded:
        logger.info("Excluding Wikipedia namespaces: %s", excluded)

    count = sampler.count
    target_degree = sampler.target_degree
    max_articles = sampler.max_articles or count * 5

    output = Path(path)

    # Phase 1: seed with random articles
    seed_count = max(count // 2, 2)
    client = HuggingFaceWikipediaClient(
        language=language,
        snapshot=snapshot,
        seed=sampler.seed,
        max_scan=sampler.max_scan,
    )
    records = client.fetch_random(seed_count, min_chars=sampler.min_chars)

    # Phase 2: enrich to discover links
    for record in records:
        page_id = record.get("page_id", "")
        if page_id:
            titles = _fetch_outgoing_links(page_id, language=language)
            record["_linked_titles"] = titles
        _time.sleep(REQUEST_DELAY)

    # Phase 3: iterative expansion
    current_ids = {r["id"] for r in records}
    title_to_id = {r["title"]: r["id"] for r in records}

    def _compute_degree() -> float:
        """Compute average degree (edges within the set / article count)."""
        edges = 0
        for r in records:
            linked = r.get("_linked_titles") or []
            edges += sum(1 for t in linked if t in title_to_id)
        return edges / len(records) if records else 0.0

    avg_degree = _compute_degree()
    batch_size = max(5, count // 10)

    while avg_degree < target_degree and len(records) < max_articles:
        # Find candidate titles linked from current set but not yet downloaded
        candidate_scores: dict[str, int] = {}
        for r in records:
            for title in r.get("_linked_titles") or []:
                if title not in title_to_id and not _is_excluded(title, excluded):
                    candidate_scores[title] = candidate_scores.get(title, 0) + 1

        if not candidate_scores:
            logger.warning(
                "No more linked articles available; stopping at degree %.2f / %d articles",
                avg_degree,
                len(records),
            )
            break

        # Pick top candidates
        top = sorted(candidate_scores, key=candidate_scores.__getitem__, reverse=True)[:batch_size]
        new_records: list[dict[str, Any]] = []
        for title in top:
            if len(records) + len(new_records) >= max_articles:
                break

            article = _fetch_article_text(title, language=language)
            if article is None or not article["text"]:
                continue

            page_id = article["page_id"]
            record_id = f"wikipedia:{language}:{page_id}"
            if record_id in current_ids:
                continue

            record = {
                "id": record_id,
                "text": article["text"],
                "title": article["title"],
                "url": article["url"],
                "source": "wikipedia_api",
                "dataset": "wikipedia_api",
                "dataset_config": f"degree.{language}",
                "language": language,
                "page_id": page_id,
                "downloaded_at": _utc_now(),
                "license": DATASET_LICENSE,
                "license_url": DATASET_URL,
                "categories": [],
            }

            # Fetch outgoing links for the new article
            links = _fetch_outgoing_links(page_id, language=language)
            record["_linked_titles"] = links
            _time.sleep(REQUEST_DELAY)

            new_records.append(record)
            current_ids.add(record_id)
            title_to_id[article["title"]] = record_id

        if not new_records:
            logger.warning("No new articles could be fetched; stopping.")
            break

        records.extend(new_records)
        avg_degree = _compute_degree()
        logger.info(
            "Degree expansion: %d articles, avg degree %.2f (target %.2f)",
            len(records),
            avg_degree,
            target_degree,
        )

    # Convert internal linked-titles to canonical "links" field
    for r in records:
        titles = r.pop("_linked_titles", None)
        if titles is not None:
            r["links"] = [_title_to_url(t, language=language) for t in titles]

    _write_jsonl(output, records)

    logger.info(
        "Wrote %d degree-targeted articles to %s (avg degree %.2f)",
        len(records),
        output,
        avg_degree,
    )
    return len(records)


# ═══════════════════════════════════════════════════════════════
# Enrich
# ═══════════════════════════════════════════════════════════════


def _fetch_outgoing_links(page_id: str, language: str = "en") -> list[str] | None:
    """Fetch all outgoing wiki-link page titles for a Wikipedia page.

    An empty list means the page has no links.  ``None`` means the page no
    longer exists.  Interrupted pagination raises ``WikipediaAPIError`` instead
    of returning a partial list.
    """
    titles: list[str] = []
    params: dict[str, Any] = {"prop": "links", "pageids": page_id, "pllimit": "max"}
    subject = f"links of page {page_id}"

    while True:
        data = _query_api(params, language, subject)
        page = data.get("query", {}).get("pages", {}).get(str(page_id))
        if page is None:
            raise WikipediaAPIError(f"Wikipedia returned no result for {subject}")
        if "missing" in page or "invalid" in page:
            return None
        titles.extend(link["title"] for link in page.get("links", []) if link.get("title"))

        following = data.get("continue")
        if not following:
            return titles
        if all(params.get(key) == value for key, value in following.items()):
            raise WikipediaAPIError(f"Wikipedia repeated a page of results for {subject}")
        params.update(following)


def _title_to_url(title: str, language: str = "en") -> str:
    """Convert a Wikipedia page title to its full URL."""
    slug = quote(title.replace(" ", "_"), safe="()!,:;@&=+$-_.~'")
    return f"https://{language}.wikipedia.org/wiki/{slug}"


def enrich_wikipedia(
    input_path: str | Path,
    output_path: str | Path | None = None,
    language: str = "en",
    delay: float = REQUEST_DELAY,
    force: bool = False,
) -> int:
    """Add outgoing Wikipedia hyperlinks to a KGLab JSONL file.

    Reads existing JSONL records (which must have a ``page_id`` field),
    queries the Wikipedia API for outgoing links, and writes enriched
    records with a ``links`` field containing full Wikipedia URLs.

    By default, only fetches records without a ``links`` field.  An empty list
    is a completed fetch of a page with no links.  Set ``force=True`` to
    re-fetch every record.

    Args:
        input_path: Path to existing KGLab Wikipedia JSONL.
        output_path: Where to write enriched JSONL (defaults to overwriting ``input_path``).
        language: Wikipedia language code.
        delay: Seconds to wait between API requests (be polite to Wikipedia).
        force: If ``True``, re-enrich even if records already have links.

    Returns:
        Number of records enriched with links (0 if cached).

    Raises:
        WikipediaAPIError: If any record could not be fetched.  Completed
            records are saved first and the others keep their previous state.
    """
    try:
        from tqdm import tqdm
    except ImportError:

        def tqdm(x, **kw):
            return x  # type: ignore[assignment]

    inp = require_jsonl_path(input_path)
    out = require_jsonl_path(output_path) if output_path else inp

    records = list(iter_rows(inp))
    if not records:
        logger.warning("No records found in %s", inp)
        return 0

    pending = [r for r in records if force or not isinstance(r.get("links"), list)]
    if not pending:
        logger.info(
            "Skipping enrichment — all %d records already have links (use force=True to re-enrich)",
            len(records),
        )
        return 0

    logger.info("Enriching %d records with Wikipedia outgoing links...", len(pending))

    enriched_count = 0
    failures: list[WikipediaAPIError] = []
    for record in tqdm(pending, desc="Fetching links"):
        page_id = record.get("page_id")
        if not page_id:
            logger.warning("Skipping record %s — no page_id", record.get("id", "?"))
            continue

        try:
            titles = _fetch_outgoing_links(page_id, language=language)
        except WikipediaAPIError as exc:
            logger.warning("%s", exc)
            failures.append(exc)
        else:
            if titles is None:
                logger.warning("Page %s no longer exists; its links are unknown", page_id)
            else:
                record["links"] = [_title_to_url(t, language=language) for t in titles]
                enriched_count += 1

        time.sleep(delay)

    if enriched_count or out != inp:
        _write_jsonl(out, records)
    if failures:
        raise WikipediaAPIError(
            f"link enrichment incomplete: {len(failures)} of {len(pending)} records failed, "
            f"{enriched_count} saved to {out}. First error: {failures[0]}"
        ) from failures[0]

    logger.info(
        "Wrote %d enriched records to %s (%d with links)",
        len(records),
        out,
        enriched_count,
    )
    return enriched_count


# ═══════════════════════════════════════════════════════════════
# Internal helpers
# ═══════════════════════════════════════════════════════════════


def _existing_ids(path: Path) -> set[str]:
    return {str(row["id"]) for row in iter_rows(path) if row.get("id")}


def _write_jsonl(path: Path, records: list[dict[str, Any]], append: bool = False) -> None:
    """Atomically write *records*, after the existing rows when appending."""
    existing = path.read_bytes() if append and path.exists() else b""
    if existing and not existing.endswith(b"\n"):
        existing += b"\n"
    write_atomic(path, existing + encode_rows(records))


def _close(resource: Any) -> None:
    """Close a stream or dataset handle if it has one, without masking errors."""
    closer = getattr(resource, "close", None)
    if callable(closer):
        with contextlib.suppress(Exception):
            closer()


def _article_url(language: str, title: str) -> str:
    slug = quote(title.replace(" ", "_"), safe="()!,:;@&=+$-_.~'")
    return f"https://{language}.wikipedia.org/wiki/{slug}"


def _is_excluded(title: str, namespace_prefixes: list[str]) -> bool:
    """Return True if *title* starts with any excluded namespace prefix."""
    return any(title.startswith(prefix) for prefix in namespace_prefixes)


def _utc_now() -> str:
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


__all__ = [
    "HuggingFaceDownloadError",
    "HuggingFaceWikipediaClient",
    "WikipediaAPIError",
    "download_wikipedia",
    "enrich_wikipedia",
    "snapshot",
]
