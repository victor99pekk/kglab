"""Datasets, local sources and downloads — ``kglab.data``.

Four functions produce validated ``Document`` objects::

    from kglab import data as datasets

    datasets.tiny()                                              # packaged, with labels
    datasets.from_paths(["posts.jsonl"])                         # local files
    datasets.wikipedia(path="sample.jsonl", count=10, seed=7)    # online on first use
    datasets.read_documents(my_generator())                      # any other source

The first three return a ``Dataset``. A new source needs no registration.

The ``Data`` class downloads and enriches the older registered datasets.

Adding a dataset to ``Data``:

1. Write a module under ``kglab.data/`` with ``download_*`` and
   optionally ``enrich_*`` functions.
2. Add an entry to ``DATASET_REGISTRY`` below.

Usage::

    from kglab.data import Data, RandomSampler

    Data.list()
    Data.download("wikipedia", path="data/wikipedia.jsonl", sampler=RandomSampler(count=100))
"""

import json
from dataclasses import replace
from pathlib import Path

from kglab._shared.records import Dataset
from kglab.data._api import Data, DatasetEntry
from kglab.data._snapshot import manifest_path
from kglab.data._wikipedia import (
    DEFAULT_MAX_SCAN,
    DEFAULT_SNAPSHOT,
    DegreeSampler,
    RandomSampler,
    SpecificSampler,
    sampler_from_config,
    snapshot,
)
from kglab.data.local import from_paths, read_documents, tiny

#: Supported datasets.  Each key is a short name, value is a dict with:
#:
#: * ``description`` — human-readable summary
#: * ``download`` — ``"module.path:function_name"`` for downloading
#: * ``enrich`` — ``"module.path:function_name"`` for enrichment (or ``None``)
DATASET_REGISTRY: dict[str, DatasetEntry] = {
    "wikipedia": {
        "description": "Wikipedia articles from HuggingFace wikimedia/wikipedia — sampler picks how to sample",
        "download": "kglab.data._wikipedia:download_wikipedia",
        "enrich": "kglab.data._wikipedia:enrich_wikipedia",
    },
    "bench_ner": {
        "description": "CoNLL-2003 NER benchmark — TRAIN split (not a held-out evaluation)",
        "download": "kglab.data._benchmarks:download_conll_ner",
        "enrich": None,
    },
    "bench_ner_test": {
        "description": "CoNLL-2003 NER benchmark — TEST split (held-out, literature-comparable)",
        "download": "kglab.data._benchmarks:download_conll_ner_test",
        "enrich": None,
    },
    "bench_ner_wikiann": {
        "description": "wikiann NER benchmark — Wikipedia-derived, PER/ORG/LOC (TEST split)",
        "download": "kglab.data._benchmarks:download_wikiann_ner",
        "enrich": None,
    },
    "bench_ner_fewnerd": {
        "description": "FewNERD NER benchmark — coarse fine-grained types (TEST split)",
        "download": "kglab.data._benchmarks:download_fewnerd_ner",
        "enrich": None,
    },
    "bench_dedup": {
        "description": "DBLP-ACM dedup benchmark — pairwise duplicate labels",
        "download": "kglab.data._benchmarks:download_dblp_dedup",
        "enrich": None,
    },
    "bench_resolution": {
        "description": "T2D entity resolution benchmark — table-row-to-DBpedia clusters",
        "download": "kglab.data._benchmarks:download_t2d_resolution",
        "enrich": None,
    },
    "bench_quality": {
        "description": "TACRED relation extraction benchmark — gold relation triples",
        "download": "kglab.data._benchmarks:download_tacred_quality",
        "enrich": None,
    },
    "bench_rag": {
        "description": "HotpotQA RAG benchmark — multi-hop QA with supporting facts",
        "download": "kglab.data._benchmarks:download_hotpotqa_rag",
        "enrich": None,
    },
    "bench_chunking": {
        "description": "CoNLL-derived chunking benchmark — entity-span boundary integrity",
        "download": "kglab.data._benchmarks:download_conll_chunking",
        "enrich": None,
    },
}


def wikipedia(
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
) -> Dataset:
    """Return a repeatable Wikipedia sample, downloading it only on first use.

    The first call writes ``path`` and ``<path>.manifest``. Later calls with the same
    request check those files and stay offline. Links are never fetched here. To use
    them, run ``Data.enrich("wikipedia", path, output_path=other)`` and read the
    result with :func:`from_paths`.

    Args:
        path: One ``.jsonl`` file.
        count: Exact number of articles.
        seed: Sampling seed.
        language: Wikipedia language code.
        snapshot_id: Dated Wikimedia dump.
        revision: Source dataset branch, tag or commit.
        max_scan: Maximum streamed rows to inspect.
        min_chars: Skip articles shorter than this.
        force: Download again and replace existing files.

    Raises:
        SnapshotError: If local files are damaged or match a different request.
        HuggingFaceDownloadError: If the download is interrupted or too small.
    """
    target = snapshot(
        path,
        count=count,
        seed=seed,
        language=language,
        snapshot_id=snapshot_id,
        revision=revision,
        max_scan=max_scan,
        min_chars=min_chars,
        force=force,
    )
    dataset = from_paths(target, languages=(language.lower(),))
    manifest = json.loads(manifest_path(target).read_text(encoding="utf-8"))
    return replace(
        dataset,
        metadata={
            **dataset.metadata,
            "name": "wikipedia",
            "request": manifest["request"],
            "source": manifest["source"],
        },
    )


__all__ = [
    "Dataset",
    "from_paths",
    "read_documents",
    "tiny",
    "wikipedia",
    "Data",
    "DATASET_REGISTRY",
    "RandomSampler",
    "SpecificSampler",
    "DegreeSampler",
    "sampler_from_config",
]
