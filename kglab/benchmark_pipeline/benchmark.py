"""Benchmark facade — namespace for all benchmark modules.

Usage::

    from kglab.benchmark_pipeline import Benchmark
    from kglab.pipelines import Baseline, Semantic
    from kglab._shared.stage_config import ResolutionConfig

    # Each benchmark scores the gold dataset BUNDLED with the library by
    # default — no paths to set. Pass ``dataset=...`` to use other gold.

    # Dedup benchmark
    result = Benchmark.Dedup().run(
        pipelines={"surface": Baseline(), "semantic": Semantic()}
    )

    # Resolution benchmark
    result = Benchmark.Resolution().run(
        pipelines={
            "string": Baseline(),
            "embed": Baseline(resolution=ResolutionConfig(method="embedding")),
            "semantic": Semantic(),
        }
    )

    # Chunking benchmark — runs the semantic chunker of Baseline with each budget.
    result = Benchmark.Chunking().run(
        pipelines={"short": Baseline(chunk_target_tokens=100), "long": Baseline()}
    )

Each ``run(...)`` returns a ``StageResult`` — ``print(result)`` renders a
readable per-pipeline report.

**What is run.** Only the method that the pipeline itself would run is ever scored:

===========  ==============================  ===========================  ================
Stage        Callable on the pipeline        Without that callable        Gold it needs
===========  ==============================  ===========================  ================
Chunking     ``chunker(document)``           ``Baseline.preprocess``, or  entity names or
                                             a declared ``chunk_method``  ``boundaries``
Extraction   ``extractor(document, chunk)``  ``Baseline`` extraction      entity offsets
Resolution   ``resolver(mentions)``          ``Baseline.build_kg``        ``mentions`` for
                                             resolution                   a callable
Dedup        none                            ``Baseline.preprocess``, or  text pairs
                                             ``doc_dedup_method``
Quality      none                            ``Baseline.preprocess``      labeled texts
===========  ==============================  ===========================  ================

The callables are the ``chunker``, ``extractor`` and ``resolver`` fields of a recipe, so a
recipe can be passed as it is. A method is declared in ``preprocess_summary``, along with
all of its settings, by a subclass that overrides ``preprocess()``.

For any other pipeline the entry is ``{"status": "unsupported", "reason": ...}``. It has
no metrics, so read them with ``.get``. This includes objects that only have ``build``,
such as imported predictions. Compare those as whole graphs with
``kglab.benchmark_pipeline.paired`` instead. No stage method accepts labels.

**Known limitations.**

* The callables are found by name. A subclass that declares a method in
  ``preprocess_summary`` is trusted, and its result has ``method_source="declared"``.
* A stage is run alone on the raw gold texts, without the cleaning, filtering or chunking
  that would come before it in the pipeline.
* Legacy extractors return names without offsets. They are located in the text with a
  preference for gold spans, which can raise their score. See ``span_source``.
* ``Baseline`` chunks and deduplicates with an embedding model. Its chunking and dedup
  benchmarks therefore need ``uv sync --extra embeddings``, and raise an error without it.
* Token budgets count whitespace-separated words, not the tokens of any model.
* If every pipeline is unsupported or undefined, ``StageResult.best_pipeline()`` still
  returns the first name. Check ``headline(name)`` for ``None`` first.
"""

from kglab.benchmark_pipeline.chunking import ChunkingRunner
from kglab.benchmark_pipeline.dedup import DedupRunner
from kglab.benchmark_pipeline.extraction import ExtractionRunner
from kglab.benchmark_pipeline.quality import QualityFilterRunner
from kglab.benchmark_pipeline.rag import RAGRunner
from kglab.benchmark_pipeline.resolution import ResolutionRunner


class Benchmark:
    """Namespace for all benchmark modules.

    Each module tests one pipeline stage against a gold dataset.
    Every module takes pipeline instances so you control every
    hyperparameter at construction time.

    Get an overview of all benchmarks::

        print(Benchmark.help())

    Get details on a specific benchmark::

        print(Benchmark.Dedup.help())
        print(Benchmark.Extraction.help())
    """

    Dedup = DedupRunner
    """Deduplication quality — precision/recall against gold duplicate pairs."""

    Chunking = ChunkingRunner
    """Entity preservation across splits, and boundary F1 if the gold has offsets."""

    Resolution = ResolutionRunner
    """Entity merging quality — cluster F1 against gold entity groups."""

    Extraction = ExtractionRunner
    """NER quality — span-level precision/recall against gold annotations."""

    Quality = QualityFilterRunner
    """Garbage detection — accuracy against gold keep/reject labels."""

    RAG = RAGRunner
    """KG retrieval quality — entity recall, relation path accuracy, chunk retrieval for RAG."""

    @classmethod
    def help(cls) -> str:
        """Return an overview of all available benchmark modules.

        Each benchmark tests one stage of a KG pipeline against a gold
        dataset.  Use ``Benchmark.<Stage>.help()`` for details on a
        specific stage.

        Example::

            print(Benchmark.help())
            print(Benchmark.Dedup.help())
        """
        return (
            "KGLab Benchmark Modules\n"
            "============================\n"
            "Six targeted benchmarks, each testing one pipeline stage\n"
            "against a gold dataset:\n\n"
            "  Benchmark.Dedup       — Document deduplication quality.\n"
            "                          Precision/recall/F1 against gold\n"
            "                          duplicate/non-duplicate pairs.\n\n"
            "  Benchmark.Chunking    — Entity preservation across chunk splits.\n"
            "                          Boundary F1 only if the gold has offsets.\n\n"
            "  Benchmark.Extraction  — Entity extraction (NER) quality.\n"
            "                          Span-level precision/recall/F1\n"
            "                          against gold entity annotations.\n\n"
            "  Benchmark.Resolution  — Entity resolution (merging) quality.\n"
            "                          Cluster F1 against gold entity groups.\n\n"
            "  Benchmark.Quality     — Content quality filter accuracy.\n"
            "                          Accuracy/precision/recall against\n"
            "                          gold keep/reject labels.\n\n"
            "  Benchmark.RAG         — KG retrieval quality for RAG.\n"
            "                          Entity recall@k, relation path accuracy,\n"
            "                          and chunk retrieval against gold QA pairs.\n\n"
            "A pipeline whose stage cannot be run alone is reported as\n"
            "unsupported, with the reason and without metrics.\n\n"
            "Usage:\n"
            '  result = Benchmark.<Stage>(dataset="gold.jsonl").run(\n'
            '      pipelines={"label": MyPipeline()}\n'
            "  )\n\n"
            "For details on a specific benchmark, call its help() method:\n"
            "  print(Benchmark.Dedup.help())\n"
        )
