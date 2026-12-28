"""Build and compare knowledge graphs offline.

from kglab import Pipeline, datasets

graph = Pipeline.local().build(datasets.tiny().documents)
graph.validate()
"""

# The comparison report records the package version.
__version__ = "0.1.0"

from kglab import benchmark_pipeline as benchmark
from kglab import data as datasets
from kglab._shared.records import (
    Candidate,
    Chunk,
    Dataset,
    Entity,
    Evidence,
    Extraction,
    Fact,
    Labels,
    Mention,
    Snapshot,
    make_chunk,
    make_mention,
)
from kglab._shared.types import Document
from kglab.graph import Graph
from kglab.kg_build.extract.local import compose
from kglab.kg_export.sqlite_store import SQLiteStore
from kglab.pipelines.checkpoint import load_extraction, save_extraction
from kglab.pipelines.local_pipeline import Pipeline

__all__ = [
    "__version__",
    "Candidate",
    "Chunk",
    "Dataset",
    "Document",
    "Entity",
    "Evidence",
    "Extraction",
    "Fact",
    "Graph",
    "Labels",
    "Mention",
    "Pipeline",
    "SQLiteStore",
    "Snapshot",
    "benchmark",
    "compose",
    "datasets",
    "load_extraction",
    "make_chunk",
    "make_mention",
    "save_extraction",
]
