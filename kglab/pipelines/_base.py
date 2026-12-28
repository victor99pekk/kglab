"""Abstract pipeline base class — define stages, inherit to create variants."""

from __future__ import annotations

import contextlib
import time
from abc import ABC, abstractmethod
from pathlib import Path
from typing import TYPE_CHECKING, Any

from kglab._shared import Document
from kglab._shared.records import Snapshot, input_digest
from kglab._shared.run_manifest import RunManifest
from kglab._shared.stage_config import ExportConfig
from kglab._shared.types import PreprocessResult

if TYPE_CHECKING:
    from kglab.kg_export.graph_store import GraphStore


class Pipeline(ABC):
    """Research pipeline with swappable stages.

    Subclass and override any stage method to create a variant. Stages are
    independent — call them individually or chain via run().

    Usage:
        class MyPipeline(Pipeline):
            def preprocess(self) -> list[Document]: ...
            def build_kg(self, chunks) -> dict: ...

        pipe = MyPipeline(input_paths=["data/"], output_dir="output/")
        pipe.execute()              # full pipeline
        # — or —
        result = pipe.preprocess()
        kg = pipe.build_kg(result)
        pipe.export(kg)
        # evaluation is external: kglab.kg_eval.evaluate_kg(kg)
    """

    def __init__(
        self,
        input_paths: list[str | Path] | None = None,
        output_dir: str | Path | None = None,
        **kwargs: Any,
    ) -> None:
        self.input_paths: list[Path] = [Path(p) for p in input_paths] if input_paths else []
        self.output_dir: Path = Path(output_dir) if output_dir else Path(".")
        self._config = kwargs
        self._input_digest: str | None = None
        self._start_time: float | None = None
        self._graph_store: GraphStore | None = None

    @property
    def graph_store(self) -> GraphStore | None:
        """A ``GraphStore`` for the most recently built KG, or ``None``.

        Lets downstream code keep querying the built graph (counts, lookups,
        traversal, search) without knowing how it is stored.  Populated by
        ``build_kg`` in pipeline subclasses (e.g. ``Baseline``).
        """
        return self._graph_store

    # ── Abstract stages (must implement) ────────────────────────

    @abstractmethod
    def preprocess(self) -> list[Document] | PreprocessResult:
        """Raw files → clean, deduplicated chunks.

        May also return a ``PreprocessResult`` if extraction was performed
        during preprocessing — ``build_kg`` handles both.
        """
        ...

    @abstractmethod
    def build_kg(self, chunks: list[Document] | Any) -> dict[str, Any]:
        """Chunks or PreprocessResult → knowledge graph.

        Returns ``{"graph", "entities", "triples"}``.
        """
        ...

    # ── Default stages (override optional) ──────────────────────

    def export(self, kg: dict[str, Any], config: ExportConfig | None = None) -> None:
        """Export KG to configured formats.

        Args:
            kg: Dict with ``graph``, ``entities``, ``triples`` keys.
            config: Export configuration. Defaults to JSON only.
        """
        from kglab.kg_export import exporter

        cfg = config or ExportConfig()

        # No in-memory graph (e.g. streaming directly into Neo4j) — there is
        # nothing to serialise to file formats.
        if kg.get("graph") is None:
            print("[export] no in-memory graph (stored in the backend) — skipping file export")
            return

        unsupported = set(cfg.formats) - {"json", "graphml", "neo4j"}
        if unsupported:
            raise ValueError(f"Unknown export formats: {sorted(unsupported)}")
        # A requested upload must always read this run's data.
        formats = list(dict.fromkeys(cfg.formats))
        if "neo4j" in formats:
            formats = ["json", *(f for f in formats if f != "json")]
        for fmt in formats:
            if fmt == "json":
                exporter.to_json(
                    kg["graph"],
                    kg["entities"],
                    kg["triples"],
                    self.output_dir / "knowledge_graph.json",
                )
            elif fmt == "graphml":
                exporter.to_graphml(
                    kg["graph"],
                    self.output_dir / "knowledge_graph.graphml",
                )
            elif fmt == "neo4j":
                exporter.to_graph_db(
                    self.output_dir / "knowledge_graph.json",
                    backend="neo4j",
                    clear=cfg.neo4j_clear,
                )

        print(f"[export] → {self.output_dir}/")

    def upload_to_graph_db(self, backend: str = "neo4j", clear: bool = False, **kwargs) -> None:
        """Upload the exported KG JSON to a graph database.

        Args:
            backend: Which graph DB to use. Currently only ``"neo4j"`` is supported.
            clear: Leave False. A database reset requires the separate clear_database operation.
            **kwargs: Forwarded to the backend constructor (e.g. ``uri``, ``user``,
                ``password`` for Neo4j; defaults to ``NEO4J_URI`` / ``NEO4J_USER`` /
                ``NEO4J_PASSWORD`` env vars).

        Example::

            pipe.upload_to_graph_db(backend="neo4j")
        """
        from kglab.kg_export import exporter

        json_path = self.output_dir / "knowledge_graph.json"
        if not json_path.exists():
            raise FileNotFoundError(f"No exported KG found at {json_path}. Run export() first.")
        exporter.to_graph_db(json_path, backend=backend, clear=clear, **kwargs)
        print(f"[{backend}] uploaded → {json_path}")

    def upload_to_neo4j(self, clear: bool = False) -> None:
        """Upload the exported KG JSON to Neo4j (backward-compatible alias)."""
        self.upload_to_graph_db(backend="neo4j", clear=clear)

    def generate_training_data(
        self, kg: dict[str, Any], chunks: list[Document]
    ) -> tuple[Path, Path]:
        """Generate QA training pairs from KG (and raw chunks as baseline).

        Returns:
            Paths to the generated (train, test) JSONL files.
        """
        from kglab.finetune.dataset import QADatasetGenerator

        gen = QADatasetGenerator(language="en", seed=42, max_hops=3, test_split=0.2)
        out = self.output_dir / "training_data"
        out.mkdir(parents=True, exist_ok=True)

        train_path, test_path = gen.generate_from_kg(
            kg["graph"], kg["entities"], kg["triples"], output_dir=out
        )
        print(f"[training_data] KG-grounded pairs → {train_path}")
        return train_path, test_path

    # ── Orchestration ───────────────────────────────────────────

    # ── Run manifest ───────────────────────────────────────────

    def _build_run_manifest(self, results_summary: dict[str, Any]) -> Any:
        """Build the run manifest with all available pipeline configuration.

        Subclasses should override this to populate stage-specific config
        (``preprocess``, ``extraction``, ``resolution``, etc.) and then
        call ``super()._build_run_manifest(results_summary)``.

        The base implementation captures pipeline class, input paths,
        output dir, timing, and results summary.  Stage configs are
        left empty — subclasses fill them in.
        """

        duration = time.monotonic() - self._start_time if self._start_time else None

        # Detect run index if using auto-incremented directory
        run_index: int | None = None
        dir_name = self.output_dir.name
        if dir_name.startswith("KG_"):
            with contextlib.suppress(ValueError):
                run_index = int(dir_name.split("_", 1)[1])

        return RunManifest(
            pipeline_class=self.__class__.__name__,
            input_paths=[str(p) for p in self.input_paths],
            output_dir=str(self.output_dir),
            run_index=run_index,
            input_digest=self._input_digest,
            run_duration_seconds=duration,
            results=results_summary,
        )

    def _write_run_manifest(self, kg_result: dict[str, Any]) -> None:
        """Build and write ``run_manifest.yaml`` to the output directory."""
        graph = kg_result.get("graph")
        snapshot = kg_result.get("snapshot")
        if isinstance(snapshot, Snapshot):
            entities, triples = snapshot.entities, snapshot.facts
        else:
            entities = kg_result.get("entities", [])
            triples = kg_result.get("triples", [])

        node_count = graph.number_of_nodes() if graph is not None else 0
        edge_count = graph.number_of_edges() if graph is not None else 0

        results_summary: dict[str, Any] = {
            "nodes": node_count,
            "edges": edge_count,
            "entities": len(entities),
            "triples": len(triples),
        }

        manifest = self._build_run_manifest(results_summary)
        manifest.dump_yaml(self.output_dir / "run_manifest.yaml")

    def execute(
        self,
        input_paths: list[str | Path] | None = None,
        output_dir: str | Path | None = None,
        *,
        export_config: ExportConfig | None = None,
        cache: bool = False,
        force: bool = False,
    ) -> dict[str, Any]:
        """Full pipeline: preprocess → build → export.

        Evaluation is intentionally NOT part of the pipeline.  Score the
        returned KG with ``kglab.kg_eval.evaluate_kg`` (or run through
        ``BenchmarkRunner``, which evaluates automatically).

        Args:
            input_paths: Data files or directories for this call only.
            output_dir: Where results are written. Created as needed.
            export_config: Export configuration (optional).
            cache, force: Accepted for compatibility. Always runs all stages.
                Use the local recipe's extraction checkpoints for explicit reuse.
        """
        original = self.input_paths
        self._graph_store = None
        self._input_digest = None
        self._start_time = time.monotonic()
        try:
            if input_paths is not None:
                self.input_paths = [Path(p) for p in input_paths]
            if output_dir is not None:
                self.output_dir = Path(output_dir)
            self.output_dir.mkdir(parents=True, exist_ok=True)
            chunks = self.preprocess()
            if self._input_digest is None:
                docs = (
                    (chunks.raw_docs or chunks.chunks)
                    if isinstance(chunks, PreprocessResult)
                    else chunks
                )
                self._input_digest = input_digest(docs)
            kg = self.build_kg(chunks)
            if not isinstance(kg, dict) or not {"graph", "entities", "triples"} <= kg.keys():
                raise TypeError("build_kg must return a dict with graph, entities and triples")
            self.export(kg, config=export_config)
            self._write_run_manifest(kg)
            return kg
        finally:
            self.input_paths = original
            self._input_digest = None
            self._start_time = None
