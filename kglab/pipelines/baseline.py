"""Compatibility adapter for existing Baseline subclasses and file-based runs.

With no custom stages, use the local recipe and keep its versioned snapshot in
the legacy node-link graph. Explicit extraction, resolution, linking, ontology
or preprocessing settings retain the legacy model-based stages. PreprocessResult
can supply already extracted nodes and relations without a model.

Only the in-memory builder supports existing_store. Legacy records without
occurrence spans can be merged as a graph, but cannot be re-resolved. To use
a different resolver, rebuild from source using Pipeline.local().
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, replace
from importlib import resources
from inspect import signature
from pathlib import Path
from typing import Any

import networkx as nx

from kglab._shared import (
    Document,
    Ontology,
    discover_pipeline_languages,
    entity_id,
    filter_by_language,
)
from kglab._shared.identity import exact_digest
from kglab._shared.records import Snapshot, input_digest, to_record
from kglab._shared.stage_config import (
    BuildConfig,
    DocumentRelationConfig,
    EvalConfig,
    ExportConfig,
    ExtractionConfig,
    LinkingConfig,
    ResolutionConfig,
)
from kglab._shared.types import PreprocessResult
from kglab.data.local import from_paths
from kglab.graph import Graph
from kglab.kg_build import build_kg_into, extract, resolve
from kglab.kg_build.build.networkx import GraphBuilder
from kglab.kg_build.build.sqlite import SQLiteGraphWriter
from kglab.kg_build.extract.document_relation._helpers import make_chunk_entities
from kglab.kg_export.graph_store import (
    GraphStore,
    Neo4jGraphStore,
    NetworkXGraphStore,
    SQLiteGraphStore,
    create_graph_store,
)
from kglab.kg_export.graph_store.networkx import _embedded_snapshot
from kglab.kg_export.neo4j.builder import Neo4jGraphBuilder
from kglab.kg_export.sqlite_store import SQLiteStore
from kglab.pipelines._base import Pipeline
from kglab.pipelines.local_pipeline import Pipeline as LocalPipeline

_PREPROCESS_ROOT = Path(__file__).parents[1] / "preprocess"
#: Languages fully supported by the default preprocessing stages
#: (discovered from the ``en/`` language subdirectories under ``preprocess``).
_PIPELINE_LANGUAGES = discover_pipeline_languages(
    _PREPROCESS_ROOT / "clean",
    _PREPROCESS_ROOT / "chunk",
)

#: Fixed preprocessing architecture of ``Baseline.preprocess``.  NOT
#: user-configurable — change it by overriding ``preprocess()`` in a subclass.
_DEFAULT_DEDUP_METHOD = "layered"


def _entity_chunk_membership_triples(
    entities: list[dict[str, Any]],
    valid_chunk_ids: set[str],
) -> list[tuple[str, str, str, str, str]]:
    """Build direct Entity→Chunk membership edges from extraction provenance."""
    memberships: set[tuple[str, str]] = set()
    for entity in entities:
        entity_id = entity.get("id", "")
        if not entity_id or entity.get("type") in {"Chunk", "Document"}:
            continue

        source_chunk_ids = entity.get("source_chunk_ids", [])
        if isinstance(source_chunk_ids, str):
            source_chunk_ids = [source_chunk_ids]
        for chunk_id in source_chunk_ids:
            if chunk_id in valid_chunk_ids:
                memberships.add((entity_id, chunk_id))

    return [
        (entity_id, "appears_in", chunk_id, "", chunk_id)
        for entity_id, chunk_id in sorted(memberships)
    ]


def _projection(graph: nx.DiGraph) -> tuple[list[dict[str, Any]], list[tuple]]:
    """One row per node and per citation, including earlier batches."""
    entities = [{**data, "id": key} for key, data in graph.nodes(data=True)]
    triples: list[tuple] = []
    for subject, target, edge in graph.edges(data=True):
        records = edge.get("relations") or [{"predicate": p} for p in edge.get("predicates", ())]
        if not records:
            raise ValueError("Missing legacy predicates. Rebuild the graph from source")
        for record in records:
            pred = record["predicate"]
            if pred in {"PART_OF", "NEXT", "APPEARS_IN"}:
                pred = pred.lower()
            row: tuple = (
                subject,
                pred,
                target,
                record.get("evidence_sentence", ""),
                record.get("source_chunk_id", ""),
            )
            if "description" in record or "confidenceScore" in record:
                row += (record.get("description", ""),)
            if "confidenceScore" in record:
                row += (record["confidenceScore"],)
            triples.append(row)
    return entities, triples


def _legacy_chunk(chunk: Document, previous: nx.DiGraph) -> Document:
    """Disambiguate automatic chunk indices that restart in each source file."""
    key = chunk.doc_id
    index = chunk.metadata.get("chunk_index")
    if (
        key in previous
        and index is not None
        and key.endswith(f":chunk{index}")
        and chunk.source
        and previous.nodes[key].get("source") != chunk.source
    ):
        return replace(chunk, doc_id="chunk:" + exact_digest([key, chunk.source]))
    return chunk


def _merge(previous: nx.DiGraph, incoming: nx.DiGraph) -> nx.DiGraph:
    """Union historical projections without editing the caller's nested attributes."""
    graph = deepcopy(previous)
    graph.graph.pop("snapshot", None)
    for key, data in incoming.nodes(data=True):
        if key in graph:
            old = graph.nodes[key]
            if old.get("type") != data.get("type"):
                raise ValueError(f"Conflicting node types for {key!r}")
            if data.get("type") == "Chunk" and any(
                data.get(field) != old.get(field) for field in ("text", "source")
            ):
                raise ValueError(
                    f"Conflicting text or source for chunk {key!r}. Supply unique chunk IDs"
                )
            for field in ("aliases", "source_chunk_ids"):
                if old.get(field):
                    data[field] = list(dict.fromkeys([*old[field], *data.get(field, ())]))
        graph.add_node(key, **data)
    for left, right, data in incoming.edges(data=True):
        if graph.has_edge(left, right):
            edge = graph.edges[left, right]
            for field in ("predicates", "source_texts", "source_chunk_ids"):
                data[field] = list(dict.fromkeys([*edge.get(field, ()), *data.get(field, ())]))
            data["weight"] = len(data["predicates"])
            records = edge.get("relations") or [{"predicate": p} for p in edge["predicates"]]
            seen = {exact_digest(row) for row in records}
            for record in data["relations"]:
                key = exact_digest(record)
                if key not in seen:
                    seen.add(key)
                    records.append(record)
            data["relations"] = records
        graph.add_edge(left, right, **data)
    return graph


def _saved_snapshot(store: GraphStore, view: nx.DiGraph) -> Snapshot | None:
    """Read the store's checked snapshot, or verify an older node-link projection."""
    snapshot = getattr(store, "snapshot", None)
    return snapshot if isinstance(snapshot, Snapshot) else _embedded_snapshot(view)


class Baseline(Pipeline):
    """Standard pipeline with configurable extraction, resolution, and build methods.

    Legacy preprocessing is a concrete ``preprocess()`` method with a fixed
    architecture (semantic chunking, layered dedup, ftfy cleaning).  Tune its
    *parameters* with keyword arguments (``chunk_target_tokens``,
    ``quality_min_chars``, ...).  The architecture itself is not configurable —
    the only way to change it is to override ``preprocess()`` in a subclass.

    Args:
        input_paths: Data files or directories to load.
        output_dir: Where results are written.
        extraction: Typed extraction config (optional).
        resolution: Typed resolution config (optional).
        build: Typed build config (optional).
        linking: Typed linking config (optional).
        eval_: Evaluation config (optional).
        export: Export config (optional).
        chunk_target_tokens: Target chunk size in tokens (sentence/semantic).
        chunk_overlap_tokens: Overlap between consecutive chunks.
        chunk_semantic_threshold: Similarity threshold (semantic chunking only).
        chunk_semantic_model: Embedding model name (semantic chunking only).
        quality_min_chars: Minimum characters to keep a document.
        quality_min_words: Minimum words to keep a document.
        doc_dedup_threshold: Document dedup similarity threshold.
        chunk_dedup_threshold: Chunk dedup similarity threshold.
        graph_store_backend: Storage backend override (optional).
        graph_store_options: Extra kwargs for the store backend (optional).
        graph_store: Pre-configured ``GraphStore`` to build into (optional).
        **kwargs: Legacy raw config dict (backward compatible).
    """

    def __init__(
        self,
        extraction: ExtractionConfig | None = None,
        resolution: ResolutionConfig | None = None,
        build: BuildConfig | None = None,
        linking: LinkingConfig | None = None,
        eval_: EvalConfig | None = None,
        export: ExportConfig | None = None,
        graph_store_backend: str | None = None,
        graph_store_options: dict[str, Any] | None = None,
        graph_store: GraphStore | None = None,
        *,
        chunk_target_tokens: int = 450,
        chunk_overlap_tokens: int = 60,
        chunk_semantic_threshold: float = 0.55,
        chunk_semantic_model: str = "paraphrase-multilingual-MiniLM-L12-v2",
        quality_min_chars: int = 200,
        quality_min_words: int = 40,
        doc_dedup_threshold: float = 0.85,
        chunk_dedup_threshold: float = 0.85,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)

        # ── Preprocessing parameters (tune; architecture is fixed in
        #    preprocess() — override that method to change it) ──
        self.chunk_target_tokens = chunk_target_tokens
        self.chunk_overlap_tokens = chunk_overlap_tokens
        self.chunk_semantic_threshold = chunk_semantic_threshold
        self.chunk_semantic_model = chunk_semantic_model
        self.quality_min_chars = quality_min_chars
        self.quality_min_words = quality_min_words
        self.doc_dedup_threshold = doc_dedup_threshold
        self.chunk_dedup_threshold = chunk_dedup_threshold
        self._raw_docs: list[Document] = []

        if type(self) is Baseline:
            unknown = self._config.keys() - {"ontology_path", "evaluation"}
            if unknown:
                raise TypeError(f"Unknown Baseline options: {sorted(unknown)}")
        self.extraction = extraction
        self.resolution = resolution
        self.build = build
        self.linking = linking
        self.eval_config = eval_
        if build and build.graphml:
            export = export or ExportConfig()
            export = replace(export, formats=list(dict.fromkeys([*export.formats, "graphml"])))
        self.export_config = export
        self.graph_store_backend = graph_store_backend
        self.graph_store_options = graph_store_options or {}
        self._target_store = graph_store
        self._existing_store: GraphStore | None = None
        self._run_recipe: LocalPipeline | None = None

    @property
    def local_recipe(self) -> LocalPipeline | None:
        """Recipe used for plain documents, or None for configured legacy stages.

        Stage benchmarks can inspect the same callables that build_kg executes.
        Custom preprocessing may instead return pre-extracted records.
        """
        if (
            any(getattr(self, name) != default for name, default in _PREPROCESS_DEFAULTS.items())
            or self.extraction
            or self.resolution
            or self.linking
            or self._config.get("ontology_path")
        ):
            return None
        return _DEFAULT_RECIPE

    @property
    def preprocess_summary(self) -> dict[str, Any]:
        """Return the legacy settings used by manifests and stage benchmarks.

        The default pipeline exposes its actual stages through local_recipe.
        Subclasses can declare custom preprocessing methods and settings here.
        """
        return {
            "quality_min_chars": self.quality_min_chars,
            "quality_min_words": self.quality_min_words,
            "doc_dedup_threshold": self.doc_dedup_threshold,
            "chunk_target_tokens": self.chunk_target_tokens,
            "chunk_overlap_tokens": self.chunk_overlap_tokens,
            "chunk_semantic_threshold": self.chunk_semantic_threshold,
            "chunk_semantic_model": self.chunk_semantic_model,
            "chunk_dedup_threshold": self.chunk_dedup_threshold,
        }

    @property
    def raw_docs(self) -> list[Document]:
        """Raw documents retained for document-relation extraction.

        Empty until ``preprocess()`` runs.  Call ``free_raw_docs()`` to
        release them and free memory after extraction.
        """
        return getattr(self, "_raw_docs", [])

    def free_raw_docs(self) -> None:
        """Release raw documents to free memory after doc-relation extraction."""
        self._raw_docs = []

    # ── Language support ───────────────────────────────────────

    @property
    def supported_languages(self) -> set[str]:
        """Languages fully supported by every stage in this pipeline."""
        return _PIPELINE_LANGUAGES

    # ── Internal helpers ───────────────────────────────────────

    def _load_ontology(self) -> Ontology:
        """Use an explicit ontology when provided, otherwise the packaged default."""
        ontology_path = self._config.get("ontology_path")
        if ontology_path:
            return Ontology.from_yaml(Path(ontology_path))
        default = resources.files("kglab") / "resources" / "default_ontology.yaml"
        with resources.as_file(default) as path:
            return Ontology.from_yaml(path)

    # ── Stage methods ──────────────────────────────────────────

    def preprocess(self) -> list[Document]:
        """Load original documents for the local recipe or run configured legacy stages."""
        self.free_raw_docs()
        if self.local_recipe is not None:
            return list(from_paths(self.input_paths).documents)

        from kglab.preprocess import chunk, clean, dedup, link, load, quality

        docs = load.from_paths(self.input_paths)
        self._input_digest = input_digest(docs)

        # Language gate — skip documents the pipeline's stages can't process.
        kept, skipped = filter_by_language(docs, self.supported_languages)
        if skipped:
            skipped_ids = [d.doc_id for d in skipped]
            langs = {d.language for d in skipped}
            print(
                f"[language] Skipping {len(skipped)} document(s) — "
                f"languages {sorted(langs)} not supported. "
                f"Pipeline supports: {sorted(self.supported_languages)}"
            )
            print(f"[language] Skipped IDs: {skipped_ids}")
        docs = kept

        if not docs:
            raise ValueError("No supported documents. Check the input paths and languages.")

        docs = clean.normalize(docs)
        docs = link.normalize_links(docs)
        docs = quality.filter(
            docs, min_chars=self.quality_min_chars, min_words=self.quality_min_words
        )
        if not docs:
            raise ValueError(
                "The legacy quality filter removed every document. For short texts, "
                "use the default local recipe or adjust the quality thresholds in Python."
            )
        docs = dedup.remove_duplicates(
            docs, method=_DEFAULT_DEDUP_METHOD, threshold=self.doc_dedup_threshold
        )

        # Retain raw docs for downstream document-relation extraction.
        self._raw_docs = docs

        # Fixed architecture — semantic chunking (override preprocess() to change).
        chunks = chunk.by_semantic(
            docs,
            target_tokens=self.chunk_target_tokens,
            overlap_tokens=self.chunk_overlap_tokens,
            threshold=self.chunk_semantic_threshold,
            model=self.chunk_semantic_model,
        )
        chunks = quality.filter(chunks)
        if not chunks:
            raise ValueError("The legacy quality filter left no chunks. Check the input texts.")
        chunks = dedup.remove_duplicates(
            chunks, method=_DEFAULT_DEDUP_METHOD, threshold=self.chunk_dedup_threshold
        )

        print(f"[preprocess] {len(docs)} documents → {len(chunks)} chunks")
        return list(chunks)

    def build_kg(
        self,
        chunks: list[Document] | PreprocessResult,
        *,
        existing_store: GraphStore | None = None,
        graph_store: GraphStore | None = None,
    ) -> dict[str, Any]:
        """Build a full legacy projection, independently of any earlier call."""
        self._graph_store = None
        raw_docs = self.raw_docs
        self.free_raw_docs()
        previous = existing_store if existing_store is not None else self._existing_store
        target = graph_store if graph_store is not None else self._target_store
        method = (self.build or BuildConfig()).method
        backend = self.graph_store_backend
        if backend in (None, "auto"):
            backend = "neo4j" if isinstance(target, Neo4jGraphStore) else method
        if method not in {"networkx", "sqlite"}:
            raise ValueError(f"Unknown build method {method!r}")
        if backend not in {"networkx", "json", "graphml", "sqlite", "neo4j"}:
            raise ValueError(f"Unknown graph_store_backend {backend!r}")
        if target is not None and (backend != "neo4j" or not isinstance(target, Neo4jGraphStore)):
            raise ValueError(
                "Only a Neo4jGraphStore can be a write target. Use existing_store to append"
            )
        if backend != "neo4j" and self.graph_store_options:
            raise ValueError("graph_store_options are only supported by the Neo4j backend")
        if backend == "sqlite" and method != "sqlite":
            raise ValueError("graph_store_backend='sqlite' requires build.method='sqlite'")
        if previous is not None and (method == "sqlite" or backend == "neo4j"):
            raise NotImplementedError("existing_store requires the in-memory networkx builder")
        if backend == "neo4j" and method == "sqlite":
            raise ValueError("Cannot stream to Neo4j with build.method='sqlite'")

        prior = previous.to_networkx() if previous is not None else None
        if prior is not None and (not isinstance(prior, nx.DiGraph) or prior.is_multigraph()):
            raise TypeError("existing_store must materialise to an nx.DiGraph")
        snapshot = None
        graph = None
        extra = {}
        recipe = self.local_recipe
        self._run_recipe = None
        if recipe is not None and not isinstance(chunks, PreprocessResult):
            self._run_recipe = recipe
            saved = _saved_snapshot(previous, prior) if previous is not None else None
            if saved is not None:
                built = recipe.add(Graph(saved), documents=chunks)
                prior = None
            else:
                built = recipe.build(chunks)
            graph = built.to_networkx()
            if prior is None:
                snapshot = built.snapshot
                graph.graph["snapshot"] = to_record(snapshot)
            if backend == "neo4j":
                sources = {d.doc_id: d.source for d in chunks}
                chunks = [
                    Document(c.text, sources[c.doc_id], c.id, metadata={"parent_doc_id": c.doc_id})
                    for c in built.snapshot.extraction.chunks
                ]
                entities, triples = _projection(graph)
        else:
            result = chunks if isinstance(chunks, PreprocessResult) else PreprocessResult(chunks)
            # Rewrite only automatic IDs before extraction. A caller's pre-extracted
            # assertions already refer to explicit endpoints, so those must agree.
            if prior is not None and not (result.entities or result.triples):
                result = replace(result, chunks=[_legacy_chunk(c, prior) for c in result.chunks])
            chunks = result.chunks
            extra = result.extra
            entities, triples = self._legacy_rows(result, result.raw_docs or raw_docs)

        output: dict[str, Any] = {}
        if backend == "neo4j":
            graph, store, stats = self._build_kg_streaming_neo4j(chunks, entities, triples, target)
            output["neo4j_stats"] = stats
        else:
            if graph is None:
                graph = GraphBuilder(ontology=self._load_ontology()).build(entities, triples)
            if prior is not None:
                graph = _merge(prior, graph)
            entities, triples = _projection(graph)
            if snapshot is not None:
                output["snapshot"] = snapshot
            if method == "sqlite" and snapshot is not None:
                # Persist the same lossless records as Graph.save(SQLiteStore(...)).
                # The traversal view is already available in memory.
                SQLiteStore(self.output_dir / "knowledge_graph.db").save(snapshot)
                if backend == "sqlite":
                    store = NetworkXGraphStore(graph)
            elif method == "sqlite":
                self.output_dir.mkdir(parents=True, exist_ok=True)
                writer = SQLiteGraphWriter(db_path=str(self.output_dir / "knowledge_graph.db"))
                build_kg_into(
                    writer,
                    chunks,
                    [e for e in entities if e["type"] not in ("Chunk", "Document")],
                    [t for t in triples if t[1] not in ("part_of", "next")],
                )
                store = SQLiteGraphStore(writer.graph)
                if backend != "sqlite":
                    store.close()
            if backend != "sqlite":
                store = self._build_graph_store(graph, method, entities, triples)
        if extra:
            output["extra"] = extra
        self._graph_store = store
        return dict(output, graph=graph, graph_store=store, entities=entities, triples=triples)

    def _legacy_rows(
        self, result: PreprocessResult, raw_docs: list[Document]
    ) -> tuple[list[dict[str, Any]], list[tuple]]:
        """Resolve domain entities only. Structural IDs are exact source identifiers."""
        chunks = result.chunks
        ontology = self._load_ontology()
        ext_cfg = self.extraction or ExtractionConfig()
        pre_extracted_entities = result.entities
        pre_extracted_triples = result.triples
        # ── Extract entities and triples (or use pre-extracted) ─
        if pre_extracted_entities or pre_extracted_triples:
            print(
                f"[build_kg] Using {len(pre_extracted_entities)} pre-extracted entities "
                f"and {len(pre_extracted_triples)} triples from preprocessing"
            )
            entities = list(pre_extracted_entities)
            triples = list(pre_extracted_triples)
        else:
            if ext_cfg.mode == "joint":
                entities, triples = extract.jointly(
                    chunks,
                    ontology,
                    method=ext_cfg.joint_method,
                    options=ext_cfg.options,
                )
            elif ext_cfg.mode == "composed":
                entity_options = ext_cfg.entity_options
                if entity_options is None and ext_cfg.entity_method == "spacy":
                    entity_options = {"model_name": "en_core_web_sm"}
                entities, triples = extract.with_methods(
                    chunks,
                    ontology,
                    entity_method=ext_cfg.entity_method,
                    relation_method=ext_cfg.relation_method,
                    entity_options=entity_options,
                    relation_options=ext_cfg.relation_options,
                )
            else:
                raise ValueError("extraction.mode must be one of: composed, joint")

        # ── Document-to-document relation extraction ───────────
        if ext_cfg.document_relation.enabled and raw_docs:
            entities, triples = self._extract_document_relations(
                entities, triples, ext_cfg.document_relation, raw_docs=raw_docs
            )
        parents = {c.doc_id: c.metadata.get("parent_doc_id") or c.source for c in chunks}
        if len(parents) != len(chunks) or any(not p or p in parents for p in parents.values()):
            raise ValueError("Supply unique chunk IDs and distinct parent_doc_id values")
        documents = {
            key: {"id": key, "type": "Document", "name": key}
            for key in dict.fromkeys([*parents.values(), *(d.doc_id for d in raw_docs)])
        }
        aliases: dict[str, str] = {}
        for key in documents:
            alias = entity_id("Document", key)
            if aliases.setdefault(alias, key) != key:
                aliases[alias] = ""
        for row in entities:
            if row.get("type") == "Document":
                key = row["id"]
                if key not in documents:
                    key = aliases.get(key, key)
                if not key:
                    raise ValueError("Ambiguous legacy document ID. Supply exact document IDs")
                documents[key] = {**row, "id": key}
        entities = [e for e in entities if e.get("type") not in {"Document", "Chunk"}]

        # ── Resolution ─────────────────────────────────────────
        res_cfg = self.resolution or ResolutionConfig.from_dict(self._config.get("resolution"))
        resolved, entity_id_map = resolve.with_method_and_mapping(
            entities,
            method=res_cfg.method,
            threshold=res_cfg.threshold,
            **res_cfg.options,
        )
        known = {*documents, *parents, *(e["id"] for e in resolved)}
        if len(known) != len(documents) + len(parents) + len(resolved):
            raise ValueError("Document, chunk and entity IDs must be distinct")

        def endpoint(key: str) -> str:
            mapped = entity_id_map.get(key, key)
            if isinstance(mapped, str) and mapped in known:
                return mapped
            if aliases.get(key):
                return aliases[key]
            raise ValueError(f"Unknown or ambiguous legacy endpoint {key!r}. Supply exact IDs")

        triples = [(endpoint(t[0]), t[1], endpoint(t[2]), *t[3:]) for t in triples]
        triples.extend((key, "part_of", parent, "", key) for key, parent in parents.items())
        for first, second in zip(chunks, chunks[1:], strict=False):
            if parents[first.doc_id] == parents[second.doc_id]:
                triples.append((first.doc_id, "next", second.doc_id, "", first.doc_id))

        # ── Entity linking (enrich with external KB IDs) ───────
        link_cfg = self.linking or LinkingConfig.from_dict(self._config.get("linking"))
        if link_cfg.enabled:
            from kglab.kg_build import link as kg_link

            resolved = kg_link.entities(
                resolved,
                method=link_cfg.method,
                **link_cfg.options,
            )

        # ── Entity → Chunk edges (which chunks each entity came from) ──
        entity_chunk_triples = _entity_chunk_membership_triples(
            resolved,
            {chunk.doc_id for chunk in chunks},
        )
        triples.extend(entity_chunk_triples)

        return [*documents.values(), *make_chunk_entities(chunks), *resolved], triples

    # ── GraphStore helpers ─────────────────────────────────────

    def _build_graph_store(
        self,
        graph: Any,
        method: str,
        entities: list[dict[str, Any]],
        triples: list[tuple],
    ) -> GraphStore:
        """Create the ``GraphStore`` for the built graph.

        The storage backend is controlled by ``graph_store_backend``:

        * ``None`` (default) — use the in-memory traversal view for local snapshots.
          Legacy SQLite builds use ``SQLiteGraphStore``.
        * ``"networkx"`` — in-memory representation (the built graph).
        * ``"sqlite"`` — file-backed store (requires ``build.method="sqlite"``).
        * ``"json"`` / ``"graphml"`` — export to a file and read it back.

        ``"neo4j"`` is handled separately by ``_build_kg_streaming_neo4j``,
        which streams the graph directly into Neo4j during the build stage.
        """
        backend = self.graph_store_backend

        if backend in (None, "auto"):
            backend = "sqlite" if method == "sqlite" else "networkx"

        if backend == "networkx":
            return NetworkXGraphStore(graph)
        if backend == "sqlite":
            if method != "sqlite":
                raise ValueError(
                    "graph_store_backend='sqlite' requires build.method='sqlite' "
                    "(an in-memory graph cannot back a SQLiteGraphStore)."
                )
            return SQLiteGraphStore(graph)
        if backend == "json":
            path = self._export_graph_file(graph, entities, triples, "json")
            return create_graph_store("json", path=path)
        if backend == "graphml":
            path = self._export_graph_file(graph, entities, triples, "graphml")
            return create_graph_store("graphml", path=path)
        raise ValueError(
            f"Unknown graph_store_backend '{backend}'. "
            "Available: networkx, sqlite, neo4j, json, graphml"
        )

    def _build_kg_streaming_neo4j(
        self,
        chunks: list[Document],
        resolved: list[dict[str, Any]],
        triples: list[tuple],
        target_store: GraphStore | None = None,
    ) -> tuple[None, GraphStore, dict[str, int]]:
        """Stream the KG directly into Neo4j — no in-memory graph.

        Writes through the same shared ``build_kg_into`` routine used by the
        in-memory path, but via ``Neo4jGraphBuilder``.  Chunk/Document nodes
        and ``PART_OF`` / ``NEXT`` edges are derived from ``chunks``; only
        entity nodes and semantic / ``APPEARS_IN`` triples are passed in.

        Connection credentials come from ``target_store`` (a pre-configured
        ``Neo4jGraphStore``) when provided, otherwise from
        ``graph_store_options``.

        Returns:
            ``(graph=None, graph_store, stats)`` — the graph lives in Neo4j.
        """
        from kglab.kg_export.neo4j.upload import _get_connection

        options = dict(self.graph_store_options)
        clear = options.pop("clear", False)
        if not isinstance(clear, bool):
            raise TypeError("The streaming clear option must be a boolean")

        # Reuse the credentials of a pre-configured store (set once), so the
        # pipeline caller never repeats uri/user/password as arguments.
        if isinstance(target_store, Neo4jGraphStore):
            if options:
                raise ValueError("Pass credentials via graph_store or graph_store_options only")
            connection: dict[str, Any] = {
                "uri": target_store.uri,
                "user": target_store.user,
                "password": target_store.password,
            }
        else:
            connection = options

        entity_nodes = [e for e in resolved if e.get("type") not in ("Chunk", "Document")]
        semantic_triples = [t for t in triples if t[1] not in ("part_of", "next")]

        driver = _get_connection(**connection)
        stats: dict[str, int] = {}
        try:
            with driver.session() as session:
                builder = Neo4jGraphBuilder(session, ontology=self._load_ontology())
                if clear:
                    builder.clear_database()
                build_kg_into(builder, chunks, entity_nodes, semantic_triples)
                stats = builder.stats
        finally:
            driver.close()

        store: GraphStore = (
            target_store
            if isinstance(target_store, Neo4jGraphStore)
            else create_graph_store("neo4j", **connection)
        )
        return None, store, stats

    def _export_graph_file(
        self,
        graph: Any,
        entities: list[dict[str, Any]],
        triples: list[tuple],
        fmt: str,
    ) -> Path:
        """Export the built graph to ``output_dir`` (JSON or GraphML)."""
        from kglab.kg_export.json.exporter import GraphExporter

        self.output_dir.mkdir(parents=True, exist_ok=True)
        GraphExporter().export(graph, entities, triples, output_dir=self.output_dir, formats=[fmt])
        suffix = "json" if fmt == "json" else "graphml"
        return self.output_dir / f"knowledge_graph.{suffix}"

    def execute(
        self,
        input_paths: list[str | Path] | None = None,
        output_dir: str | Path | None = None,
        cache: bool = False,
        force: bool = False,
        existing_store: GraphStore | None = None,
        graph_store_backend: str | None = None,
        graph_store_options: dict[str, Any] | None = None,
        graph_store: GraphStore | None = None,
        *,
        export_config: ExportConfig | None = None,
    ) -> dict[str, Any]:
        """Full pipeline, forwarding export config and paths.

        Args:
            existing_store: An existing ``GraphStore`` to continue building
                on top of — new nodes/edges are merged into it instead of
                starting from an empty graph.
            graph_store_backend: Storage backend for the returned
                ``"graph_store"``: ``None`` (auto, default), ``"networkx"``,
                ``"sqlite"``, ``"neo4j"``, ``"json"``, or ``"graphml"``.
                Overrides the constructor value for this run.
                Local SQLite builds persist a complete snapshot in ``knowledge_graph.db``
                and keep the traversal view in memory. Reopen with ``Graph.load(SQLiteStore(path))``.
            graph_store_options: Extra kwargs for the store backend (e.g.
                ``uri`` / ``user`` / ``password`` / ``clear`` for Neo4j).
            graph_store: A pre-configured ``GraphStore`` to build into and
                return (e.g. ``Neo4jGraphStore(uri=..., user=..., ...)``) so
                connection credentials are set once instead of per-call.

        Returns:
            The built KG dict (see ``Pipeline.execute``) — including
            ``"graph_store"`` (in-memory ``NetworkXGraphStore`` by default).
        """
        defaults = (
            self._target_store,
            self.graph_store_backend,
            self.graph_store_options,
            self.export_config,
        )
        self._existing_store = existing_store
        self.free_raw_docs()
        try:
            if export_config is not None:
                self.export_config = export_config
            if graph_store is not None:
                self._target_store = graph_store
            if graph_store_backend is not None:
                self.graph_store_backend = graph_store_backend
            if graph_store_options is not None:
                self.graph_store_options = graph_store_options
            return super().execute(
                input_paths=input_paths,
                output_dir=output_dir,
                export_config=self.export_config,
                cache=cache,
                force=force,
            )
        finally:
            (
                self._target_store,
                self.graph_store_backend,
                self.graph_store_options,
                self.export_config,
            ) = defaults
            self._existing_store = None
            self.free_raw_docs()

    def _build_run_manifest(self, results_summary: dict[str, Any]) -> Any:
        """Populate the run manifest with all Baseline stage configs.

        Resolves defaults for any config not explicitly passed at construction
        time so the manifest always captures the effective configuration.
        """
        manifest = super()._build_run_manifest(results_summary)

        # ── Preprocessing config ──
        manifest.preprocess = self.preprocess_summary

        # ── Extraction config (resolve defaults if not provided) ──
        ext_cfg = self.extraction or ExtractionConfig.from_dict(self._config.get("extraction"))
        manifest.extraction = asdict(ext_cfg)

        # ── Resolution config ──
        res_cfg = self.resolution or ResolutionConfig.from_dict(self._config.get("resolution"))
        manifest.resolution = asdict(res_cfg)

        # ── Build config ──
        bld_cfg = self.build or BuildConfig.from_dict(self._config.get("build"))
        manifest.build = asdict(bld_cfg)

        # ── Linking config ──
        link_cfg = self.linking or LinkingConfig.from_dict(self._config.get("linking"))
        manifest.linking = asdict(link_cfg)

        # ── Evaluation config ──
        eval_cfg = self.eval_config or EvalConfig.from_dict(self._config.get("evaluation"))
        manifest.evaluation = asdict(eval_cfg)

        # ── Export config ──
        export_cfg = self.export_config or ExportConfig.from_dict(self._config.get("export"))
        manifest.export = asdict(export_cfg)

        # ── Ontology path ──
        ontology_path = self._config.get("ontology_path")
        if ontology_path:
            manifest.ontology = {"path": str(ontology_path)}

        if self._run_recipe is not None and self.graph_store is not None:
            description = self._run_recipe.describe()
            manifest.preprocess = {
                "transforms": description["transforms"],
                "chunker": description["chunker"],
            }
            manifest.extraction = description["extractor"]
            manifest.resolution = description["resolver"]
        return manifest

    def _extract_document_relations(
        self,
        entities: list[dict[str, Any]],
        triples: list[tuple],
        config: DocumentRelationConfig,
        raw_docs: list[Document] | None = None,
    ) -> tuple[list[dict[str, Any]], list[tuple]]:
        """Run document-to-document relation extraction and merge results."""
        from kglab.kg_build.extract.document_relation import create_doc_relation_method

        docs = raw_docs or []
        if not docs:
            return entities, triples

        methods = config.methods
        if len(methods) > 1:
            extractor = create_doc_relation_method(
                "composite", methods=methods, method_options=config.method_options
            )
        else:
            extractor = create_doc_relation_method(
                methods[0], **config.method_options.get(methods[0], {})
            )

        doc_entities, doc_triples = extractor.extract(docs)

        existing_ids = {e["id"] for e in entities}
        for de in doc_entities:
            if de["id"] not in existing_ids:
                entities.append(de)
                existing_ids.add(de["id"])

        triples.extend(doc_triples)

        print(
            f"[document_relation] {len(doc_entities)} doc nodes, "
            f"{len(doc_triples)} doc-doc edges "
            f"({', '.join(methods)})"
        )
        return entities, triples


_DEFAULT_RECIPE = LocalPipeline.local()
# Read legacy defaults from the signature so changes to a setting after
# construction are reflected when choosing which stages to run.
_PREPROCESS_DEFAULTS = {
    name: parameter.default
    for name, parameter in signature(Baseline.__init__).parameters.items()
    if parameter.kind == parameter.KEYWORD_ONLY
}
