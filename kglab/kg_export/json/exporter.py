"""Graph export to multiple output formats."""

import csv
import json
import logging
from collections import defaultdict
from pathlib import Path
from typing import Any

import networkx as nx

from kglab._shared.identity import entity_id
from kglab.kg_export.snapshot import _write_graphml, _write_json

logger = logging.getLogger(__name__)


def _legacy_predicate(value: str) -> str:
    # NetworkXGraphWriter capitalizes structural predicates.
    return value.lower() if value in {"PART_OF", "NEXT", "APPEARS_IN"} else value


def _legacy_lists(graph, entities, triples):
    """Check live Baseline lists against the graph without mutating caller data.

    Older Baseline builds use entity_id("Document", raw_id) in their lists.
    Translate only that known alias, never a document's display name. Legacy
    hashing folds case, so an alias can denote multiple raw documents.
    """
    aliases = defaultdict(list)
    for node, props in graph.nodes(data=True):
        if props.get("type") == "Document":
            aliases[entity_id("Document", node)].append(node)

    def resolve(key):
        if key in graph:
            return key
        candidates = aliases.get(key, [])
        if len(candidates) != 1:
            raise ValueError(f"Legacy migration required: missing or ambiguous endpoint {key!r}")
        return candidates[0]

    rows = []
    seen = set()
    for row in entities:
        key = resolve(row.get("id"))
        node_type = graph.nodes[key].get("type")
        if key in seen or (node_type and "type" in row and row["type"] != node_type):
            raise ValueError(f"Legacy migration required: conflicting entity {key!r}")
        seen.add(key)
        rows.append({**row, "id": key})
    if rows and len(rows) != graph.number_of_nodes():
        raise ValueError("Legacy migration required: entity list is missing graph nodes")

    # Empty lists are supported for graph-only callers. Never fill gaps by
    # manufacturing nodes or inferring facts from other lists.
    records = []
    by_pair = defaultdict(set)
    for t in triples:
        if not 3 <= len(t) <= 7:
            raise ValueError("Legacy triples require 3 to 7 fields")
        subject, predicate, target = resolve(t[0]), t[1], resolve(t[2])
        by_pair[subject, target].add(_legacy_predicate(predicate))
        record = {
            "subject": subject,
            "predicate": predicate,
            "object": target,
            "evidence_sentence": t[3] if len(t) > 3 else "",
            "source_chunk_id": t[4] if len(t) > 4 else "",
            "description": t[5] if len(t) > 5 else "",
        }
        if len(t) > 6:
            record["confidenceScore"] = t[6]
        records.append(record)

    if by_pair:
        for subject, target, props in graph.edges(data=True):
            expected = by_pair.pop((subject, target), None)
            predicates = {_legacy_predicate(p) for p in props.get("predicates", [])}
            relations = {_legacy_predicate(r["predicate"]) for r in props.get("relations", [])}
            if not expected or any(keys and keys != expected for keys in (predicates, relations)):
                raise ValueError("Legacy migration required: graph and triple lists disagree")
        if by_pair:
            raise ValueError("Legacy migration required: triples contain edges missing from graph")
    return rows, records


class GraphExporter:
    """Exports knowledge graphs to various formats for downstream use."""

    def export(
        self,
        graph: nx.DiGraph,
        entities: list[dict[str, Any]],
        triples: list[tuple[str, ...]],
        output_dir: Path,
        formats: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> list[Path]:
        """Export to all requested formats, returning paths of written files."""
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        formats = formats or ["json"]
        output_paths: list[Path] = []

        for fmt in formats:
            if fmt == "json":
                output_paths.append(
                    self.to_json(
                        graph,
                        entities,
                        triples,
                        output_dir / "knowledge_graph.json",
                        metadata=metadata,
                    )
                )
            elif fmt == "graphml":
                output_paths.append(self.to_graphml(graph, output_dir / "knowledge_graph.graphml"))
            elif fmt == "neo4j_csv":
                output_paths.extend(self._to_neo4j_csv(graph, entities, output_dir))
            elif fmt == "rdf":
                output_paths.append(self._to_rdf(graph, entities, triples, output_dir))
            elif fmt == "cytoscape":
                output_paths.append(self._to_cytoscape(graph, output_dir))
            else:
                logger.warning(f"Unknown export format: {fmt}")

        logger.info(f"Exported to {len(output_paths)} file(s) in {output_dir}")
        return output_paths

    @staticmethod
    def to_json(
        graph: nx.DiGraph,
        entities: list[dict[str, Any]],
        triples: list[tuple[str, ...]],
        path: str | Path,
        metadata: dict[str, Any] | None = None,
        *,
        overwrite: bool = True,
    ) -> Path:
        """Write the legacy node-link payload, retaining the caller's properties.

        Legacy exports replace an existing file by default for Baseline compatibility.
        Use save_json for a lossless, versioned snapshot with overwrite protection.
        """
        rows, records = _legacy_lists(graph, entities, triples)
        output = {
            "metadata": metadata or {},
            "graph": nx.node_link_data(graph),
            "entities": rows,
            "triples": records,
            "stats": {
                "num_nodes": graph.number_of_nodes(),
                "num_edges": graph.number_of_edges(),
                "num_triples": len(triples),
            },
        }
        return _write_json(output, Path(path), overwrite=overwrite)

    @staticmethod
    def to_graphml(graph: nx.DiGraph, path: str | Path, *, overwrite: bool = True) -> Path:
        """Write a GraphML projection, encoding nested properties as JSON strings."""
        return _write_graphml(graph, Path(path), overwrite=overwrite)

    def _to_neo4j_csv(
        self,
        graph: nx.DiGraph,
        entities: list[dict[str, Any]],
        output_dir: Path,
    ) -> list[Path]:
        """Export as CSV files for Neo4j import (nodes.csv + relationships.csv)."""
        neo4j_dir = output_dir / "neo4j_import"
        neo4j_dir.mkdir(exist_ok=True)

        # Nodes CSV
        nodes_path = neo4j_dir / "nodes.csv"
        with open(nodes_path, "w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["id:ID", "name", "type", ":LABEL"])
            for node, data in graph.nodes(data=True):
                node_type = data.get("type", "Entity")
                labels = node_type if node_type in ("Document", "Chunk") else "Entity"
                writer.writerow([node, data.get("name", ""), node_type, labels])

        # Relationships CSV
        rels_path = neo4j_dir / "relationships.csv"
        with open(rels_path, "w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(
                [
                    ":START_ID",
                    "predicate",
                    ":END_ID",
                    ":TYPE",
                    "evidence_sentence",
                    "source_chunk_id",
                    "description",
                ]
            )
            for subj, obj, data in graph.edges(data=True):
                relation_records = data.get("relations", [])
                if not relation_records:
                    relation_records = [
                        {"predicate": pred, "evidence_sentence": "", "source_chunk_id": ""}
                        for pred in data.get("predicates", ["related_to"])
                    ]
                for relation in relation_records:
                    pred = relation["predicate"]
                    writer.writerow(
                        [
                            subj,
                            pred,
                            obj,
                            pred.upper(),
                            relation.get("evidence_sentence", ""),
                            relation.get("source_chunk_id", ""),
                            relation.get("description", ""),
                        ]
                    )

        logger.info(f"  Neo4j CSV -> {nodes_path}, {rels_path}")
        return [nodes_path, rels_path]

    def _to_rdf(
        self,
        graph: nx.DiGraph,
        entities: list[dict[str, Any]],
        triples: list[tuple[str, ...]],
        output_dir: Path,
    ) -> Path:
        """Export as RDF/Turtle format."""
        path = output_dir / "knowledge_graph.ttl"
        with open(path, "w", encoding="utf-8") as f:
            f.write("@prefix kg: <http://knowledge.graph/ontology/> .\n")
            f.write("@prefix ent: <http://knowledge.graph/entity/> .\n\n")

            for t in triples:
                s = t[0].replace(" ", "_").replace('"', "")
                o = t[2].replace(" ", "_").replace('"', "")
                p = t[1].replace(" ", "_").replace('"', "")
                f.write(f"ent:{s}\tkg:{p}\tent:{o} .\n")

        logger.info(f"  RDF/Turtle -> {path}")
        return path

    def _to_cytoscape(self, graph: nx.DiGraph, output_dir: Path) -> Path:
        """Export as Cytoscape.js JSON format."""
        path = output_dir / "knowledge_graph.cyjs.json"

        elements: list[dict] = []

        for node, data in graph.nodes(data=True):
            elements.append(
                {
                    "data": {
                        "id": node,
                        "label": data.get("label", "Entity"),
                        **{k: v for k, v in data.items() if k not in ("label",)},
                    },
                }
            )

        for subj, obj, data in graph.edges(data=True):
            elements.append(
                {
                    "data": {
                        "id": f"{subj}_{obj}",
                        "source": subj,
                        "target": obj,
                        "label": data.get("predicates", ["related_to"])[0],
                    },
                }
            )

        with open(path, "w", encoding="utf-8") as f:
            json.dump({"elements": elements}, f, indent=2, ensure_ascii=False)

        logger.info(f"  Cytoscape.js -> {path}")
        return path
