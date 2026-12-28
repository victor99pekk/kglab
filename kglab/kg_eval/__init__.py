"""KG Evaluation: measure quality, structure, coverage.

Snapshot API, for the actual entities and facts:
    from kglab.kg_eval import score, differences

    report = score(snapshot, labels)       # counts, precision, recall, F1 and the errors
    changes = differences(before, after)   # merges, splits, changed facts and evidence

Function API for graph dicts (descriptive heuristics, not correctness):
    from kglab.kg_eval import metrics, structural, evaluate_kg

    report = metrics.evaluate(graph, entities, triples)
    audit = structural.run(graph, entities, triples, ontology_path="configs/default_ontology.yaml")
    report = evaluate_kg(kg, output_dir="output/")  # one-shot quality + structural

Class API:
    from kglab.kg_eval import BaseEvaluator, QualityEvaluator, StructuralAuditor, AccuracyEvaluator
"""

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from kglab._shared.records import Snapshot
from kglab.kg_eval._base import BaseEvaluator
from kglab.kg_eval.comparison import differences, score
from kglab.kg_eval.metrics import AccuracyEvaluator, QualityEvaluator
from kglab.kg_eval.structural import StructuralAuditor
from kglab.kg_export.graph_store import Neo4jGraphStore

# ── Function API ────────────────────────────────────────────────

metrics = SimpleNamespace()
metrics.evaluate = lambda graph, entities, triples, *, legacy_overall_score=False: (
    QualityEvaluator(legacy_overall_score=legacy_overall_score).evaluate(graph, entities, triples)
)
metrics.completeness = lambda entities: QualityEvaluator().completeness(entities)

structural = SimpleNamespace()
structural.run = lambda graph, entities, triples, ontology_path=None: (
    StructuralAuditor(ontology_path=ontology_path).evaluate(graph, entities, triples)
)


def evaluate_kg(
    kg: dict[str, Any] | None,
    output_dir: str | Path | None = None,
    llm_client: Any = None,
    *,
    legacy_overall_score: bool = True,
) -> dict[str, Any]:
    """Evaluate a built KG — the standalone replacement for ``Pipeline.evaluate``.

    Snapshots use the same descriptive counts as paired comparisons, with
    no labels. Legacy results use quality metrics and a structural audit.
    With ``output_dir``, writes ``metrics.json``.

    Pipelines with no in-memory graph (e.g. Neo4j-backed streaming
    pipelines) have nothing to score here; if they already wrote
    ``metrics.json`` themselves, it is left untouched.

    Args:
        kg: Dict with ``graph``, ``entities``, ``triples`` keys (as returned
            by ``Pipeline.execute`` / ``build_kg``).
        output_dir: If given, write ``metrics.json`` here.
        llm_client: Optional ``(prompt: str) -> str`` callable for accuracy eval.
        legacy_overall_score: For legacy results keep ``overall_score``, marked with
            ``overall_score_mode="legacy_heuristic"``. The CLI and ``BenchmarkResult``
            still read it from ``metrics.json``. It does not measure correctness.

    Returns:
        The evaluation report dict.
    """
    graph = (kg or {}).get("graph")
    snapshot = (kg or {}).get("snapshot")
    entities = (kg or {}).get("entities", [])
    triples = (kg or {}).get("triples", [])

    # Fall back to materialising a GraphStore when the KG dict has no
    # nx.DiGraph.  Neo4j stores are NOT materialised (that would defeat
    # streaming) — they fall through to the stats-only branch below.
    if graph is None:
        store = (kg or {}).get("graph_store")
        if store is not None and not isinstance(store, Neo4jGraphStore):
            graph = store.to_networkx()

    if isinstance(snapshot, Snapshot):
        # A traversal view also contains documents, chunks and a row per citation.
        # Count each domain fact once, even when several sources support it.
        report = score(snapshot)
        report["num_entities"] = len(snapshot.entities)
        report["num_triples"] = len(snapshot.facts)
        if graph is not None:
            report["num_nodes"] = graph.number_of_nodes()
            report["num_edges"] = graph.number_of_edges()
    elif graph is not None:
        report = metrics.evaluate(
            graph, entities, triples, legacy_overall_score=legacy_overall_score
        )
        report["structural_audit"] = structural.run(graph, entities, triples)
        report["num_entities"] = len(entities)
    else:
        # No in-memory graph to score (e.g. streaming pipelines in Neo4j).
        stats = (kg or {}).get("neo4j_stats", {})
        report = {
            "num_nodes": stats.get("nodes_written", 0),
            "num_edges": stats.get("edges_written", 0),
            "num_entities": len(entities),
            "num_triples": len(triples),
        }

    if llm_client is not None and graph is not None:
        if isinstance(snapshot, Snapshot):
            ids = {e.id for e in snapshot.entities}
            entities = [e for e in entities if e["id"] in ids]
            triples = [t[:4] for t in triples if t[0] in ids and t[2] in ids]
        report["accuracy"] = AccuracyEvaluator(llm_client=llm_client).evaluate(
            graph, entities, triples
        )

    if output_dir is not None:
        path = Path(output_dir) / "metrics.json"
        if graph is None and path.exists():
            # Respect a metrics.json the pipeline wrote itself.
            return report
        path.write_text(json.dumps(report, indent=2, default=str))
    return report


__all__ = [
    "AccuracyEvaluator",
    "BaseEvaluator",
    "QualityEvaluator",
    "StructuralAuditor",
    "differences",
    "evaluate_kg",
    "metrics",
    "score",
    "structural",
]
