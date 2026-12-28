"""Use one saved graph for passage retrieval and for exporting reviewed evidence rows.

KGLab stops at the graph. Ranking, prompts, answers and model training belong to your own
code. Both functions below read the same snapshot, so a passage that you retrieve and a row
that you export have the same source and offsets.

Run from any directory. No network, model or credentials are needed::

    python examples/07_retrieval_and_evidence.py [OUTPUT_DIRECTORY]

Expected output::

    Passages about Alice:
      A[0:20] "Alice works at Acme."
      D[0:20] "Alice works at Acme."
    Reviewed rows: 2 of 3
      Alice works_at Acme, A[0:20]
      Alice works_at Acme, D[0:20]
    Files: evidence.jsonl, graph.json
"""

import json
import sys
import tempfile
from pathlib import Path

from kglab import Graph, Pipeline, datasets


def evidence_rows(graph: Graph) -> list[dict]:
    """Return one row for each cited passage, with its exact source text."""
    documents = {document.doc_id: document for document in graph.snapshot.extraction.documents}
    names = {entity.id: entity.name for entity in graph.entities}
    rows = [
        {
            "subject": names[fact.subject],
            "predicate": fact.predicate,
            "object": names[fact.object],
            "doc_id": evidence.source,
            "start": evidence.start,
            "end": evidence.end,
            "text": documents[evidence.source].content[evidence.start : evidence.end],
        }
        for fact in graph.facts
        for evidence in fact.evidence
        if evidence.chunk_id is not None  # A manual source has no passage.
    ]
    return sorted(rows, key=lambda row: (row["doc_id"], row["start"]))


def passages(graph: Graph, name: str) -> list[dict]:
    """Return the passages that support a fact about one entity name."""
    return [row for row in evidence_rows(graph) if name in (row["subject"], row["object"])]


def accepted(row: dict[str, object]) -> bool:
    """Stand in for a person who reads each passage and decides."""
    return row["subject"] == "Alice"


def main(output: Path) -> None:
    sample = datasets.tiny()
    built = Pipeline.local().build([*sample.documents, *sample.more_documents])
    built.save(output / "graph.json")
    graph = Graph.load(output / "graph.json")

    print("Passages about Alice:")
    for row in passages(graph, "Alice"):
        print(f'  {row["doc_id"]}[{row["start"]}:{row["end"]}] "{row["text"]}"')

    rows = evidence_rows(graph)
    reviewed = [row for row in rows if accepted(row)]
    lines = [json.dumps(row, ensure_ascii=False) + "\n" for row in reviewed]
    (output / "evidence.jsonl").write_text("".join(lines), encoding="utf-8")
    print(f"Reviewed rows: {len(reviewed)} of {len(rows)}")
    for row in reviewed:
        fact = f"{row['subject']} {row['predicate']} {row['object']}"
        print(f"  {fact}, {row['doc_id']}[{row['start']}:{row['end']}]")
    print("Files:", ", ".join(sorted(path.name for path in output.iterdir())))


if __name__ == "__main__":
    folder = Path(sys.argv[1] if sys.argv[1:] else tempfile.mkdtemp(prefix="kglab-"))
    main(folder)
    print(f"Written to {folder}", file=sys.stderr)
