"""Build, append, reopen and export a small labeled graph.

Run from any directory. No network, model or credentials are needed::

    python examples/01_quickstart.py [OUTPUT_DIRECTORY]

Expected output::

    A+B: 2 documents, 2 chunks, 4 occurrences, 3 entities, 2 facts, 7 nodes
      Alice works_at Acme, cited in A
      Bob works_at Acme, cited in B
    A+B+C+D: 4 documents, 4 chunks, 6 occurrences, 3 entities, 2 facts, 11 nodes
      Alice works_at Acme, cited in A, D
      Bob works_at Acme, cited in B
    Reopened from SQLite without a difference: True
    Files: base.json, expanded.db, graph.graphml
"""

import sys
import tempfile
from pathlib import Path

from kglab import Graph, Pipeline, SQLiteStore, datasets


def show(title: str, graph: Graph) -> None:
    extraction = graph.snapshot.extraction
    print(
        f"{title}: {len(extraction.documents)} documents, {len(extraction.chunks)} chunks, "
        f"{len(extraction.mentions)} occurrences, {len(graph.entities)} entities, "
        f"{len(graph.facts)} facts, {graph.to_networkx().number_of_nodes()} nodes"
    )
    names = {entity.id: entity.name for entity in graph.entities}
    lines = []
    for fact in graph.facts:
        sources = ", ".join(evidence.source for evidence in fact.evidence)
        lines.append(
            f"  {names[fact.subject]} {fact.predicate} {names[fact.object]}, cited in {sources}"
        )
    print("\n".join(sorted(lines)))


def main(output: Path) -> None:
    sample = datasets.tiny()
    recipe = Pipeline.local()

    graph = recipe.build(sample.documents)
    graph.validate()
    show("A+B", graph)
    graph.save(output / "base.json")

    # C says "Alice never worked at Beta.", which is not a fact. D repeats the text of A
    # under another ID, so it is a second source for the same fact.
    expanded = recipe.add(Graph.load(output / "base.json"), documents=sample.more_documents)
    show("A+B+C+D", expanded)

    store = SQLiteStore(output / "expanded.db")
    expanded.save(store)
    restored = Graph.load(store)
    print("Reopened from SQLite without a difference:", restored.snapshot == expanded.snapshot)

    restored.export(output / "graph.graphml")
    print("Files:", ", ".join(sorted(path.name for path in output.iterdir())))


if __name__ == "__main__":
    folder = Path(sys.argv[1] if sys.argv[1:] else tempfile.mkdtemp(prefix="kglab-"))
    main(folder)
    print(f"Written to {folder}", file=sys.stderr)
