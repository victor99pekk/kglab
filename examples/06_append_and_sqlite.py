"""Keep one growing graph in SQLite, with a reviewed fact of your own.

Run from any directory. No network, model or credentials are needed::

    python examples/06_append_and_sqlite.py [OUTPUT_DIRECTORY]

Expected output::

    First batch: 2 documents, 2 facts
    With a reviewed fact: 2 documents, 3 facts
    Second batch: 4 documents, 3 facts
    Second batch again: 4 documents, 3 facts
    Alice mentors Bob, source review:2026-12-01
    Conflict: Conflicting text revision for document 'A'
    Stored graph is unchanged: True
    Files: graph.db
"""

import sys
import tempfile
from pathlib import Path

from kglab import Document, Evidence, Fact, Graph, Pipeline, SQLiteStore, datasets


def show(title: str, graph: Graph) -> None:
    documents = graph.snapshot.extraction.documents
    print(f"{title}: {len(documents)} documents, {len(graph.facts)} facts")


def main(output: Path) -> None:
    sample = datasets.tiny()
    recipe = Pipeline.local()
    store = SQLiteStore(output / "graph.db")

    show("First batch", recipe.build(sample.documents, store=store))

    # A reviewed fact names a source instead of a passage. It is kept on every append.
    graph = Graph.load(store)
    people = {entity.name: entity.id for entity in graph.entities}
    review = Fact(people["Alice"], "mentors", people["Bob"], (Evidence("review:2026-12-01"),))
    graph = graph.add_facts([review])
    # Nothing is replaced unless you say so.
    graph.save(store, overwrite=True)
    show("With a reviewed fact", graph)

    for title in ("Second batch", "Second batch again"):
        graph = recipe.add(Graph.load(store), documents=sample.more_documents)
        graph.save(store, overwrite=True)
        show(title, Graph.load(store))

    names = {entity.id: entity.name for entity in graph.entities}
    for fact in graph.facts:
        if fact.predicate == "mentors":
            source = fact.evidence[0].source
            print(f"{names[fact.subject]} mentors {names[fact.object]}, source {source}")

    # A changed text needs a new ID, or a rebuild from the sources.
    changed = Document("Alice works at Beta.", source="kglab:tiny/A", doc_id="A")
    try:
        recipe.add(graph, documents=[changed])
    except ValueError as error:
        print("Conflict:", error)
    print("Stored graph is unchanged:", Graph.load(store).snapshot == graph.snapshot)
    print("Files:", ", ".join(path.name for path in output.iterdir()))


if __name__ == "__main__":
    folder = Path(sys.argv[1] if sys.argv[1:] else tempfile.mkdtemp(prefix="kglab-"))
    main(folder)
    print(f"Written to {folder}", file=sys.stderr)
