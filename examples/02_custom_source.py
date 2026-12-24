"""Read posts from your own source with a generator.

KGLab needs no plugin or registration for a new source. Anything that yields ``Document``
objects works. ``fetch_pages`` stands in for your API client and stays in your code.

Run from any directory. Nothing is downloaded or written::

    python examples/02_custom_source.py

Expected output::

    3 posts, 2 facts
    Alice works_at Acme
      forum:101 https://forum.example/101 "Alice works at Acme."
      forum:103 https://forum.example/103 "Alice works at Acme."
    Bob founded Beta
      forum:102 https://forum.example/102 "Bob founded Beta."
    Edited post rejected: document 'forum:101' has different text than at document 1
"""

from collections.abc import Iterator

from kglab import Document, Pipeline


def fetch_pages() -> Iterator[list[dict]]:
    yield [
        {"id": 101, "author": "ann", "body": "Alice works at Acme."},
        {"id": 102, "author": "ben", "body": "Bob founded Beta."},
    ]
    yield [{"id": 103, "author": "cid", "body": "Alice works at Acme."}]


def posts(pages) -> Iterator[Document]:
    for page in pages:
        for post in page:
            yield Document(
                content=post["body"],
                source=f"https://forum.example/{post['id']}",
                # Use the ID of the source system. It must stay the same on every read.
                doc_id=f"forum:{post['id']}",
                metadata={"author": post["author"]},
            )


def main() -> None:
    graph = Pipeline.local().build(posts(fetch_pages()))

    documents = {document.doc_id: document for document in graph.snapshot.extraction.documents}
    names = {entity.id: entity.name for entity in graph.entities}
    print(f"{len(documents)} posts, {len(graph.facts)} facts")
    for fact in sorted(graph.facts, key=lambda fact: names[fact.subject]):
        print(names[fact.subject], fact.predicate, names[fact.object])
        for evidence in fact.evidence:
            document = documents[evidence.source]
            passage = document.content[evidence.start : evidence.end]
            print(f'  {document.doc_id} {document.source} "{passage}"')

    # One ID with two texts is an error, so an edit is never mixed in silently.
    edited = {"id": 101, "author": "ann", "body": "Alice works at Beta."}
    try:
        Pipeline.local().build(posts([*fetch_pages(), [edited]]))
    except ValueError as error:
        print("Edited post rejected:", str(error).removeprefix("document 4: "))


if __name__ == "__main__":
    main()
