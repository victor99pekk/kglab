"""Add a relation with a composed extractor, or with one joint extractor.

An extractor receives a document and a chunk, and returns ``(mentions, candidates)``. Every
mention has offsets in the original document. Every candidate cites a passage of its chunk.
Put model clients inside these functions, in your own code.

Run from any directory. Nothing is downloaded or written::

    python examples/04_custom_extractor.py

Expected output::

    composed: Acme acquired Beta, "Acme acquired Beta in 2020."
    joint: Acme acquired Beta, "Acme acquired Beta in 2020."
    Same facts: True
    Composed method can be extended later: True
    Joint method can be extended later: False
"""

import re

from kglab import Candidate, Document, Pipeline, compose, make_mention

ACQUISITION = re.compile(r"(?P<buyer>[A-Z]\w+) acquired (?P<target>[A-Z]\w+)")


def companies(document, chunk):
    """Return the mentions of one chunk. ``chunk.start`` turns chunk offsets into originals."""
    return [
        make_mention(document, chunk.start + start, chunk.start + end, "ORG")
        for match in ACQUISITION.finditer(chunk.text)
        for start, end in (match.span("buyer"), match.span("target"))
    ]


def acquisitions(document, chunk, mentions):
    """Relate the mentions that ``companies`` found in the same chunk."""
    at = {mention.start: mention.id for mention in mentions}
    return [
        Candidate(
            subject=at[chunk.start + match.start("buyer")],
            predicate="acquired",
            object=at[chunk.start + match.start("target")],
            chunk_id=chunk.id,
            start=chunk.start,
            end=chunk.end,
        )
        for match in ACQUISITION.finditer(chunk.text)
    ]


def joint(document, chunk):
    """Find both in one step, as a single model call would."""
    mentions = companies(document, chunk)
    return mentions, acquisitions(document, chunk, mentions)


def main() -> None:
    documents = [Document("Acme acquired Beta in 2020.", source="news", doc_id="news:1")]

    composed = compose(companies, acquisitions)
    # Declare everything that can change the output, such as a model revision or a prompt.
    # Without a cache_key KGLab cannot tell whether saved work is still valid.
    composed.cache_key = {"method": "acquisition-regex", "version": 1}

    recipes = {
        "composed": Pipeline.local().replace(extractor=composed),
        "joint": Pipeline.local().replace(extractor=joint),
    }
    graphs = {name: recipe.build(documents) for name, recipe in recipes.items()}
    for name, graph in graphs.items():
        names = {entity.id: entity.name for entity in graph.entities}
        (fact,) = graph.facts
        (evidence,) = fact.evidence
        passage = documents[0].content[evidence.start : evidence.end]
        print(f'{name}: {names[fact.subject]} acquired {names[fact.object]}, "{passage}"')
    print("Same facts:", graphs["composed"].facts == graphs["joint"].facts)

    for name, recipe in recipes.items():
        known = recipe.preparation_key() is not None
        print(f"{name.capitalize()} method can be extended later: {known}")


if __name__ == "__main__":
    main()
