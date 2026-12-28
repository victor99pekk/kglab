"""Extract once, save the result, and try several resolvers without extracting again.

Run from any directory. No network, model or credentials are needed::

    python examples/05_reuse_extraction.py [OUTPUT_DIRECTORY]

Expected output::

    Extractor calls after extracting: 2
    exact: 3 entities, 2 facts
    separate: 4 entities, 2 facts
    Extractor calls after two graphs: 2
    Same as a direct build: True
    Files: extraction.json
"""

import sys
import tempfile
from pathlib import Path

from kglab import (
    Candidate,
    Pipeline,
    compose,
    datasets,
    load_extraction,
    make_mention,
    save_extraction,
)

VERB = " works at "
calls = 0


def names(document, chunk):
    """Stand in for an expensive model, and count how often it runs."""
    global calls
    calls += 1
    person, found, company = chunk.text.rstrip(".").partition(VERB)
    if not found:
        return []
    middle = chunk.start + len(person) + len(found)
    return [
        make_mention(document, chunk.start, chunk.start + len(person), "PERSON"),
        make_mention(document, middle, middle + len(company), "ORG"),
    ]


def employment(document, chunk, mentions):
    if not mentions:
        return []
    person, company = mentions
    return [Candidate(person.id, "works_at", company.id, chunk.id, chunk.start, chunk.end)]


def separate_mentions(mentions):
    return {mention.id: f"entity:{mention.id}" for mention in mentions}


def main(output: Path) -> None:
    extractor = compose(names, employment)
    extractor.cache_key = {"method": "example-employment", "version": 1}
    recipe = Pipeline.local().replace(extractor=extractor)
    documents = datasets.tiny().documents

    save_extraction(recipe.extract(documents), output / "extraction.json")
    print("Extractor calls after extracting:", calls)

    frozen = load_extraction(output / "extraction.json")
    trial = recipe.replace(resolver=separate_mentions)
    for name, variant in {"exact": recipe, "separate": trial}.items():
        graph = variant.from_extraction(frozen)
        print(f"{name}: {len(graph.entities)} entities, {len(graph.facts)} facts")
    print("Extractor calls after two graphs:", calls)

    same = recipe.from_extraction(frozen).snapshot == recipe.build(documents).snapshot
    print("Same as a direct build:", same)
    print("Files:", ", ".join(path.name for path in output.iterdir()))


if __name__ == "__main__":
    folder = Path(sys.argv[1] if sys.argv[1:] else tempfile.mkdtemp(prefix="kglab-"))
    main(folder)
    print(f"Written to {folder}", file=sys.stderr)
