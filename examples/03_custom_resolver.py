"""Replace the resolver, and measure the change against your own labels.

A resolver receives all mentions and returns one entity ID for each mention ID. The first
pipeline of a comparison is the control. Both recipes prepare the text in the same way,
so the extraction runs once and is shared.

Run from any directory. No network, model or credentials are needed::

    python examples/03_custom_resolver.py [OUTPUT_DIRECTORY]

Expected output::

    exact: 4 entities, fact F1 0.500
    aliases: 3 entities, fact F1 1.000, extraction shared with exact
    Changed settings: resolver
    merge: 'Acme' (A[15:19]), 'Acme Corp' (B[13:22]) became one entity 'Acme Corp'
    endpoints_changed: Bob works_at Acme Corp became Bob works_at Acme Corp (B[0:23])
    Files: comparison.json
"""

import sys
import tempfile
from pathlib import Path

from kglab import Dataset, Document, Labels, Pipeline, benchmark, make_mention

ALIASES = {"Acme Corp": "Acme"}


def by_alias(mentions):
    """Treat the names in ALIASES as equal, and never merge across types."""
    return {m.id: f"entity:{m.type}:{ALIASES.get(m.name, m.name)}" for m in mentions}


def labeled_dataset() -> Dataset:
    a = Document("Alice works at Acme.", source="notes", doc_id="A")
    b = Document("Bob works at Acme Corp.", source="notes", doc_id="B")
    # Labels name the typed occurrences in the text, not the entities of any pipeline.
    clusters = {
        make_mention(a, 0, 5, "PERSON").id: "alice",
        make_mention(a, 15, 19, "ORG").id: "acme",
        make_mention(b, 0, 3, "PERSON").id: "bob",
        make_mention(b, 13, 22, "ORG").id: "acme",
    }
    facts = (("alice", "works_at", "acme"), ("bob", "works_at", "acme"))
    return Dataset((a, b), labels=Labels(facts=facts, clusters=clusters))


def main(output: Path) -> None:
    exact = Pipeline.local()
    aliases = exact.replace(resolver=by_alias)
    report = benchmark.compare({"exact": exact, "aliases": aliases}, dataset=labeled_dataset())

    for name, result in report.results.items():
        metrics = result["metrics"]
        shared = f", extraction shared with {result['shared_with']}" if result["replayed"] else ""
        print(
            f"{name}: {metrics['counts']['entities']} entities, "
            f"fact F1 {metrics['facts']['f1']:.3f}{shared}"
        )
    changes = report.differences(limit=5)
    print("Changed settings:", ", ".join(changes[0]["changed_settings"]))
    for change in changes:
        print(f"{change['kind']}: {change['summary']}")

    report.save(output / "comparison.json")
    print("Files:", ", ".join(path.name for path in output.iterdir()))


if __name__ == "__main__":
    folder = Path(sys.argv[1] if sys.argv[1:] else tempfile.mkdtemp(prefix="kglab-"))
    main(folder)
    print(f"Written to {folder}", file=sys.stderr)
