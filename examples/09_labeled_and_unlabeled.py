"""See what a labeled task can tell you that an unlabeled snapshot cannot.

The packaged tiny task has labels, so a graph gets precision, recall and F1. The Wikipedia
sample in this repository has none, so a graph only gets counts. The reference patterns
accept a few exact sentence shapes and find nothing in these articles. An empty graph is
the correct result here. Use your own extractor for real text.

Run from any directory of a checkout. No network, model or credentials are needed::

    python examples/09_labeled_and_unlabeled.py

Expected output::

    tiny: 2 documents, 2 chunks, 2 facts
      labels: scored, fact F1 1.000
    wikipedia sample: 12 documents, 155 chunks, 0 facts
      labels: no_labels, fact F1 None
"""

from pathlib import Path

from kglab import Pipeline, benchmark, datasets

ARTICLES = Path(__file__).resolve().parents[1] / "tutorial/data/wikipedia/connected.jsonl"


def main() -> None:
    corpora = {
        "tiny": datasets.tiny(),
        # For a new sample, install the data extra and replace this line with an explicit
        # download: datasets.wikipedia(path="sample.jsonl", count=10, seed=7)
        "wikipedia sample": datasets.from_paths([ARTICLES]),
    }
    for name, dataset in corpora.items():
        report = benchmark.compare({"local": Pipeline.local()}, dataset=dataset)
        metrics = report.results["local"]["metrics"]
        counts, facts = metrics["counts"], metrics["facts"]
        f1 = None if facts["f1"] is None else f"{facts['f1']:.3f}"
        print(
            f"{name}: {counts['documents']} documents, {counts['chunks']} chunks, "
            f"{counts['facts']} facts"
        )
        print(f"  labels: {facts['status']}, fact F1 {f1}")


if __name__ == "__main__":
    main()
