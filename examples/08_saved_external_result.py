"""Review the saved result of another system, and compare it only if that is justified.

Systems such as KGGen return names and relations without saying where they come from. Such
a file can be described but not scored, since KGLab never guesses a passage, type or label.
A file that also has spans, types, cited passages and a predicate mapping can take part in
a comparison like any other pipeline.

Both files in ``data/`` were written by hand for this example. They show the format and say
nothing about the quality of any system.

Limits of every comparison with a saved result:

* The digest proves which documents were used, not which system made the predictions.
* The time of a replay says nothing about the speed or cost of the original system.
* Two tiny documents show how scoring works. They cannot rank methods.

Run from any directory. Nothing is downloaded or written::

    python examples/08_saved_external_result.py

Expected output::

    kggen_shaped.json: descriptive_only, 3 entities, 2 relations
      the file is marked as synthetic
      missing entity spans for 'Acme', 'Alice', 'Bob'
      missing relation evidence for ['Alice', 'is employed by', 'Acme'], ['Bob', 'works for', 'Acme']
      missing predicate mappings for 'is employed by', 'works for'
    hand_annotation.json: complete, 2 entities, 1 relations
    local: precision 1.000, recall 1.000
    imported: precision 1.000, recall 0.500
      missing: bob works_at acme
"""

from pathlib import Path

from kglab import Pipeline, benchmark, datasets
from kglab.benchmark_pipeline.imported import load_predictions

DATA = Path(__file__).resolve().parent / "data"


def main() -> None:
    saved = {
        name: load_predictions(DATA / name)
        for name in ("kggen_shaped.json", "hand_annotation.json")
    }
    for name, predictions in saved.items():
        review = predictions.describe()
        counts = review["counts"]
        print(
            f"{name}: {review['status']}, {counts['entities']} entities, "
            f"{counts['relations']} relations"
        )
        for reason in review["reasons"]:
            print(f"  {reason}")

    # as_pipeline() raises an error for an incomplete file and lists the same reasons.
    imported = saved["hand_annotation.json"].as_pipeline()
    report = benchmark.compare(
        {"local": Pipeline.local(), "imported": imported}, dataset=datasets.tiny()
    )
    for name, result in report.results.items():
        facts = result["metrics"]["facts"]
        print(f"{name}: precision {facts['precision']:.3f}, recall {facts['recall']:.3f}")
        for triple in facts["missing"]:
            print("  missing:", " ".join(key.split(":")[-1] for key in triple))


if __name__ == "__main__":
    main()
