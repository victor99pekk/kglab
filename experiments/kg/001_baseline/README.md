# Experiment 001: older spaCy baseline

**Status:** completed on 2026-07-30, before the current recipe existed. The files in `results/` are kept as a historical record.

This experiment asked what shape of graph the first spaCy pipeline gives on a small Wikipedia sample. Entities came from the spaCy model `en_core_web_sm`, relations from ontology rules, and names were merged by string similarity with a threshold of 0.85.

## Saved results

| Measure | Value |
|---|---|
| Nodes | 1,792 |
| Edges | 20,580 |
| Triples | 24,413 |
| Completeness | 0.995 |
| Consistency | 1.000 |
| Duplication | 0.091 |
| Legacy overall score | 0.867 |
| Wall time | 11.1 s |

The values come from [results_summary.json](results/results_summary.json). The full graph is in `knowledge_graph.json` in the same folder.

These numbers describe the shape of the graph. The sample has no labels, so they do not say whether the entities and facts are right. The overall score is an average of the other heuristics and is not a measure of quality. Do not use the table as a lower bound for other methods.

The input articles were not saved with the results, and the pipeline has changed since. A new run will therefore not give these numbers.

## Run an experiment

[config.yaml](config.yaml) is the current configuration of this experiment. It can differ from the one that produced the saved results.

**Do not run it unchanged if you want to keep the saved results.** By default, a run writes to `results/` beside the YAML file. It first deletes `metrics.json`, `results_summary.json` and `entity_duplicates.json` there. Copy the YAML file, set `output.dir` in the copy to a new folder, and check that `input.paths` still points to your data. Then run:

```bash
uv run kg-gen --experiment CONFIG
```

To compare methods, use `benchmark.compare` as described in the [usage guide](../../../docs/usage.md#comparisons).
