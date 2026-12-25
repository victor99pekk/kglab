# Experiment 001

Run the offline baseline from the repository root with a fresh output directory.

```bash
uv run --locked kg-gen --experiment experiments/kg/001_baseline/config.yaml
```

[config.yaml](config.yaml) selects the first two documents from the packaged tiny dataset. The rules find two employment facts linking Alice and Bob to one shared Acme. The graph contains three entities and seven total nodes. The runner reports descriptive counts. Use [paired comparisons](../../../docs/usage.md#comparisons) for labeled scores.

The CLI creates `outputs/` beside the YAML file and refuses to reuse an existing directory. To repeat the run, change `output.dir` to a new name. The graph in `outputs/knowledge_graph.json` contains a complete snapshot for `Graph.load`, `kg-gen add` and `kg-gen export`.

## Historical spaCy baseline

The files in `results/` record an earlier experiment completed on 2026-07-30. The current example leaves that directory untouched.

This experiment asked what shape of graph the first spaCy pipeline gives on a small Wikipedia sample. Entities came from the spaCy model `en_core_web_sm`, relations from ontology rules, and names were merged by string similarity with a threshold of 0.85.

### Saved results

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
