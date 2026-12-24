# Usage guide

This guide lists common tasks. For a first walkthrough, start with the [tutorial](tutorial.md).

## Install

KGLab supports Python 3.11 and 3.12. Follow the [README](../README.md#install), then run commands with `uv run`, or activate `.venv`. The core install needs no model, GPU or server. The [list of extras](../README.md#optional-extras) shows what optional features need.

## Command line

```bash
kg-gen build --input a.jsonl --output a.json
kg-gen add --graph a.json --input b.jsonl --output ab.json
kg-gen export --graph ab.json --output ab.graphml
kg-gen benchmark --dataset tiny --output report.json
kg-gen --experiment CONFIG
```

| Command | Result |
|---|---|
| `build` | Reads documents and writes a new graph |
| `add` | Reads a graph and new documents, and writes the combined graph to a new file |
| `export` | Writes a GraphML file for other tools |
| `benchmark` | Compares exact resolution with a variant that never merges mentions, on the packaged example |
| `--experiment` | Runs an experiment from a YAML file |

The first four commands use the same recipe as `Pipeline.local()`. To use your own steps, write a short Python program. `kg-gen --help` lists all options.

## Python tasks

| Task | Code | Example |
|---|---|---|
| Read files | `datasets.from_paths(["posts.jsonl"])` | [Input data](input_data_format.md) |
| Read another source | `recipe.build(my_generator())` | [02](../examples/02_custom_source.py) |
| Change the resolver | `recipe.replace(resolver=my_resolver)` | [03](../examples/03_custom_resolver.py) |
| Change the extractor | `recipe.replace(extractor=compose(entities, relations))` | [04](../examples/04_custom_extractor.py) |
| Save an extraction | `save_extraction(recipe.extract(documents), "extraction.json")` | [05](../examples/05_reuse_extraction.py) |
| Extend a graph | `recipe.add(graph, documents=new)` | [06](../examples/06_append_and_sqlite.py) |
| Retrieve passages, export rows | Read `graph.facts` and their evidence | [07](../examples/07_retrieval_and_evidence.py) |
| Review a saved result of another system | `load_predictions("result.json").describe()` | [08](../examples/08_saved_external_result.py) |
| Compare methods | `benchmark.compare({"base": a, "trial": b}, dataset=data)` | [03](../examples/03_custom_resolver.py) |

KGLab stops at the graph. Prompts, answer generation and model training belong to your own code. Example 07 shows how to take passages and reviewed rows from one saved graph.

## Storage

| Target | Complete copy | Use |
|---|---|---|
| `graph.save("graph.json")` | Yes | Default. Readable and easy to share. |
| `graph.save(SQLiteStore("graph.db"))` | Yes | One database file, replaced as a whole. |
| `graph.export("graph.graphml")` | No | Viewing in other graph tools. |
| [Neo4j](neo4j_setup.md) | No | Browsing and queries on a server. |

`Graph.load` reads both complete forms and checks them. A write either succeeds completely or leaves the old file as it was. An existing target is an error unless you pass `overwrite=True`.

Loading, extending and saving hold the whole graph in memory, for SQLite too.

## Comparisons

There are three kinds of measurement. They answer different questions:

| Question | Use | Needs |
|---|---|---|
| Which facts and merges are right, and what changed? | `benchmark.compare` | Labels for scores. Differences work without them. |
| How does one step behave alone? | `Benchmark.<Stage>().run(...)` | Gold data for that step |
| What shape does a graph have? | `kglab.kg_eval.metrics` and `structural` | Only the graph |

Only the first one measures the facts of a whole graph. `overall_score` in older reports is an average of shape heuristics. It is not a quality score, and new code should not use it.

The stage benchmarks run only a step that the pipeline itself would run, and report `unsupported` for others. The [benchmarking notebook](../tutorial/benchmarking.ipynb) runs them and explains their numbers.

## YAML experiments

`kg-gen --experiment CONFIG` runs one of the older pipelines on files and writes its graph and a summary to an output folder. See the [template](../experiments/kg/_template/config.yaml).

**Use a new output folder for every run.** At the start of a run, `BenchmarkRunner` deletes `metrics.json`, `results_summary.json` and `entity_duplicates.json` in the output folder, so that a failed run cannot show old numbers. The default folder is `results/` beside the YAML file. For `experiments/kg/001_baseline` it holds saved research results, so set another `output.dir` first.

## Move from older code

`Baseline`, `Semantic` and the stage modules still work for existing programs. Use the recipe for new work.

| Older | Now |
|---|---|
| `from kglab.pipelines import Baseline` with `execute()` | `from kglab import Pipeline`, then `Pipeline.local().build(documents)` |
| `from kglab.pipelines import Pipeline` (abstract class) | Unchanged. It is a different class than `kglab.Pipeline`. |
| `from kglab._shared import Document` | `from kglab import Document` |
| A subclass that overrides `build_kg` | `Pipeline.local().replace(...)` with one function |
| `BuildConfig(method="sqlite")` | `graph.save(SQLiteStore("graph.db"))` |
| `metrics.evaluate(...)["overall_score"]` | `benchmark.compare(...)` with labels. The key is no longer returned by default. |
| `kg-gen` with `run`, `quick`, `curate`, `scrape` or `evaluate` | Removed. See [Command line](#command-line). |

Three changes can surprise you:

- **`Baseline()` with default settings now uses the local recipe.** It needs no spaCy model and finds only the two sentence shapes of the reference patterns. Any explicit preprocessing, extraction, resolution, linking or ontology setting selects the older steps for the whole run.
- **The older steps drop short text.** With default settings, a document under 200 characters or 40 words is removed. A small test corpus can therefore give an empty graph.
- **An old `knowledge_graph.json` cannot become a `Graph`.** It has no source offsets, so `Graph.load` rejects it. Build again from the source documents, or read it with `create_graph_store("json", path=...)`.

An extraction saved by another version of a step is not reused automatically. A different fingerprint makes `add` fail. Build again from the sources in that case.
