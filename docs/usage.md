# Usage guide

This guide lists common tasks. For a first walkthrough, start with the [tutorial](tutorial.md).

## Install

KGLab supports Python 3.11 and 3.12. Follow the [README](../README.md#install), then run commands with `uv run --no-sync`, or activate `.venv`. The core install needs no model, GPU or server. The [list of extras](../README.md#optional-extras) shows what optional features need.

## Command line

Start with the [runnable commands and sample files](../README.md#command-line). For your own data, replace the `--input` paths and choose new output files. `build` and `add` print totals for the saved graph. Zero facts means the local patterns found no supported statement. Try [a custom extractor](../examples/04_custom_extractor.py) to handle other sentences.

| Command | Result |
|---|---|
| `build` | Reads documents and writes a new graph |
| `add` | Reads a graph and new documents, and writes the combined graph to a new file |
| `export` | Writes a GraphML file for other tools |
| `benchmark` | Compares exact resolution with a variant that never merges mentions, on the packaged example |
| `--experiment` | Runs an experiment from a YAML file |

`build` and `add` use `Pipeline.local()`. `benchmark` compares it with a variant that changes only the resolver. To use your own steps, write a short Python program. `kg-gen --help` lists all options.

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

Use `Graph.load("graph.json")` or `Graph.load(SQLiteStore("graph.db"))`. A plain path selects JSON. KGLab rejects conflicting output extensions so a JSON write cannot replace a `.db` file. A write either succeeds completely or leaves the old file as it was. An existing target is an error unless you pass `overwrite=True`.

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

Run the [offline example](../experiments/kg/001_baseline/config.yaml) from the repository root.

```bash
uv run --locked kg-gen --experiment experiments/kg/001_baseline/config.yaml
```

This builds three entities and two facts from the first two documents of the tiny dataset. The command creates `outputs/` beside the YAML file. It refuses to overwrite an existing directory. The saved research in `results/` is separate.

For your own experiment, use a YAML file like this one. Paths resolve relative to the file, even when you run the command from another directory.

```yaml
name: local posts
input:
  paths: [posts.jsonl]
pipeline:
  variant: baseline
  build: {method: sqlite, graphml: true}
output:
  dir: posts-run
```

Choose either `input.paths` or `input.dataset: {name: tiny}`. The example above writes matching JSON and SQLite snapshots, a GraphML view, metrics, a run manifest and a results summary. Reopen `knowledge_graph.db` with `Graph.load(SQLiteStore(path))`. The CLI uses `results/` if you omit `output.dir`. Pick a new directory for every run. Direct Python calls to the older `BenchmarkRunner` may replace files.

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
- **The older steps drop short text.** With default settings, a document under 200 characters or 40 words is removed. If no documents or chunks survive, the run stops with an error. Use the local recipe for short inputs.
- **Check the snapshot when loading older files.** Current local experiments include a complete snapshot. `Graph.load` validates the graph and its citations against that snapshot. For older files without extraction records, rebuild from the sources or use `create_graph_store("json", path=...)` for read access.

An extraction saved by another version of a step is not reused automatically. A different fingerprint makes `add` fail. Build again from the sources in that case.
