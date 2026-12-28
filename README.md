# KGLab

[![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12-blue)](https://www.python.org/)
[![License](https://img.shields.io/badge/license-MIT-green)](LICENSE)

KGLab is a Python library for research on building knowledge graphs from text. You combine small functions into a recipe, build a graph, and compare two recipes on the same documents. Every extracted fact cites the exact passage it came from.

It is for researchers who want to change one step, such as extraction or entity resolution, and see what that change did. The built-in extraction is a small reference method for a few English sentence shapes. Bring your own extractor for real text.

## Install

Use the `integration/kglab` branch for this version. **The `kglab` package on PyPI is unrelated.** Install [uv](https://docs.astral.sh/uv/) and Git, then run these commands in a terminal. KGLab supports Python 3.11 and 3.12.

```bash
git clone --branch integration/kglab https://github.com/victor99pekk/kglab.git
cd kglab
uv sync --locked --python 3.12
uv run --no-sync python examples/01_quickstart.py
```

The example runs offline without a model or credentials. It prints the results below and the path to a fresh temporary directory containing the files.

```text
A+B: 2 documents, 2 chunks, 4 occurrences, 3 entities, 2 facts, 7 nodes
  Alice works_at Acme, cited in A
  Bob works_at Acme, cited in B
A+B+C+D: 4 documents, 4 chunks, 6 occurrences, 3 entities, 2 facts, 11 nodes
  Alice works_at Acme, cited in A, D
  Bob works_at Acme, cited in B
Reopened from SQLite without a difference: True
Files: base.json, expanded.db, graph.graphml
```

## Build a graph

Start Python with `uv run --no-sync python` from the repository root. Each Python example below works on its own. Use fresh output paths when repeating an example, since KGLab protects existing files.

```python
from kglab import Graph, Pipeline, datasets

sample = datasets.tiny()
recipe = Pipeline.local()

graph = recipe.build(sample.documents)
graph.save("output/base.json")
print(len(graph.entities), "entities,", len(graph.facts), "facts")

# Later, add new documents to the saved graph.
expanded = recipe.add(Graph.load("output/base.json"), documents=sample.more_documents)
print([len(fact.evidence) for fact in expanded.facts], "passages for each fact")
expanded.export("output/graph.graphml")
```

```text
3 entities, 2 facts
[2, 1] passages for each fact
```

The two documents are "Alice works at Acme." and "Bob works at Acme.". The later batch repeats Alice's sentence, which adds a second passage to the same fact. It also contains "Alice never worked at Beta.", which adds no fact.

To use your own files, replace `datasets.tiny()` with `datasets.from_paths("posts.jsonl")` and use `recipe.build(sample.documents)`. For other sources, pass a [generator of documents](examples/02_custom_source.py) to `build`. See the [tutorial](docs/tutorial.md#3-trace-a-fact-to-its-source) to trace a fact to the original text.

The JSON file can be reopened and extended. GraphML is a view for other tools. For SQLite use `graph.save(SQLiteStore("output/base.db"))` and `Graph.load(SQLiteStore("output/base.db"))` with `SQLiteStore` imported from `kglab`.

## Compare two methods

Replace one step and compare the result with the original. The first pipeline is the control.

```python
from kglab import Pipeline, benchmark, datasets

sample = datasets.tiny()
recipe = Pipeline.local()


def separate_mentions(mentions):
    """Give every mention its own entity, so nothing is merged."""
    return {mention.id: f"entity:{mention.id}" for mention in mentions}


trial = recipe.replace(resolver=separate_mentions)
report = benchmark.compare({"base": recipe, "trial": trial}, dataset=sample)
print(report.summary())
report.save("output/comparison.json")
```

```text
2 pipeline(s) on 2 document(s). Control: base
Labels: 2 facts, 4 occurrences

pipeline  entities  facts  precision  recall     f1  merges f1  seconds
base             3      2      1.000   1.000  1.000      1.000    0.001
trial            4      2      0.500   0.500  0.500      0.000    0.000

trial: used the extraction of base, so its time excludes that work
trial: 2 difference(s) from base (1 split, 1 endpoints_changed)
```

`report.differences(limit=5)` lists each change with its source passage. Times vary between runs.

## Command line

Run these commands from the repository root in a terminal. The [first input](examples/data/first.jsonl) introduces Maya and Atlas. The [second](examples/data/more.jsonl) adds Lee. Both ship with the clone.

```bash
uv run --no-sync kg-gen build --input examples/data/first.jsonl --output output/demo/first.json
uv run --no-sync kg-gen add --graph output/demo/first.json --input examples/data/more.jsonl --output output/demo/both.json
uv run --no-sync kg-gen export --graph output/demo/both.json --output output/demo/both.graphml
uv run --no-sync kg-gen benchmark --dataset tiny --output output/demo/report.json
```

The combined graph has three entities and two facts. The last command benchmarks two resolvers on the separate, labeled `tiny` dataset. To repeat the commands, change `output/demo` to a fresh directory throughout.

For your own [input data](docs/input_data_format.md), start with one JSON object per line, such as `{"id":"post-1","text":"Maya founded Atlas."}`.

## Read results with care

**Scores need labels.** `datasets.tiny()` has two documents and complete labels, so a graph gets precision, recall and F1. It shows that scoring works. It is far too small to rank methods. A Wikipedia sample has no labels, so KGLab reports only counts and differences for it.

**The reference patterns are narrow.** `Pipeline.local()` accepts whole English sentences of the form "PERSON works at ORG" and "PERSON founded ORG". It skips everything else, including negation, questions, other tenses and longer sentences. On the 12 Wikipedia articles in `tutorial/data/wikipedia/` it finds no facts at all. [Example 09](examples/09_labeled_and_unlabeled.py) shows both cases.

**Other languages need your own steps.** The local chunker and extractor reject text that is not English.

**A citation is not a proof.** It shows where a fact came from. Whether the passage supports the fact is a separate check.

## Optional extras

The core install covers everything above. Add an extra only for the feature that needs it, for example `uv sync --locked --extra data`.

| Extra | Needed for |
|---|---|
| `data` | Downloading a Wikipedia sample with `datasets.wikipedia` |
| `dedup` | MinHash deduplication in older pipelines |
| `spacy` | spaCy extraction in older pipelines. Install the selected model separately. |
| `embeddings` | Embedding-based chunking, semantic deduplication and resolution |
| `curation` | Optional model-based text curation |
| `scraper` | Optional link enrichment for saved Wikipedia articles |
| `neo4j` | [Uploading a graph to Neo4j](docs/neo4j_setup.md) |
| `llm` | The older LLM extractors, which call a paid service with your own key |
| `dev` | Tests and linting |

`uv sync` removes extras that you do not name, so list all that you need in one command.

## Learn more

- [Examples](examples/README.md): nine short programs for custom sources, resolvers, extractors, storage and comparisons.
- [Tutorial](docs/tutorial.md): one workflow, step by step.
- [Usage guide](docs/usage.md): tasks, commands, and moving from older imports and files.
- [Input data](docs/input_data_format.md) and [API reference](docs/api_reference.md).
- [Notebooks](tutorial/): two that run offline, and two older research notebooks that need a Neo4j server.

## Project layout

```text
kglab/        library, see kglab/README.md
examples/     runnable examples of the public API
docs/         guides and reference
tutorial/     notebooks and small Wikipedia samples
experiments/  configurations and saved results of past research runs
ml/           research code for model training, not part of the supported workflow
```

## Contributing and license

See [CONTRIBUTING.md](CONTRIBUTING.md). KGLab is available under the [MIT License](LICENSE).

## History

<img src="figures/meta_award.png" alt="Meta award from the Vietnam AI Innovation Challenge" width="260" align="right"/>

KGLab began as a hackathon project at the Vietnam AI Innovation Challenge, where it won the $5,000 Meta Prize. The team collected Vietnamese web text, built a knowledge graph from it and fine-tuned a small language model. The project has since become a general library for graph construction. Web scraping, training and the Vietnamese workflow are not part of its supported features.

<details>
<summary>Results from the hackathon</summary>

The team compared Qwen2.5-1.5B without fine-tuning, fine-tuned on question pairs from the graph, and fine-tuned on pairs from the same text without a graph.

| Metric | Base model | Graph pairs | Text pairs |
|---|---|---|---|
| Factual accuracy | 2.7% | 18.1% | 4.2% |
| Multi-hop accuracy | 2.7% | 18.1% | 4.2% |
| Hallucination rate | 94% | 0% | 36% |
| Consistency score | 0.56 | 0.83 | 0.76 |

These numbers come from one small experiment in a 48-hour event. They have not been reproduced and do not support a general conclusion about training on graphs. This repository has no script that recreates them.

</details>
