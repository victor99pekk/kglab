# API reference

The first part covers the supported interface, which you import from `kglab`. The second part covers [older interfaces](#older-interfaces) that remain for existing code.

```python
from kglab import (
    Candidate, Chunk, Dataset, Document, Entity, Evidence, Extraction, Fact, Graph, Labels,
    Mention, Pipeline, SQLiteStore, Snapshot, benchmark, compose, datasets, load_extraction,
    make_chunk, make_mention, save_extraction,
)
```

Modules and names that start with an underscore are internal and can change.

## Pipeline

An immutable recipe. The inputs and the store belong to one call.

| Member | Description |
|---|---|
| `Pipeline.local()` | Sentence chunks, the English reference patterns and exact resolution |
| `replace(**changes)` | A new recipe with other `transforms`, `chunker`, `extractor` or `resolver` |
| `build(documents, *, store=None)` | A `Graph` from any iterable of documents, optionally saved to a new path or store |
| `add(graph, *, documents)` | A new `Graph` with more documents. Reviewed facts are kept. |
| `extract(documents)` | The `Extraction`, before entities are resolved |
| `from_extraction(extraction)` | A `Graph`, running only the resolver |
| `describe()` | The names and settings of all steps |
| `preparation_key()` | A stable text for the steps before resolution, or `None` if one is unknown |

Each step is a synchronous callable:

| Step | Signature | Rules |
|---|---|---|
| transform | `(document) -> Document` | Keep the ID, text, source and URL |
| chunker | `(document) -> iterable of Chunk` | Each chunk is a slice of the original text |
| extractor | `(document, chunk) -> (mentions, candidates)` | Return both endpoint mentions alongside each candidate, even when chunks overlap |
| resolver | `(mentions) -> {mention ID: entity ID}` | Give every mention exactly one entity |

Built-in steps are `sentences` and `whole` in `kglab.preprocess.local`, `rules` in `kglab.kg_build.extract.local` and `exact` in `kglab.kg_build.resolve.local`.

`add` fails if the saved graph was prepared differently or if a custom step has no `cache_key`. Declare the key as JSON data with everything that can change the output. KGLab trusts it: if a setting is missing, a wrong extraction can be reused without an error. Keep credentials out of the key. KGLab ignores common credential fields in nested settings. Ontology fields always count because a field named `TOKEN` can have a domain meaning.

`compose(entities, relations)` joins two functions into one extractor. `entities(document, chunk)` returns mentions, and `relations(document, chunk, mentions)` returns candidates. See [example 04](../examples/04_custom_extractor.py).

## Graph

| Member | Description |
|---|---|
| `facts`, `entities` | Tuples of `Fact` and `Entity` records |
| `snapshot` | A copy of the complete record, including `extraction` and `membership` |
| `validate()` | Raises `ValueError` if a reference or offset is wrong |
| `save(target, *, overwrite=False)` | Write JSON to a path, or save to a store |
| `Graph.load(target)` | Read a JSON path or a store |
| `export(path, *, overwrite=False)` | Write GraphML for viewing. It cannot be loaded back. |
| `add_facts(facts, *, entities=())` | A new graph with reviewed facts. Each needs a manual source. |
| `to_networkx()` | A new `networkx.DiGraph` that also has document and chunk nodes |

Use `graph.save("graph.json")` for a snapshot and `graph.export("graph.graphml")` for a view. For SQLite, pass `SQLiteStore("graph.db")` to both `graph.save` and `Graph.load`. Writers reject conflicting file extensions.

`SQLiteStore(path)` has `save(snapshot, *, overwrite=False)` and `load()`. Any object with these two methods can be a store.

## Records

| Record | Fields |
|---|---|
| `Document` | `content, source="", doc_id="", language="en", metadata={}`. A pipeline requires a nonempty ID. |
| `Chunk` | `id, doc_id, start, end, text` |
| `Mention` | `id, doc_id, start, end, name, type, external_id=None` |
| `Candidate` | `subject, predicate, object, chunk_id, start, end`. The endpoints are mention IDs. |
| `Entity` | `id, name, type, aliases=()` |
| `Evidence` | `source, chunk_id=None, start=None, end=None`. The source is a document ID, or the name of a manual source without offsets. |
| `Fact` | `subject, predicate, object, evidence`. The endpoints are entity IDs. |
| `Labels` | `facts, clusters`. Triples of reference keys, and the key for each mention ID. |
| `Dataset` | `documents, labels=None, more_documents=(), metadata={}` |

Offsets are Python character positions in the original document. The end is not included. `make_mention(document, start, end, type, external_id=None)` creates a mention with the correct ID and name. Two mentions with different external IDs cannot be merged. All mentions with the same explicit external ID must resolve to one entity. KGLab checks both rules when building and reopening a graph.

`save_extraction(extraction, path, *, overwrite=False)` and `load_extraction(path)` store an extraction as JSON. The file has the full text and metadata of all documents. Its digests detect damage, but they are not signatures.

## datasets

`datasets` is the module `kglab.data`. See [Input data](input_data_format.md) for fields and IDs.

| Function | Description |
|---|---|
| `tiny()` | Two labeled documents, and two more to add later |
| `from_paths(paths, *, languages=("en",))` | Read `.jsonl`, `.json`, `.csv` and `.txt` files |
| `wikipedia(path, *, count, seed, language="en", snapshot_id="20231101", revision=None, max_scan=10000, min_chars=200, force=False)` | A repeatable sample. Uses the network on the first call only, and needs the `data` extra for it. |
| `read_documents(documents, *, languages=None)` | Check any iterable of documents, one at a time |

`read_documents` is optional, since `build` makes the same checks.

## benchmark

`benchmark` is the module `kglab.benchmark_pipeline`.

### compare

`benchmark.compare(pipelines, *, dataset)` runs named pipelines on the same documents. The first is the control. A pipeline is any object with `build(documents)` that returns a `Graph`. It never receives the labels.

| Member of the report | Description |
|---|---|
| `summary()` | A text table |
| `differences(limit=5)` | Changes from the control for each pipeline, with source passages. `None` returns all. |
| `results[name]` | `status`, `error`, `settings`, `seconds`, `metrics` and more, as JSON data |
| `graphs[name]` | The graph. It is not part of the saved report. |
| `save(path, *, overwrite=False)` | Write the report as JSON |

An error inside one pipeline is recorded in its result and the others continue, so check `status`.

Limits:

- Labels are treated as complete, so a correct but unlabeled fact counts as an error.
- `more_documents` is not used.
- Pipelines run once, one after another. The first can pay the start-up time of a shared model.
- Known patterns of credentials are removed from the report. An unusual secret can be missed. Document IDs and cited passages are saved as they are.

`kglab.kg_eval.score(snapshot, labels=None)` and `kglab.kg_eval.differences(before, after)` do the same for snapshots that you already have.

### Saved results of another system

`load_predictions(path)` in `kglab.benchmark_pipeline.imported` reads one JSON file with names and relations. `describe()` counts them and lists what is missing, without a score. `as_pipeline()` returns a pipeline for `compare`, but only if the file has spans, types, cited passages and a predicate mapping. It also accepts only the exact documents of that run. KGLab never guesses a missing part. The run identity is a claim of the file and is not verified. See [example 08](../examples/08_saved_external_result.py).

### Stage benchmarks

`Benchmark.<Stage>().run(pipelines)` tests one step on gold data. `Chunking` and `Extraction` also take `max_records`. `Benchmark.<Stage>.help()` describes the metrics and the file format.

| Stage | Main metric | Bundled gold data |
|---|---|---|
| `Chunking` | `entity_preservation`, the share of gold entities that stay whole | Derived from CoNLL-2003. It has no chunk boundaries. |
| `Extraction` | F1 of entity spans | CoNLL-2003 training split, so not a held-out test |
| `Resolution` | F1 of clusters | Two hand-written clusters. A smoke test only. |
| `Quality` | Accuracy of keep or reject | Nine hand-written records. A smoke test only. |
| `Dedup` | F1 of duplicate pairs | DBLP-ACM pairs |
| `RAG` | F1 of retrieved passages | None. Use `Data.download("bench_rag", path=...)`. |

- `entity_preservation` is `None` if nothing was split. Fewer splits make a high value easier, and it does not judge where the splits are.
- `boundary_f1` is `None` unless the gold data has explicit `boundaries` offsets.
- A step that the pipeline does not run by itself is reported as `unsupported`, with a reason and no metrics. `Pipeline.local()` supports `Chunking` and `Extraction`, and also `Resolution` if the gold data has text and mention offsets.
- A `Baseline` with older preprocessing settings, and `Semantic`, chunk and deduplicate with an embedding model. Their chunking and layered dedup benchmarks need `embeddings` and `dedup`, and the model is downloaded on first use.
- `best_pipeline()` returns a name even if no pipeline has a result. Check `headline(name)` for `None` first.

The gold files are part of the package. `benchmark.bundled_data_dir()` returns their folder.

## Older interfaces

These remain for existing programs. New code should use the interface above. See [Move from older code](usage.md#move-from-older-code).

### Baseline and Semantic

```python
from pathlib import Path

from kglab.pipelines import Baseline

Path("notes.jsonl").write_text('{"id": "A", "text": "Alice works at Acme."}\n', encoding="utf-8")
kg = Baseline(input_paths=["notes.jsonl"], output_dir="older-run").execute()
print(sorted(path.name for path in Path("older-run").iterdir()))
```

`execute()` returns a dictionary with `graph`, `graph_store`, `entities` and `triples`, and replaces files of an earlier run in `output_dir`. The arguments `cache` and `force` have no effect.

With default settings, `Baseline` uses the local recipe. Any of these settings selects the older model-based steps for the whole run:

| Setting | Values | Needs |
|---|---|---|
| `extraction=ExtractionConfig(...)` | `entity_method` is `spacy` or `regex`. `relation_method` is `ontology_rules`, `structured_llm` or `composite`. `mode="joint"` uses `graphgen`. | A spaCy model for `spacy`. The `llm` extra and a paid service for `structured_llm` and `graphgen`. |
| `resolution=ResolutionConfig(...)` | `method` is `string` or `embedding`, with a `threshold` | The `embeddings` extra for `embedding` |
| `chunk_target_tokens`, `chunk_overlap_tokens`, `chunk_semantic_threshold`, `chunk_semantic_model` | 450, 60, 0.55 and a multilingual MiniLM model by default | The `embeddings` extra |
| `quality_min_chars`, `quality_min_words` | 200 and 40 by default. Shorter documents are dropped. | |
| `doc_dedup_threshold`, `chunk_dedup_threshold` | 0.85 by default | The `embeddings` extra |
| `ontology_path` | A YAML file. The packaged ontology is the default. | |

The configuration classes are in `kglab._shared.stage_config`. For the older pipeline use `uv sync --locked --extra embeddings --extra dedup --extra spacy`. The default spaCy extractor also requires the `en_core_web_sm` model. Install it separately in that environment, or choose `entity_method="regex"` for model-free entity extraction.

`Semantic` is a preset with `en_core_web_lg` and embedding resolution. `StreamingPipeline` is an abstract class for writing to Neo4j while building.

To change a preprocessing step, override `preprocess()` in a subclass. `PIPELINE_REGISTRY` maps names to classes for YAML experiments. A class that you add to it is known only in the running Python process.

### Preprocessing functions

`kglab.preprocess` has the namespaces `load`, `clean`, `quality`, `dedup`, `chunk` and `link`:

```python
from kglab.preprocess import chunk, clean, load, quality

documents = clean.normalize(load.from_paths(["notes.jsonl"]))
documents = quality.filter(documents, min_chars=10, min_words=3)
print(len(chunk.by_sentence(documents, target_tokens=450, overlap_tokens=60)), "chunk")
```

```text
1 chunk
```

For MinHash, install `uv sync --locked --extra dedup` and call `dedup.remove_duplicates(documents, method="minhash")` from `kglab.preprocess`. The default `layered` method also uses MinHash. The methods `layered` and `semantic`, and `chunk.by_semantic`, need the `embeddings` extra. `load.from_paths` accepts empty text and repeated IDs, which `datasets.from_paths` rejects. Cleaning changes the text, so offsets then no longer refer to the original.

### Shape heuristics

`kglab.kg_eval.structural.run(graph, entities, triples, ontology_path=None)` reports degrees, connectivity and similar values. `metrics.evaluate(graph, entities, triples)` reports completeness, duplication and similar heuristics. They describe the shape of a graph and do not say whether its facts are right.

`metrics.evaluate` no longer returns `overall_score`. Pass `legacy_overall_score=True` for old reports. The report then has `overall_score_mode="legacy_heuristic"`. For legacy graphs `evaluate_kg` can still include that average. For snapshots it reports counts and marks unlabeled scores as unavailable. Check the metrics directly since the old `BenchmarkResult.overall_score` property returns zero for a missing key.

`AccuracyEvaluator(llm_client=...)` asks a language model for a judgment. Its result depends on that model and is not a replacement for labels.

### BenchmarkRunner

`BenchmarkRunner(pipeline, input_paths, output_dir, ...)` runs one older pipeline on files and measures its shape. `BenchmarkRunner.from_config(ExperimentConfig.from_yaml(path))` reads the settings from YAML.

A direct call to `BenchmarkRunner.run()` removes previous metrics, summaries and duplicate reports from its output folder. The [experiment CLI](usage.md#yaml-experiments) requires a fresh folder and rejects existing ones before invoking the runner.

### Exports

`GraphExporter().export(graph, entities, triples, output_dir, formats=[...])` writes `json`, `graphml`, `neo4j_csv`, `rdf` and `cytoscape` files from an older result. `create_graph_store(backend, ...)` reads a graph from `networkx`, `sqlite`, `json`, `graphml` or `neo4j` through one interface. For uploads, see [Neo4j](neo4j_setup.md).

### Older downloads

`kglab.data.Data` downloads the registered corpora. `Data.list()` names them.

<!-- not run: downloads data and needs the data extra -->
```python
from kglab.data import Data, RandomSampler

Data.download("wikipedia", path="articles.jsonl", sampler=RandomSampler(count=20, seed=7))
Data.enrich("wikipedia", input_path="articles.jsonl", output_path="linked.jsonl")
```

- `path` must be one `.jsonl` file and not a folder.
- An existing file with rows is reused, even if it came from other arguments. Pass `force=True` to replace it. `datasets.wikipedia` checks the request instead.
- Article links are fetched only by `Data.enrich`, or with `enrich=True`. This sends requests to Wikipedia for every article.
- Samplers are `RandomSampler`, `SpecificSampler` for a list of URLs and `DegreeSampler` for connected articles.

### Research code

`kglab.finetune`, `kglab.models` and `ml/` contain code from earlier studies on training data and learned models. They are not part of the supported workflow.
