# Tutorial

This tutorial builds a small graph, extends it, replaces one step and measures the change. It needs only the core install from the [README](../README.md#install), and no network, model or credentials.

Start Python in an empty folder and run the blocks in order. They write a few files there. KGLab does not replace an existing file unless you pass `overwrite=True`, so use a new folder to run the tutorial again.

## 1. Load documents

```python
from kglab import Pipeline, datasets

sample = datasets.tiny()
for document in sample.documents:
    print(document.doc_id, document.content)
```

```text
A Alice works at Acme.
B Bob works at Acme.
```

This packaged dataset also has labels, which you use in step 6. For your own data, use `datasets.from_paths(["posts.jsonl"])` or a generator. See [Input data](input_data_format.md).

## 2. Build a graph

A `Pipeline` is a recipe with four replaceable parts:

| Part | Input and output | Default in `Pipeline.local()` |
|---|---|---|
| `transforms` | A document, returned with changed metadata or language | None |
| `chunker` | A document to chunks | `sentences`, for English |
| `extractor` | A document and a chunk to mentions and candidate facts | `rules`, for two English sentence shapes |
| `resolver` | All mentions to one entity ID for each | `exact`, by type and normalized name |

```python
recipe = Pipeline.local()
graph = recipe.build(sample.documents)

names = {entity.id: entity.name for entity in graph.entities}
for fact in sorted(graph.facts, key=lambda fact: names[fact.subject]):
    print(names[fact.subject], fact.predicate, names[fact.object])
```

```text
Alice works_at Acme
Bob works_at Acme
```

Both facts point to one entity, Acme. The default extractor accepts only whole sentences of the form "PERSON works at ORG" and "PERSON founded ORG". It skips all others.

## 3. Trace a fact to its source

```python
texts = {document.doc_id: document.content for document in sample.documents}
for fact in sorted(graph.facts, key=lambda fact: names[fact.subject]):
    for evidence in fact.evidence:
        passage = texts[evidence.source][evidence.start : evidence.end]
        print(f"{names[fact.subject]}: {evidence.source}[{evidence.start}:{evidence.end}] {passage}")
```

```text
Alice: A[0:20] Alice works at Acme.
Bob: B[0:18] Bob works at Acme.
```

Offsets count characters in the original text. A citation shows where a fact came from. It does not prove that the passage supports it.

For graph algorithms, `graph.to_networkx()` returns a new NetworkX graph. It has a node for every document, chunk and entity:

```python
view = graph.to_networkx()
print(view.number_of_nodes(), "nodes")
```

```text
7 nodes
```

The links `part_of`, `next` and `appears_in` connect these nodes. They describe structure and are not counted as facts.

## 4. Save the graph and add documents

```python
from kglab import Graph, SQLiteStore

graph.save("base.json")

expanded = recipe.add(Graph.load("base.json"), documents=sample.more_documents)
expanded.save(SQLiteStore("expanded.db"))
restored = Graph.load(SQLiteStore("expanded.db"))
print(len(restored.facts), "facts,", restored.snapshot == expanded.snapshot)

restored.export("graph.graphml")
```

```text
2 facts, True
```

The new batch has the sentences "Alice never worked at Beta." and "Alice works at Acme.". The first adds no fact. The second adds another citation to a known fact.

JSON and SQLite hold the complete graph. GraphML is for viewing in other tools and cannot be loaded back.

`add` returns a new graph and leaves the old one unchanged. Adding the same document again changes nothing. A changed text under a known ID is an error. `add` also requires the same preparation steps as the saved graph.

## 5. Replace one step

A step is a plain function. This resolver never merges two mentions:

```python
def separate_mentions(mentions):
    return {mention.id: f"entity:{mention.id}" for mention in mentions}


trial = recipe.replace(resolver=separate_mentions)
print(len(trial.build(sample.documents).entities), "entities")
```

```text
4 entities
```

`replace` returns a new recipe and does not change the first one. For a custom extractor, see [example 04](../examples/04_custom_extractor.py).

For text that is not English, replace both language-dependent parts:

<!-- not run: my_extractor is your own function -->
```python
from kglab.preprocess.local import whole

other_language = recipe.replace(chunker=whole, extractor=my_extractor)
```

## 6. Compare with labels

```python
from kglab import benchmark

report = benchmark.compare({"base": recipe, "trial": trial}, dataset=sample)
for name, result in report.results.items():
    facts = result["metrics"]["facts"]
    print(name, facts["precision"], facts["recall"], facts["f1"])
for change in report.differences(limit=5):
    print(change["kind"], "|", change["summary"])
report.save("comparison.json")
```

```text
base 1.0 1.0 1.0
trial 0.5 0.5 0.5
split | 'Acme' became 2 entities: 'Acme' (A[15:19]), 'Acme' (B[13:17])
endpoints_changed | Bob works_at Acme became Bob works_at Acme (B[0:18])
```

The labels say that both people work at the same company. The trial has two companies, so one of its two facts is wrong and one labeled fact is missing.

Keep these limits in mind:

- Two documents show how scoring works. They cannot tell you which method is better in general.
- Labels are treated as complete. A correct fact that is not labeled counts as an error.
- `seconds` is one measurement. A pipeline that reused an extraction did less work, so do not compare its time with a full build.

## 7. Compare without labels

Any iterable of documents works as a dataset. Without labels you get counts and differences, and no score:

```python
unlabeled = benchmark.compare({"base": recipe, "trial": trial}, dataset=sample.documents)
facts = unlabeled.results["trial"]["metrics"]["facts"]
print(facts["status"], facts["f1"])
print(unlabeled.results["trial"]["differences"]["total"], "differences to review")
```

```text
no_labels None
2 differences to review
```

This is what you get for a Wikipedia sample. Read the differences and their passages, or label a small set of documents yourself.

## 8. Reuse an expensive extraction

If your extractor calls a model, save its result and try resolvers on the saved copy:

```python
from kglab import load_extraction, save_extraction

save_extraction(recipe.extract(sample.documents), "extraction.json")
frozen = load_extraction("extraction.json")
print(len(trial.from_extraction(frozen).entities), "entities")
```

```text
4 entities
```

`compare` shares an extraction by itself if two recipes prepare the text in the same way. A custom extractor must declare a `cache_key` for this and for `add`. The key must cover everything that can change the output, such as the model revision, the prompt and the seed. KGLab trusts it. See [example 05](../examples/05_reuse_extraction.py).

## 9. Add a reviewed fact

```python
from kglab import Evidence, Fact

ids = {entity.name: entity.id for entity in graph.entities}
mentors = Fact(ids["Alice"], "mentors", ids["Bob"], (Evidence("review:2026-12-01"),))
reviewed = graph.add_facts([mentors])
print(len(graph.facts), len(reviewed.facts))
```

```text
2 3
```

A manual fact names its source instead of a passage. It is kept when you add documents later.

## Next steps

- Run the [examples](../examples/README.md) and change one of them.
- Read the [usage guide](usage.md) for commands, storage and older code.
- Look up a function in the [API reference](api_reference.md).
