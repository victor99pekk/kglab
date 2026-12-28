# Input data

KGLab reads text into `Document` objects. There are four ways to get them:

| Source | Use | Network |
|---|---|---|
| Packaged example with labels | `datasets.tiny()` | Never |
| Your own files | `datasets.from_paths(paths)` | Never |
| A Wikipedia sample | `datasets.wikipedia(path=..., count=..., seed=...)` | On the first call only |
| Anything else | A generator of `Document` objects | Up to your code |

The first three return a `Dataset`. Pass `dataset.documents` to `recipe.build` and the full `dataset` to `benchmark.compare` so only the scorer sees the labels. Both paths count repeated, identical document IDs once and reject conflicting records.

## Files

JSON Lines (`.jsonl`) is the recommended format. Each line is one JSON object:

```python
from pathlib import Path

from kglab import datasets

Path("posts.jsonl").write_text(
    '{"id": "post-1", "text": "Alice works at Acme.", "url": "https://forum.example/1"}\n'
    '{"id": "post-2", "text": "Bob works at Acme.", "author": "ben"}\n',
    encoding="utf-8",
)
for document in datasets.from_paths(["posts.jsonl"]).documents:
    print(document.doc_id, document.source, document.language, document.metadata)
```

```text
post-1 https://forum.example/1 en {'url': 'https://forum.example/1'}
post-2 post-2 en {'author': 'ben'}
```

`from_paths` accepts files and directories. It searches directories recursively, in sorted order, for these types:

| Type | One document is |
|---|---|
| `.jsonl` | One line with a JSON object. Empty lines are ignored. |
| `.json` | One object, or each object of a list |
| `.csv` | One row. The first row has the field names. |
| `.txt` | The whole file |

Files must be UTF-8.

## Fields

| Field | Required | Meaning |
|---|---|---|
| `text` or `content` | Yes | The original text. It must be a string and must not be blank. |
| `id` | Recommended | A stable, unique ID. An integer is converted to a string. |
| `url` | No | The original address. It is kept in the metadata. |
| `source` | No | Where the text came from. The default is the URL, then the document ID. |
| `language` or `lang` | No | A language tag. The default is `en`. |
| Any other field | No | Kept in `Document.metadata`, including `title`. |

Use unique field names in every JSON object and unique column names in CSV. KGLab rejects duplicates because one value would overwrite another. Supply text for the source and language fields or omit them to use the defaults.

KGLab preserves the original text so that citation offsets keep pointing to the same passage.

## Document IDs

The ID connects a document to its facts, and tells KGLab whether it has seen the document before. It is the first of these that is present:

1. `id`
2. `url`
3. `file:<name>#<row>`, or `file:<name>` for a `.txt` file

**Give every row an explicit `id` if the file can change or if you plan to extend its graph.** The third form depends on the file name and the row number. If you insert, remove or reorder rows, the later rows get other IDs. If you rename the file, all of them do. Then an old ID can refer to a different text, or the same text can be added twice:

```python
from kglab import Pipeline

recipe = Pipeline.local()
log = Path("log.jsonl")
log.write_text('{"text": "Alice works at Acme."}\n', encoding="utf-8")
graph = recipe.build(datasets.from_paths([log]).documents)

# A new first row moves the old one from row 1 to row 2.
log.write_text('{"text": "Bob works at Acme."}\n{"text": "Alice works at Acme."}\n', encoding="utf-8")
try:
    recipe.add(graph, documents=datasets.from_paths([log]).documents)
except ValueError as error:
    print(error)
```

```text
Conflicting text revision for document 'file:log.jsonl#1'
```

Two files with the same name also share these IDs if you read them in separate calls. In one call, KGLab uses the path below the directory that you pass, or asks for explicit IDs.

A repeated ID is handled like this:

- An identical record is a replay, and is skipped.
- Another text, source, language or metadata is an error.
- Equal text under two IDs is kept as two sources.

## Languages

`from_paths` accepts English by default, including tags such as `en-GB`. Another language is an error and not a silent skip. Pass `languages=("vi",)` to accept Vietnamese, or `languages=None` to accept everything.

The local chunker `sentences` and extractor `rules` support only English. For another language, replace the extractor with your own, and the chunker with `whole` or your own. See the [tutorial](tutorial.md#5-replace-one-step).

## Your own source

A database, API or crawler needs no plugin. Yield `Document` objects and pass the generator to `build`:

```python
from kglab import Document


def rows_from_my_database():
    yield 7, "Alice works at Acme."
    yield 9, "Bob founded Beta."


documents = (
    Document(content=text, source="my-database", doc_id=f"notes:{key}")
    for key, text in rows_from_my_database()
)
print(len(recipe.build(documents).facts), "facts")
```

```text
2 facts
```

A generator can be read only once. To use the documents again, put them in a tuple first. [Example 02](../examples/02_custom_source.py) reads a forum page by page.

## Wikipedia

Install the extra with `uv sync --locked --extra data`, then ask for a sample:

<!-- not run: downloads from Hugging Face and needs the data extra -->
```python
sample = datasets.wikipedia(path="sample.jsonl", count=10, seed=7)
print(sample.metadata["source"]["revision"])
```

The first call reads part of a dated Wikimedia dump and writes `sample.jsonl` and `sample.jsonl.manifest`. The manifest records the request, the exact source revision, the license and a digest of the file. Keep both files together. A later call with the same request checks them and stays offline. A damaged file or another request is an error. Use `force=True` to download again.

To repeat a sample on another machine, copy the two files, or pass the recorded revision as `revision=`. The sample comes from the first `max_scan` rows of the dump (10,000 by default), so it does not represent all of Wikipedia. The articles have no fact labels. The automated tests use recorded responses, so treat the live download as experimental.

The older `Data.download` and `Data.enrich` functions remain for the benchmark corpora and for article links. See the [API reference](api_reference.md#older-downloads).

## Labels

Labels are optional and are never passed to a pipeline. They contain directed facts between reference keys of your choice, and the key of each typed text occurrence. [Example 03](../examples/03_custom_resolver.py) labels a small dataset by hand. Scores treat the labels as complete, so score only the documents that you labeled.
