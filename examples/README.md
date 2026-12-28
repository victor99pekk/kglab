# Examples

Each file is one short program that uses the public interface. The first lines of a file say what it shows and list its exact output. All of them run offline with the core install, without a model or credentials.

After [installation](../README.md#install), run a program from the repository root.

```bash
uv run --no-sync python examples/01_quickstart.py
```

| Example | Shows |
|---|---|
| [01_quickstart.py](01_quickstart.py) | Build, append, reopen from SQLite and export |
| [02_custom_source.py](02_custom_source.py) | Read posts from your own source with a generator |
| [03_custom_resolver.py](03_custom_resolver.py) | Label a small dataset, replace the resolver and measure the change |
| [04_custom_extractor.py](04_custom_extractor.py) | Add a relation with a composed or a joint extractor |
| [05_reuse_extraction.py](05_reuse_extraction.py) | Save an expensive extraction and try several resolvers on it |
| [06_append_and_sqlite.py](06_append_and_sqlite.py) | Extend a stored graph, repeat a batch and keep a reviewed fact |
| [07_retrieval_and_evidence.py](07_retrieval_and_evidence.py) | Retrieve passages and export reviewed rows from one saved graph |
| [08_saved_external_result.py](08_saved_external_result.py) | Review the saved result of another system, and see when it can be compared |
| [09_labeled_and_unlabeled.py](09_labeled_and_unlabeled.py) | Compare what a labeled task and an unlabeled Wikipedia sample can tell you |

Examples that write files use a new temporary folder and print its path at the end. To choose a folder, add an empty one as an argument. No example writes into the clone or replaces an existing file.

`tests/test_examples.py` runs every example and compares its output with the text in the file. If you change an example, update its expected output too.
