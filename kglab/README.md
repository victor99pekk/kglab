# Inside the kglab package

```text
documents -> chunks -> mentions and candidate facts -> entities and facts -> graph
```

A recipe connects one function for each arrow. Its result is one immutable snapshot, and every view, file and report is derived from it.

| Module | Contents |
|---|---|
| `data/` | Packaged example, file reader, Wikipedia sampler |
| `pipelines/local_pipeline.py` | `Pipeline`, the recipe |
| `pipelines/checkpoint.py` | Extraction, preparation keys, saved extractions |
| `preprocess/local.py` | The chunkers `sentences` and `whole` |
| `kg_build/extract/local.py` | The extractor `rules`, and `compose` |
| `kg_build/resolve/local.py` | The resolver `exact` |
| `kg_build/build/assemble.py` | Joins an extraction and an entity assignment |
| `graph.py` | `Graph`, appending and reviewed facts |
| `kg_export/snapshot.py`, `kg_export/sqlite_store.py` | JSON, GraphML and SQLite |
| `kg_eval/comparison.py` | Scores against labels, and differences between snapshots |
| `benchmark_pipeline/paired.py` | `benchmark.compare` |
| `benchmark_pipeline/imported.py` | Saved results of other systems |
| `_shared/records.py` | The record types and their checks |

The rest supports older pipelines and research: `pipelines/baseline.py` and its variants, the other modules of `preprocess/`, `kg_build/` and `kg_export/`, and `finetune/` and `models/`.

Three terms are easy to mix up:

- **Deduplication** removes repeated *documents*, before extraction. The recipe does not do this. It keeps equal texts with different IDs as separate sources.
- **Resolution** groups *mentions* into entities, after extraction.
- **Structural links** (`part_of`, `next`, `appears_in`) connect documents, chunks and entities. They are derived from the snapshot and are never facts.

See the [API reference](../docs/api_reference.md) for signatures and the [examples](../examples/README.md) for complete programs.
