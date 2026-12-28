# Cleanup plan

**Goal:** a researcher can build a graph from text, inspect the evidence, change one step, compare the result on the same documents, and save or extend the graph, without learning a second API. RAG and LLM training use the graph. They are not part of the library.

The cleanup keeps this workflow and makes everything around it smaller. **It does remove features.** Every retired capability is named in [section 5](#5-what-users-lose), with a replacement where one exists, and can be restored from Git.

- **Reference:** `main` at `23bbc814b26e648df16c9eb5fe6d301985f562f2`, also `origin/main` on 2026-12-28.
- **Status:** proposal. Nothing in the repository has changed.
- **Rehearsed:** all four batches were applied in a throwaway clone. Results are in [section 6](#rehearsal-results).

| | Now | After batch 4 |
|---|---|---|
| Tracked files | 356 | 286 |
| Python lines in `kglab/` | 25,258 | 22,151 |
| Locked packages | 123 | 115 |
| Core tests | 951 passed, 3 skipped | 948 passed, 1 skipped |

## 1. Summary

| Outcome | What |
|---|---|
| **Kept** | Everything in [section 2](#2-what-must-keep-working) |
| **Removed** | `main.py`, two download scripts, `make download-data`, `kglab/pipelines/llm/`, `kglab/models/`, the MongoDB loader, the extras `curation`, `mongo` and `gnn` |
| **Archived** | `kglab/preprocess/curate/`, `kglab/finetune/` with `generate_training_data`, `ml/`, `experiments/ML_models/`, the topic tools and tests, `Neo4jEntityResolver` |
| **Deferred** | Saved results, papers, notebooks, demo corpora, agent briefs, the older pipelines and all new features. See [section 8](#8-later). |

*Removed* means that a retained route does the same job, or that the file never worked or was a placeholder. The MongoDB loader is the exception: it has no replacement. *Archived* means working code that leaves the active tree and has a tested restore.

## 2. What must keep working

No cleanup commit may change default extraction rules, the public data model, the snapshot format, stage fingerprints, scores or output semantics.

| Area | Contract |
|---|---|
| Public API | Every `from kglab import …` name, `Pipeline.local()`, `replace`, ordered transforms, custom chunkers, joint and composed extractors, resolvers, external pipeline adapters. Same signatures and validation. |
| Inputs | `datasets.tiny()`, `from_paths`, document generators, repeatable `datasets.wikipedia` samples, `Data.download`, samplers, link enrichment. Same IDs, language checks, metadata, URLs and offsets. The live Wikipedia connector stays experimental. |
| Graph and reuse | `build`, `add`, `Graph.add_facts`, `extract`, `from_extraction`, saved extractions, cache keys, replay checks. Directed facts, every citation, manual evidence and stable source identity. |
| Storage | JSON and SQLite both recover the complete snapshot. Injected stores, NetworkX views, GraphML, safe writes, readers for earlier files. Neo4j upload, builder and graph store. |
| Comparisons | `benchmark.compare`, precision, recall and F1 from labels, graph differences, per-method errors, extraction sharing, validated external predictions. Unlabeled input gets a description, not a score. |
| Methods | spaCy, regex, ontology rules, LLM extraction, string and embedding resolution, cleaning, quality, deduplication, semantic chunking. All six stage benchmarks, their fixtures and their explicit "unsupported" results. |
| Compatibility | `Baseline`, `Semantic`, the abstract and streaming pipelines, YAML experiments, registries, RDF, Cytoscape and Neo4j CSV exports. The thin RDF and GraphML aliases are intentional and tested. |
| User experience | `kg-gen build`, `add`, `export`, `benchmark` and `--experiment`, nine examples, the offline notebooks, packaged fixtures and ontology, `py.typed`, installed-wheel checks. |

`examples/07_retrieval_and_evidence.py` is the supported downstream example. It returns domain facts with exact cited passages, keeps both of Alice's sources and leaves out structural edges. It supplies evidence and does not generate questions.

## 3. Rules for every batch

1. **One branch, one owner, one worktree.** Start each batch from the accepted result of the previous one: `cleanup/entry-points`, `cleanup/curation`, `cleanup/research`, `cleanup/adapters`.
2. **Shared files change in batch order.** These are `pyproject.toml`, `uv.lock`, `.github/workflows/ci.yml`, `Makefile`, `README.md`, `CONTRIBUTING.md`, `CHANGELOG.md` and `docs/`. Inventories and archive checks can run in parallel.
3. **Each batch installs and passes on its own.** It includes its own dependency, documentation and `CHANGELOG.md` changes.
4. **Repeat the caller search first** if `main` has moved past the reference commit. Include lazy imports, registries, config strings, notebooks, CI and Make targets.
5. **No internal caller does not mean unused.** Except for `kglab/models/` and `kglab/pipelines/llm/`, the retired `kglab` modules ship in the wheel today.
6. **Lock with the version of uv that CI uses:** `uvx uv@0.11.29 lock`. Read the diff.
7. **Never** hide a failure by deleting a test, adding a skip or weakening an assertion.
8. Commit locally and report the SHA. Maintainers push, tag, merge and delete branches.

`tools/agent_worktrees.py` knows only the tasks A01 to B10. For these branches, compare `git diff --name-only <start>...HEAD` with the file lists below.

## 4. Batches

### Batch 1: Entry points (`cleanup/entry-points`)

| Path | Action | Callers found |
|---|---|---|
| `main.py` | Remove. It only calls `kglab.cli:main`. | Ruff command in CI, a comment in `kglab/pipelines/local/semantic.py:18` |
| `tools/data_retrieval/download_wikipedia_random.py` | Remove. It differs from `download_wikipedia.py` only in the file name shown in three usage lines. | None |
| `tools/data_retrieval/download_data.py` | Remove, with the mapping below | `make download-data` |
| `kglab/pipelines/llm/` | Remove. It contains one docstring. | None. The guards in the wheel checks stay. |

Edits:

- `Makefile`: remove `download-data`. It is missing from the help and `.PHONY` today. Add `benchmarks-data` to `.PHONY`.
- `.github/workflows/ci.yml`: remove `main.py` from the Ruff command.
- `semantic.py`: remove the `python main.py --variant` example. The `--variant` option no longer exists.
- `tests/test_graph_store.py:401`: remove `main.py` from the comment.
- Add `tests/test_download_script.py`. It runs `download_wikipedia.py` with a mocked downloader for random, URL, URL-file and degree sampling, and covers `--append`, `--seed`, `--max-scan` and `--exclude-namespaces`.

`download_data.py` had its settings inside the file. The same call is:

```python
from kglab.data import Data, DegreeSampler

Data.download(
    "wikipedia",
    path="data/wikipedia/connected.jsonl",
    sampler=DegreeSampler(count=2, target_degree=1.0, max_scan=10000),
    language="en",
    snapshot="20231101",
    force=True,
)
```

Use the retained script for `--urls`, `--url-file`, `--append`, `--min-chars` and `--max-articles`. The Make target does not offer them.

**Risks**

- `make download-wikipedia` keeps an existing file. The script replaces it unless `--append` is given. Say so in the changelog.
- `make download-wikipedia WIKI_STRATEGY=specific` can never work, because the target has no variable for URLs. Point users to the script.

**Also test** outside the checkout: `kg-gen --help`, `python -m kglab.cli --help`, a short build, an existing output path and a missing input file.

### Batch 2: Corpus curation (`cleanup/curation`)

**First move the shared tests.** `tests/test_curation.py` has eleven. Run the six before and after the move.

| Tests | Destination |
|---|---|
| Source manifest, two quality profiles, global deduplication, semantic deduplication, cleaner without ftfy | `tests/test_preprocess_quality.py`, without imports from `curate` |
| Token-limit splitter, shards and reports, review and out-of-memory retry, resume, BGE-M3 on a GPU | Archived with their code |

| Path | Action | Callers found |
|---|---|---|
| `kglab/preprocess/curate/` | Archive | `_internal/processing.py`, `tests/test_curation.py`, `tests/test_install_smoke.py:78` |
| `kglab/preprocess/_internal/processing.py` | Archive. It only re-exports `curate`. | The lazy `__getattr__` in `_internal/__init__.py` |
| `kglab/preprocess/_internal/manifest.py` | **Keep**, with `configs/example_source_manifest.yaml` | After this batch only its test. See [decision 3](#7-decisions). |

Edits:

- `_internal/__init__.py`: export only the four manifest names and drop `__getattr__`.
- `tests/test_install_smoke.py`: remove the `CurationTextProcessor` assertion. The spaCy message of the retained extractor is still tested two lines above it.
- `pyproject.toml`: replace `curation` with `clean = ["ftfy>=6.2"]`, and name `dedup`, `embeddings` and `spacy` in `all`. Until now `all` got them only through `curation`.
- `clean/baseline.py`, `clean/en/normalizer.py` and `README.md`: name the `clean` extra.
- `configs/example_source_manifest.yaml`: remove the reference to `kg-gen curate`, which no longer exists.

**Risks**

- `clean` only repairs text. It does not replace curation, and the changelog must say so.
- Vietnamese curation is **already unreachable**: `CurationTextProcessor` and `SourceManifest` reject every language except `en`. Record the removal of its splitter as the end of dormant code. General language handling stays.
- Text repair changes characters, so it must run before extraction. Otherwise the offsets of citations are wrong.

**Also test** the cleaner with and without ftfy installed.

### Batch 3: Training and research (`cleanup/research`)

| Path | Action | Callers found |
|---|---|---|
| `kglab/finetune/` and `generate_training_data` in `kglab/pipelines/_base.py:157` | Archive together | Each other, and one sentence in `tutorial/kg_for_llm_training.ipynb` |
| `ml/` | Archive | `tests/test_topic_classification.py`, **`tests/test_adapter_contracts.py:15`**, and Ruff and mypy in CI |
| `experiments/ML_models/`, `configs/topic_taxonomy_110.yaml`, `tools/data_retrieval/prepare_wikimedia_topic_labels.py` | Archive | Make targets and the two topic test files |
| `tests/test_topic_classification.py`, `tests/test_wikimedia_topic_labels_tool.py` | Archive | CI job `topic-classification` |
| `kglab/models/` | Remove. These are unfinished placeholders, and the wheel already excludes them. | Comments only |

Edits:

- `tests/test_adapter_contracts.py`: remove the `ml` import and `test_training_loaders_share_snapshot_and_legacy_entity_semantics`. Archive that test with `ml/`. The other tests in this file stay.
- `Makefile`: remove the `WIKIMEDIA_TOPIC_*` variables, four targets and four help lines.
- `ci.yml`: remove the `topic-classification` job, and `ml` from Ruff and mypy.
- `pyproject.toml`: remove the `gnn` extra.
- `CONTRIBUTING.md`, `README.md`, `kglab/README.md`, `docs/api_reference.md` and the training notebook: remove or relabel the references. The notebook itself stays.

**Risks**

- `generate_training_data` imports `kglab.finetune` only when it is called. If only the package is deleted, no test and no mypy run notices. Remove both in one commit.
- The archived experiment `KG1_spacy_evidence` needs `beautifulsoup4`, `lxml` and `python-dotenv`, which no extra declares. Its nine tests pass once these are installed.

**Why the old generator is not a safe default.** On the two tiny documents it writes 39 questions, and 27 contain an internal `chunk:` ID in the question or answer. Example: "What is the appears in of Alice?" Structural links became questions. [Appendix A](#appendix-a-reproduce-the-question-generator-defect) reproduces this. The count is a diagnosis, not a quality target.

Keep `experiments/kg/001_baseline/config.yaml`, `experiments/kg/_template/` and the graph benchmark data.

### Batch 4: Isolated integrations and packaging (`cleanup/adapters`)

| Path | Action | Callers found |
|---|---|---|
| `kglab/preprocess/load/mongo.py` | Remove | No code uses it. `kglab.preprocess` still **imports it on every load**, because it discovers all files in the folder. |
| `kglab/kg_export/neo4j/resolver.py` | Archive | None, and no test |

Edits:

- `pyproject.toml`: remove the `mongo` extra. Final shape:

  ```toml
  clean = ["ftfy>=6.2"]
  all = ["kglab[clean,data,dedup,embeddings,llm,neo4j,scraper,spacy]"]
  ```

- `load/__init__.py` and `kg_export/neo4j/__init__.py`: update the docstrings.
- `tools/check_wheel.py`, the wheel step in `ci.yml` and `tests/test_release_workflow.py`: also reject `kglab/finetune/`, `kglab/preprocess/curate/`, `load/mongo.py` and `neo4j/resolver.py`. Keep the existing entries.
- Keep `pymongo`, `underthesea`, `faiss` and `torch_geometric` in the test lists of packages that must not be imported.

**Risks**

- `kglab.preprocess.load` must offer the same methods as before, `from_paths` and `stream`.
- Uploading a snapshot does not replace the resolver, which matches new entities against a graph that is already in Neo4j.
- `uv sync --extra all --dry-run` succeeds even if a dependency was dropped. Read `Requires-Dist` in the wheel as well.

## 5. What users lose

Put this table in `CHANGELOG.md`, split by batch, and add the import changes to the migration table in `docs/usage.md`.

| Gone | Kind | Use instead |
|---|---|---|
| `python main.py` | Equivalent | `kg-gen` or `python -m kglab.cli` |
| `download_wikipedia_random.py` | Equivalent | `download_wikipedia.py` with the same options |
| `download_data.py`, `make download-data` | Equivalent | `Data.download`, see batch 1 |
| Extra `curation` | Partial | `clean`, `dedup`, `embeddings` and `spacy` for the retained steps |
| `CurationConfig`, `DatasetCurationPipeline`, `CurationTextProcessor`, `SemanticReviewer`, `BgeTokenCounter`, `TextSpan`, `split_text_to_token_limit`, `DEFAULT_BGE_MODEL` | Partial | Cleaning, quality and deduplication in `kglab.preprocess`. **Nothing** replaces versioned corpora, shards, resume or BGE review. |
| `QADatasetGenerator`, `load_kg`, `load_raw_documents`, `generate_training_data` | Partial | Example 07 exports evidence rows. **Nothing** generates questions. |
| `MongoDocumentStore`, extra `mongo` | Lost | Load JSONL, CSV, JSON or text files |
| `Neo4jEntityResolver` | Lost | Resolve before the upload. There is no matching against a stored graph. |
| `ml/`, `kglab.models`, extra `gnn`, topic tools and Make targets | Lost | Restore from the archive |

## 6. Recovery and checks

### Archive

The archive is commit `23bbc81`, which is already on `origin/main`. The maintainers can add a tag so that it is easy to find:

```bash
git tag -a archive/pre-cleanup 23bbc814b26e648df16c9eb5fe6d301985f562f2 -m "Before the cleanup"
git push origin archive/pre-cleanup
```

Restore everything into an empty folder and test it there, from a KGLab checkout:

```bash
dir="$(mktemp -d)"
git archive 23bbc814b26e648df16c9eb5fe6d301985f562f2 | tar x -C "$dir"
cd "$dir"
uv sync --locked --python 3.12 --extra dev --extra gnn --extra neo4j
uv run --no-sync python -m pytest -q -rs -o addopts= --tb=short \
  tests/test_topic_classification.py tests/test_wikimedia_topic_labels_tool.py \
  tests/test_curation.py tests/test_neo4j_upload.py
uv pip install beautifulsoup4 lxml python-dotenv
uv run --no-sync python -m pytest -q -o addopts= \
  experiments/ML_models/002_wikimedia_article_topic/graphs/KG1_spacy_evidence/test_kg1.py
```

Result on 2026-12-28: 34 passed and 1 skipped, then 9 passed. The skipped test needs CUDA, so **BGE-M3 review on a GPU is unverified**.

Restore one item into the current tree:

```bash
git restore --source=23bbc814b26e648df16c9eb5fe6d301985f562f2 -- kglab/preprocess/curate tests/test_curation.py
```

This was tested on the cleaned tree for `curate`, `finetune`, `mongo.py` and `resolver.py`. All import, and the curation tests pass.

Untracked files, credentials and downloaded data are not in the archive. If a restore fails, keep the item and report it.

### After every batch

mypy ignores missing imports, so also search for the names that the batch removed:

```bash
git grep -nE "main\.py|download_data|preprocess[./]curate|kglab[./](models|finetune)|generate_training_data|ML_models|\bml/|\bgnn\b|load[./]mongo|Neo4jEntityResolver"
```

The guards in the wheel checks, the `exclude` line in `pyproject.toml`, `CHANGELOG.md`, this plan and the agent briefs may still match.

### On the combined revision

Run this in a fresh checkout for **both 3.11 and 3.12**. In batches 1 and 2, add `ml` to Ruff and mypy.

```bash
set -eu
version=3.12
uv sync --locked --python "$version" --extra dev
uv lock --check
uv run --no-sync ruff check kglab tests examples tools
uv run --no-sync mypy --python-version "$version" kglab examples --ignore-missing-imports
UV_OFFLINE=1 uv run --no-sync python -m pytest -q -rs -o addopts= --tb=short
wheel_dir="$(mktemp -d)"
uv build --wheel --python "$version" --out-dir "$wheel_dir"
uv run --no-sync python tools/check_wheel.py "$wheel_dir"/*.whl
git diff --check
git diff --check origin/main...HEAD
git status --short
```

The test files are independent. Four pytest processes with separate files finish in about 10 seconds instead of 44.

In a second Python 3.12 environment:

```bash
set -eu
uv sync --locked --python 3.12 --extra dev --extra neo4j
uv run --no-sync python -c "import neo4j"
UV_OFFLINE=1 uv run --no-sync python -m pytest -q -rs -o addopts= --tb=short tests/test_neo4j_upload.py tests/test_graph_store.py
uv sync --locked --python 3.12 --extra all --dry-run
```

Install each retained extra alone once. No check needs an API key, a paid request, a live database or a GPU.

Confirm these results on the real components:

- [ ] A+B gives three entities, four occurrences, two directed employment facts and seven nodes. C adds no positive claim. D gives Alice's fact a second citation. A replay changes nothing, and a conflicting revision leaves earlier data intact.
- [ ] JSON and reopened SQLite keep sources, offsets, membership, predicates, reviews and evidence. A failed write keeps the old file.
- [ ] A custom source, reordered transforms, a composed extractor, a replaced resolver and an external adapter work. A resolver-only replay makes no extraction call.
- [ ] Two correct facts and one spurious fact give a micro F1 of 0.8. Structural edges earn no credit. Labels never enter a pipeline. Incompatible or unlabeled input cannot claim accuracy.

### Rehearsal results

| Revision | Tests passed / skipped | Change |
|---|---|---|
| `23bbc81` | 951 / 3 | |
| Batch 1 | 956 / 3 | 5 added for the download script |
| Batch 2 | 952 / 2 | 11 left with `test_curation.py`, one of them skipped. 6 returned in the new file. |
| Batch 3 | 948 / 1 | 3 for the topic label tool and 1 for the training loader left. The skipped topic file left too. |
| Batch 4 | 948 / 1 | None |

- Ruff, mypy and the wheel check (23 of 23) passed after every batch on Python 3.12, and after batch 4 on 3.11.
- With the Neo4j driver 34 of 34 passed. The one remaining skip in the core suite needs that driver.
- The final wheel contains none of the retired modules, and its `all` extra lists the eight extras above.
- Each of these eight extras installs alone, and the tiny graph builds with it.
- **Not rehearsed:** the `CHANGELOG.md` and `docs/usage.md` entries, and the comment in `tests/test_graph_store.py`.

### Handoff for each batch

Report the start and end SHA, paths before and after, removed names, callers, migration steps, tests moved, added or retired with the reason, the commands with their results, and anything unverified.

## 7. Decisions

| # | Question | Recommendation |
|---|---|---|
| 1 | What happens to `review/first-user` (`532c522`, `f5d2b94`)? It exists only on Victor's machine and already conflicts with `main` in eight files. | Settle it **before batch 1**. Port the fixes that `main` lacks: `.env.example` names variables that the code does not read, and an install message in `graphgen.py:274` contains a developer's local path. The cleanup would add a conflict in `Makefile`. |
| 2 | Archive `Neo4jEntityResolver`? The previous draft kept it for builds that do not fit in memory. | Archive. It has no caller and no test, and that design is deferred. Restore it if the design needs it. |
| 3 | Keep `_internal/manifest.py`? Only its test uses it after batch 2. | Keep. It is small, and external code may import it. |
| 4 | `make benchmarks-data` fails today with a shell syntax error. | Fix it in batch 1 as a separate commit. It is a bug, not cleanup. |
| 5 | Is anyone outside the repository using `download_wikipedia_random.py`? | Assume not and remove it. If someone is, leave a two-line wrapper for one release. |
| 6 | Remove `kglab/preprocess/load/tabular.py`? It is empty. CSV loading is in `baseline.py`. | Remove in batch 4 if both maintainers agree. |

## 8. Later

**Ownership review.** These files stay until their owners decide:

| Path | Note |
|---|---|
| `experiments/kg/001_baseline/results/` (34 MB) | Its README says that the numbers cannot be reproduced. |
| `related_works/` (5 MB) | Published papers. Check whether they may be redistributed. |
| `data/llm_demo/`, `tutorial/data/llm_demo/` | Two different samples. A test checks this. |
| `tutorial/kg_for_llm_training.ipynb`, `tutorial/kg_storage_agnostic.ipynb` | Research notebooks, labeled as unsupported |
| `paper_motivation.md` | Tracked, although `.gitignore` lists it |
| `data/worldbank/`, `configs/optimized_ontology.yaml`, `docs/level.png`, `figures/graph_readme.png` | No reference found in code, tests or guides |
| `configs/default_ontology.yaml` | Identical to the packaged copy, but tests read it |
| `docs/agents/`, `docs/implementation-plan.md`, `tools/agent_*.py` | Needed for the release check until the cleanup is accepted |

**Settle before a public release:** the bundled `ner_gold.jsonl`, `ner_test_gold.jsonl` and `chunking_gold.jsonl` contain CoNLL-2003 text without a license note.

**Projects, in order:**

1. **First priority:** offer one useful extractor and resolver for real text through `Pipeline.local().replace(...)`, with exact citations. Show the same comparison on a small labeled corpus and on frozen Wikipedia input. The reference rules find no facts in the 12 sample articles. Finding some would not prove accuracy.
2. Move the older pipelines behind compatible stage adapters. Keep the YAML route and older imports until parity tests exist. Assess `StreamingPipeline` separately. `execute_batched()` has no test.
3. Consider a public export of evidence rows, based on example 07. Design question generation separately, with tests for source support, meaningful questions, no structural edges and no leakage between training and test data.
4. Design resolution against an existing store. See [appendix B](#appendix-b-graphs-larger-than-memory).

**Out of scope:** package-wide renames, new registries, storage schema changes, model training, package publication and rewriting Git history.

## Appendix A: Reproduce the question generator defect

Run this in a restored copy of `23bbc81`. It prints `27 of 39`.

```python
import json
import tempfile
from pathlib import Path

from kglab import datasets
from kglab.pipelines import Baseline

folder = Path(tempfile.mkdtemp())
source = folder / "tiny.jsonl"
rows = [{"id": d.doc_id, "text": d.content} for d in datasets.tiny().documents]
source.write_text("".join(json.dumps(row) + "\n" for row in rows))

pipeline = Baseline()
pipeline.input_paths = [source]
pipeline.output_dir = folder / "out"
pipeline.output_dir.mkdir()
chunks = pipeline.preprocess()
files = pipeline.generate_training_data(pipeline.build_kg(chunks), chunks)

questions = [json.loads(line) for file in files for line in Path(file).read_text().splitlines()]
internal = [q for q in questions if "chunk:" in q["question"] or "chunk:" in str(q["answer"])]
print(len(internal), "of", len(questions))
```

## Appendix B: Graphs larger than memory

Carried over from the previous draft. This is design input for a later project, and its measurements were not repeated for this revision.

**Today** `add` resolves the combined extraction in memory, and `SQLiteStore` saves and loads complete snapshots. A SQLite file or a Neo4j upload alone does not change that. Only `StreamingPipeline.execute_batched()` works in batches. It needs Neo4j and a subclass, and it does not resolve entities across batches.

The writer is not the limit. Peak process memory for synthetic documents with entities that were already resolved:

| Build | 2,000 documents | 10,000 documents |
|---|---|---|
| NetworkX, in memory | 147 MB | 464 MB |
| `SQLiteGraphWriter`, all at once | 75 MB | 168 MB |
| `SQLiteGraphWriter`, batches of 200 | 56 MB | 57 MB |

**Open work**

1. Choose one SQLite format. `SQLiteGraphWriter` and `SQLiteStore` use different tables, and only the second keeps full evidence.
2. Extract and store one document at a time, and still reject conflicting IDs.
3. Resolve, assemble and validate with queries instead of on a full snapshot.
4. Read facts, entities and counts from the file without loading everything.
5. Keep the write atomic, then add it to the public API and `kg-gen build`.
6. Connect Neo4j, starting from the archived `Neo4jEntityResolver`, and test against a real server.

**Done when** a disk build and an in-memory build of the same documents load as equal snapshots for any batch size, and five times as many documents leave peak memory almost unchanged.
