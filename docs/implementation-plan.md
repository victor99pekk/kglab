# KGLab · Parallel implementation plan

**Release goal** · A researcher can install a wheel, build an English graph offline, trace a fact, swap a component, rerun a fair comparison, add data without loss, and save the same graph to JSON or SQLite. A second researcher can reproduce the result with the package and recorded inputs.

This is the implementation specification for the next local release, based on KGLab commit `e6011d0`. It replaces the earlier ticket list and resolves differences between earlier API sketches. All examples below describe the target. No paper experiment, training project, public upload or production deployment is part of this release.

[Dispatch](#dispatch) · [Shared agent brief](#shared-agent-brief) · [Work orders](#work-orders) · [Release check](#release-check)

## Dispatch

**Start four independent sessions.** Maintainer A sends A01 and A02. Maintainer B sends B01 and B02. Each session gets its own clean branch/worktree from the same KGLab revision. Never have two agents editing the same checkout. One maintainer reviews each change, the other reviews shared contracts and final behavior.

| Wave | Maintainer A · package and graph | Maintainer B · data and experiments | Required result before the next wave |
|---|---|---|---|
| 0 · Lock foundations | [A01](#a01) install and safe CLI · [A02](#a02) record types and IDs | [B01](#b01) safe Wikipedia snapshot · [B02](#b02) frozen examples and expected results | Installed help works, no process exit or database wipe, one shared schema and independent test oracle |
| 1 · Implement pure components | [A03](#a03) resolve and assemble · [A04](#a04) JSON and graph views | [B03](#b03) sources and chunking · [B04](#b04) extraction | Feed A/B fixtures through components and validate a saved snapshot |
| 2 · Build on stable records | [A05](#a05) graph and updates · [A06](#a06) SQLite | [B05](#b05) evaluation and differences · [B06](#b06) replay | Append, storage parity, hand-scored metrics and zero-call replay pass independently |
| 3 · Compose the library | [A07](#a07) pipeline and compatibility · [A08](#a08) legacy stores and Neo4j boundary | [B07](#b07) paired benchmark · [B08](#b08) stage validity and external results | Run two real recipes on identical inputs, inspect a changed fact and reload it |
| 4 · Ship and verify | [A09](#a09) imports and commands · [A10](#a10) dependency cleanup and CI | [B09](#b09) docs and runnable examples · [B10](#b10) installed-user test | All release checks pass on the combined revision, including a clean wheel outside the checkout |

Use [the Git workflow](../AGENTS.md) to create the four task branches in each row from the same integration commit. Finish each wave before starting the next. The Needs list gives the minimum code dependencies for each task. With only two sessions, A prioritizes A02 → A03 → A05 → A07, B prioritizes B02 → B03 → B06 → B07. Fill the second ticket in each track before its dependents. Never bypass a dependency to keep an agent busy.

### Give an agent one file

Open the task worktree created by `python3 tools/agent_worktrees.py start 0` and give the agent this prompt, substituting its ID.

> Implement only A02 from docs/agents/A02.md. Work on agent/A02 in its assigned worktree. Run the required tests and scope check. Commit only your work locally and return the commit ID and handoff.

Each [tracked Markdown brief](agents/) contains its full contract and assignment. The plan is authoritative. Only the coordinator refreshes briefs, on the integration branch between waves.

```bash
python3 tools/agent_brief.py --list
python3 tools/agent_brief.py --sync
python3 tools/agent_brief.py --check
```

Record completions on your team board. No agent edits the plan to mark its ticket done.

### Agent effort and review budget

- Use an efficient coding model with **medium** reasoning for bounded adapters and fixtures. Use **low** only for B09's final copy edits if the behavior is frozen. Use the strongest available coding model with **high** reasoning for identity, append, transactions, benchmarking and integration. Equivalent local choices are fine.
- Reserve **xhigh** for one independent review of A02/A03/A05 together if information could be lost, or an unresolved cross-module failure. First reproduce the failure. Avoid spending maximum effort on every edit. Reuse an agent for corrections to its own ticket. Use a fresh session for independent acceptance.
- Estimates are focused engineering days including tests, not agent wall times or guarantees. The 20 work orders total about **20–34 engineer-days**. Allow **3–5 working weeks for two maintainers** with overlap and review. Re-estimate after wave 1. Limit active implementations to four across the team and unreviewed changes to two per maintainer.
- Keep one integration branch. Start each branch from the latest merged prerequisites. Merge shared contracts first, then one reviewed ticket at a time. Run affected tests after each merge and the full default suite at every wave gate. Until A08 isolates the existing driver test, also run the suite with `uv sync --locked --extra dev --extra neo4j` followed by `uv run --no-sync python -m pytest -q -o addopts= --tb=short`. Record the known driver gap separately from regressions. From wave 3 onward the default dev suite must pass on its own. Keep the base fixed during a wave. Use a separate merge commit for each reviewed branch. If only a combined test fails, assign the fix to the owner of the faulty boundary. Never ask a reviewer to weaken an assertion to unblock a merge.

Follow the [cross-branch review](../AGENTS.md#cross-branch-review-before-each-merge) for each incoming task, including changes from the other maintainer. Check semantics and efficiency on the proposed combination before merging.

### Suggested integration checkpoints

- After wave 0, A and B review one JSON example and its expected counts side by side. Confirm the label keys never enter processing. Freeze the shared signatures before dispatching consumers.
- After wave 1, use B03's fixture reader, B04's rules, A03's exact resolver and A04's serializer together in a temporary test. Merge A03 last after testing it against the rest of the wave. A03 owns the permanent cross-component regression.
- After wave 2, review the complete membership mapping alongside totals. Inspect Alice's two sources after append, compare SQLite in another process and verify the input artifact stays unchanged when the resolver changes. A05 owns that regression and integrates last.
- During integration of wave 3, have B07 exercise A07's real recipe in an integration test. Merge B07 last. Check the original Baseline output with A08's endpoint validator. Run A08's tests once with the extra and once without.
- After wave 4, B10 tests the combined build. Each failed assertion goes back to its original owner. Review the final change inventory before release.

### Ownership rules

Every ticket below owns the listed paths plus its named tests. Directory ownership excludes explicitly named sibling-ticket files. Backticked paths on the Own line are the exact write allowlist. A trailing slash grants the directory. Keep helpers inside those paths. Request an explicit ownership update from the coordinator for any extra path. Only A01 and later A10 edit package metadata and the lock. Only A09 owns final root-level imports. B09 owns user docs. Wave 4 may start in parallel, then merge A09, A10, B09 and finally B10. Rerun CI after B10 is included. No agent edits the planning documents. For a required shared signature change, send the exact old and new signatures, impact and failing example to the contract owner. Continue independent work. Land one contract correction centrally, then refresh affected briefs and branches.

## Shared agent brief

You are working in **KGLab**, the Python repository with `kglab/pipelines/baseline.py`, `pyproject.toml`, `uv.lock` and `tests/`. Verify the root and status first. A neighboring hackathon repository is unrelated. The starting revision reviewed was `e6011d0`. Use the provided branch with merged prerequisites. Do not reset to that revision. One task ID authorizes one work order. If you have an individual brief, its first heading identifies your assignment. You need only this brief, that order and the checkout.

### Git isolation

Start from the assigned Git worktree on `agent/ID`, replacing ID with your ticket. If you are in the coordinator checkout, run `python3 tools/agent_worktrees.py start ID` and use the exact worktree it prints for every edit, test and commit. Check `git branch --show-current` and `git status --short` before editing. Never change the branch in a shared working directory. Do not edit the plan, generated briefs, workflow tools or another ticket's files. Stop and report unexpected changes or missing permissions.

Stage only the files you own. Run `git diff --cached --check` and `python3 tools/agent_worktrees.py scope ID` before committing. After tests, make a local commit prefixed with the ID and rerun scope. Return the branch, worktree and commit SHA. No merging, pushing, resetting, rebasing or cleaning shared files. The coordinator handles integration and any cross-ticket corrections.

### Working agreement

- Read the current implementation and tests for your boundary. Check the named prerequisites by inspecting the merged symbols and tests. If one is absent, give the missing ID and exact blocker. Do not recreate another task's code. Work branches can contain other people's changes.
- Make the smallest complete change. Reuse existing code that meets the contract. Prefer functions, typed dataclasses, plain ordered sequences and injected callables. Keep imports at module scope, optional dependencies isolated in their adapters, public names explicit and errors actionable. No speculative framework, new service, parallel pipeline engine, broad reformatting or unapproved dependency.
- Use Python 3.12 for development and support 3.11–3.12 at release. From the repository root use `uv sync --locked --python 3.12 --extra dev` then `uv run --no-sync python -m pytest -q -o addopts= --tb=short <test paths>`. Substitute the named tests below. Run the same command without paths before handoff where feasible. Run `git diff --check` and inspect new files with `git status --short`. Run pinned Ruff on changed Python files once available. A01 establishes the pinned tool. Only metadata owners regenerate the lock. Use isolated environments per worktree.
- Baseline audit on 3.12 found 185 passing tests, one missing optional Neo4j driver and two optional skips. Adding the driver gave 186 passing and two skips. This is diagnostic context. Preserve meaningful coverage. Replace obsolete expectations with tests of the corrected behavior and explain changes. Never disable a suite or conceal failures. Add negative and positive tests to the ticket's named file. No network during default tests. Use temporary directories, fakes and tiny fixtures.
- Do not use credentials, call a paid model, publish, clear a database, modify real user data, run old rename scripts, rewrite history or delete unique research. Keep the existing distribution name for local installs. Do not install an unrelated distribution named `kglab` from PyPI. The core runs offline with no trained model, GPU or server. Keep training, paper work, deep learning, live Neo4j and advanced crawling outside the core.
- A handoff contains the ID, changed paths, public behavior, commands with counts, any unrun checks and why, compatibility effects and next dependency unlocked. Include one concrete input and expected output. Do not claim completion for a failing required check. Do not merge or publish other people's changes.

### Common Python contract

These are **target APIs**, not claims about the current checkout. The named module owner implements each piece. Until A09 integrates public imports, import the owning implementation modules in component tests. Use Python objects directly. No registry edit is required to add an external source or method.

```python
from kglab import Document, Graph, Pipeline, SQLiteStore, benchmark, datasets

sample = datasets.tiny()
base = Pipeline.local()
graph = base.build(sample.documents)
graph.validate()
assert len(graph.facts) == 2
graph.save("base.json")
expanded = base.add(Graph.load("base.json"), documents=sample.more_documents)
expanded.save(SQLiteStore("expanded.db"))
restored = Graph.load(SQLiteStore("expanded.db"))
assert restored.snapshot == expanded.snapshot
restored.export("graph.graphml")

def separate_mentions(mentions):
    return {m.id: f"entity:{m.id}" for m in mentions}

trial = base.replace(resolver=separate_mentions)
frozen = base.extract(sample.documents)
replayed = trial.from_extraction(frozen)
report = benchmark.compare({"base": base, "trial": trial}, dataset=sample)
print(report.summary())
print(report.differences(limit=5))
report.save("comparison.json")
```

Run examples in an empty scratch directory. A generator of `Document(content="Alice founded Acme.", source="local", doc_id="posts:1")` works directly. A user can implement a Reddit-like reader entirely outside KGLab. The local path is `datasets.from_paths([path])`. The explicit online call is `datasets.wikipedia(path="sample.jsonl", count=10, seed=7)`. Both return a Dataset. Only the latter may access the network on an explicit first fetch. A valid cached read is offline.

### Frozen interfaces between owners

Use the following public field names. Internals can be simpler than the old hierarchy. Avoid adding abstractions beyond these seams. A02 owns the records and their validation. New records live in `kglab/_shared/records.py` and reuse the existing `Document` in `_shared/types.py`. Use tuples for ordered record collections and ordinary JSON-safe mappings for metadata. Copy mutable inputs at boundaries. Equality on normalized records excludes duration, timestamps and machine paths.

| Record | Required fields and meaning |
|---|---|
| Document | Existing constructor `Document(content, source="", doc_id="", language="en", metadata=...)`. Require stable nonempty ID at ingestion. Preserve case-sensitive external IDs and text. Derive revision from original content. |
| Chunk | `id, doc_id, start, end, text`. Half-open Python character offsets in the original document. Text must equal that slice. |
| Mention | `id, doc_id, start, end, name, type, external_id=None`. One typed source occurrence. Overlapping chunks share the same occurrence ID. An explicit distinct external ID prevents accidental merging. |
| Candidate | `subject, predicate, object, chunk_id, start, end`. Endpoints are mention IDs. Evidence offsets locate the original passage, inside the chunk. A citation records provenance. Whether the text supports the predicate is a separate check. |
| Extraction | `documents, chunks, mentions, candidates, fingerprint`. Deterministic upstream fingerprint. Preserve original text and all records needed to change resolver without extraction. |
| Entity | `id, name, type, aliases=()`. Canonical node with a deterministic label and sorted aliases. |
| Evidence and Fact | `Evidence(source, chunk_id=None, start=None, end=None)` uses the document ID or an explicit manual source. `Fact(subject, predicate, object, evidence)` uses entity IDs and a tuple of evidence records. One directed fact key, many distinct evidence spans. |
| Snapshot | `extraction, membership, entities, facts, schema_version=1`. Membership maps each mention ID to exactly one existing entity. Store manual evidence distinctly by absent chunk. Snapshot is the only semantic source of truth. No separate mutable graph or delta lists. |
| Dataset and Labels | `Dataset(documents, labels=None, more_documents=(), metadata=...)`. `Labels(facts, clusters)` contains unique directed triples of reference entity keys and a mapping from occurrence IDs to reference keys. Labels stay outside the pipeline. No labels means descriptive results only. |

- A02 exposes `revision(document)`, `make_chunk(document, start, end)`, `make_mention(document, start, end, type, external_id=None)`, `validate(snapshot)`, `to_record(value)` and `from_record(cls, data)`. The last two convert Snapshot and Extraction to/from versioned JSON-safe objects without executing serialized code. IDs use deterministic namespaced values. Document node IDs are the exact stable document IDs. Generated chunk and entity IDs cannot collide with them. Use the same ID in every representation. Preserve original text spans, including Unicode.
- B03 exposes `preprocess/local.py` functions `sentences(document)` and `whole(document)` returning an iterable of chunks. B04 exposes `kg_build/extract/local.py` functions `rules(document, chunk)` and `compose(entities, relations)`. An extractor returns `(mentions, candidates)`. A resolver takes a tuple of mentions and returns an ID mapping. A03 provides `kg_build/resolve/local.py:exact` and `kg_build/build/assemble.py:assemble(extraction, membership)` returning Snapshot.
- B06 exposes `pipelines/checkpoint.py:extract(documents, *, transforms, chunker, extractor)`, `save_extraction(extraction, path)` and `load_extraction(path)`. A07 owns `pipelines/local_pipeline.py:Pipeline.local()`, `replace(**changes)`, `extract(documents)`, `from_extraction(extraction)`, `build(documents, *, store=None)`, `add(graph, *, documents)` and `describe()`. Replaceable fields are `transforms, chunker, extractor, resolver`. The source and store are arguments. Reorder document-to-document transforms, never arbitrary incompatible steps. B06 provides `preparation_key(*, transforms, chunker, extractor)` and A07 exposes `pipeline.preparation_key()` as the same stable string or None. None disallows automatic sharing. A whole-pipeline adapter can implement `build(documents) -> Graph` only. Make unsupported comparisons explicit.
- A04 exposes `kg_export/snapshot.py` functions `save_json(snapshot, path, *, overwrite=False)`, `load_json(path)`, `to_networkx(snapshot)` and `export_graphml(snapshot, path, *, overwrite=False)`. A06 owns `kg_export/sqlite_store.py:SQLiteStore(path)`. Store duck type is `save(snapshot, *, overwrite=False)` and `load() -> Snapshot`. A05 owns `graph.py:Graph(snapshot)` with `snapshot, facts, entities, validate(), to_networkx(), save(target, *, overwrite=False), load(target), export(path, *, overwrite=False), add_facts(facts, *, entities=())`. Target is a JSON path or store. The snapshot stays unchanged on read, append or failed writes. A05 provides `combine_extractions(old, new)` and `restore_manual(previous, rebuilt)` for A07.
- B05 exposes `kg_eval/comparison.py:score(snapshot, labels=None) -> dict` and `differences(before, after) -> list[dict]` on snapshots. B07 owns `benchmark_pipeline/paired.py:compare(pipelines, *, dataset)` returning a report with `results, summary(), differences(limit=5), save(path)`. First named pipeline is the control. B08 owns compatibility for old stage scoring and separate import of native predictions. A09 re-exports public classes, `data as datasets` and `benchmark_pipeline as benchmark`.

### Integration rules

Preserve the public usage `from kglab.pipelines import Baseline` and the explicit legacy abstract base. Public root `Pipeline` is the new recipe, with `Pipeline.local()` as the entry point. New examples must never need private imports. A09 also exposes `Chunk, Mention, Candidate, Entity, Evidence, Fact, Dataset, Labels, make_mention, save_extraction, load_extraction, compose` from the package root. The default CLI surface is `kg-gen build --input a.jsonl --output a.json`, `kg-gen add --graph a.json --input b.jsonl --output ab.json`, `kg-gen export --graph ab.json --output ab.graphml`, `kg-gen benchmark --dataset tiny --output report.json` and `kg-gen --experiment CONFIG`. Use the same functions underneath.

The resolver maps mention IDs to entity IDs. Canonicalize record ordering only after computing the supported deterministic result. Keep membership and evidence even if graph storage groups predicates into one edge. The preparation fingerprint covers algorithms and effective upstream options. Use `records.input_digest(documents)` separately for ordered input identity. A changed input cannot reuse a previous extraction automatically. Preserve the digest of the original request in the run manifest, outside canonical snapshot equality. Fresh processes must agree on keys. A raw text or URL difference must never be silently discarded.

Use small fixtures for independent checks. For tests that require same-wave siblings, finish the independent work first. Ask the coordinator to bring the reviewed siblings into your task worktree by merging integration before you run the final cross-component checks. Do not merge on your own. Never commit a temporary production fallback, permanently skipped test or fake implementation of another ticket. If another owner must change an interface, report the exact boundary and a minimal reproducer. Agents do not write to the same files or shared progress logs.

### Shared acceptance oracle

`datasets.tiny().documents` contains A “Alice works at Acme.” and B “Bob works at Acme.” Each is one chunk. Expect two documents, two chunks, three entities, four occurrences, two directed `works_at` facts and seven total nodes. `more_documents` contains C “Alice never worked at Beta.” and D “Alice works at Acme.” with distinct IDs. C adds no positive fact. D gives Alice's fact a second source. Replaying a document is a no-op. A changed text under A's ID conflicts. Preserve the previous snapshot. Building A+B, appending B to reloaded A and building B+A agree for the default recipe.

Keep structural `part_of`, `next` and `appears_in` edges derived and separate from domain facts. Compare evidence and membership as well as counts. A predictor with both correct facts plus a spurious employment fact has TP=2, FP=1, FN=0 and micro F1=0.8. A graph with structural links alone gets zero factual credit where positive labels exist. An ID rename alone produces no semantic difference.

## Work orders

### A01

**Safe installation and command bootstrap**

Wave 0 · medium · 1–1.5 days

**Needs** none.

**Own** `pyproject.toml`, `uv.lock`, `kglab/__init__.py`, `kglab/cli.py`, `main.py`, `Makefile`, `kglab/pipelines/baseline.py` ontology lookup only, `kglab/resources/`, `tests/test_install_smoke.py`.

- Build the wheel and reproduce the missing `kg_generator.cli` and absent default ontology. Put argparse entry logic in the installed package, make root main a thin delegate and point `kg-gen` at it. Route `--experiment` through `BenchmarkRunner.from_config`. Eliminate the nonexistent default input and empty Wikidata flag. A09 adds the final subcommands.
- Ship the default ontology with package data and read it using package resources. Preserve explicit paths. Keep one authoritative resource and verify any retained repo copy matches. Reserve package data for B02's `kglab/data/fixtures/*.json`. Align runtime and distribution versions and Python ≥3.11 settings. Keep the current private name. Pin Ruff for dev, declare Wikipedia client dependencies in the data extra, regenerate the lock. Avoid unrelated upgrades.
- Remove forced clearing from both Makefile upload paths. Avoid all-extras and automatic model download on default install. Disable a misleading command if no safe implementation exists.

**Prove it.** Install a built wheel into a separate venv, change to an empty directory, invoke `kg-gen --help` and load the default ontology. Assert equal versions, exact explicit override and no import from the checkout. Exercise experiment dispatch with a fake and inspect both Makefile upload paths without executing database work. Run the new test file and `tests/test_stage_config.py`. Report the private wheel path, resource location and lock changes.

### A02

**Freeze records and identity before parallel implementation**

Wave 0 · high · 1–2 days

**Needs** none.

**Own** `kglab/_shared/records.py`, `kglab/_shared/identity.py`, `kglab/_shared/types.py`, `tests/test_records.py`. Do not change legacy ID behavior for existing callers incidentally.

- Implement the shared records and helpers exactly. Prefer small frozen dataclasses, explicit conversion functions and checked version numbers. Reuse Document. Make source metadata independently copied. Define canonical sorting and normalization in one place. Exclude only documented operational fields from semantic comparisons. Keep caller IDs case-sensitive and distinguish equal text from different sources.
- Scope occurrence identity to document ID, revision, offsets and type, independent of chunk boundaries. Specify the upstream fingerprint as a stable digest of preparation settings and versions, independent of the corpus. Bind a separate ordered input digest to every saved extraction. Expose `input_digest(documents)`. Changing the resolver never changes the preparation fingerprint.
- Validate IDs, unique entries, start/end bounds, text slices, candidate endpoints, membership completeness, fact references, evidence location and manual source. Reject dangling references and structural predicates in domain facts. Provide a locally constructed minimal fixture so B02 is independent.

**Prove it.** Round-trip the records including normalized tuples and metadata. Fail on malformed spans, missing endpoints, wrong schema, conflicting occurrence, two different IDs differing only in case being collapsed, or manual evidence with no source. Test Unicode, distinct duplicate sources and overlapping chunks. Run `tests/test_records.py` and `tests/test_identity.py`. Return the exact import names and schema version for both leads to approve.

### B01

**Make Wikipedia downloads safe, explicit and repeatable**

Wave 0 · high · 1–2 days

**Needs** none.

**Own** `kglab/data/_api.py`, `kglab/data/_wikipedia.py`, `kglab/data/_snapshot.py`, `tests/test_wikipedia_samplers.py`, `tests/test_wikipedia_snapshot.py`, `tests/test_ingest.py` for the opt-in enrichment regression only. B03 handles public Dataset objects.

- Remove the alarm, signal handler and `os._exit(0)` entirely. Close resource handles without changing global interpreter behavior. Change automatic live enrichment into an explicit opt-in. Accept one JSONL file path and reject directories with an actionable example. Update old behavior tests honestly.
- Expose `_wikipedia.snapshot(path, *, count, seed, language="en", snapshot_id="20231101", revision=None, max_scan=10000, min_chars=200, force=False) -> Path`. Reuse bounded reservoir sampling. Record resolved source revision, filter, seed, requested and scanned counts, page IDs, language, attribution and digests in a sidecar. Retain the source ID even when a URL exists. Local reading must not import optional clients or consult remote metadata.
- Validate the full file and request before a cache hit. Reject a mismatched request or damaged file unless force explicitly permits a refresh. Use temporary files and validation before publishing. Report interrupted or insufficient fetches. Keep live connected expansion separate from the reproducible path. Distinguish true zero links from interrupted pagination.

**Prove it.** Use a fixed fake stream and HTTP responses. Exercise repeatability, changed seed, corrupted last row, bounded scan, duplicate IDs, pagination interruption, absent extras and failed retry. Verify no alarm or exit in a subprocess or worker, and no outbound request on reuse. Run both owned tests. Provide a separate opt-in real schema smoke command with a strict limit. Do not fetch a corpus in the default suite.

### B02

**Create a tiny evaluation fixture independent of implementation code**

Wave 0 · medium · 0.5–1 day

**Needs** none.

**Own** `kglab/data/fixtures/tiny.json`, `kglab/data/fixtures/tiny_labels.json`, `tests/fixtures/kg/`, `tests/test_fixture_oracle.py`. Do not import proposed APIs yet.

- Write original tiny inputs from the shared oracle. `tiny.json` holds `documents` and `more_documents` arrays. Rows use `id, text, source, language` with IDs A–D and stable local source strings. `tiny_labels.json` is separate and covers A and B only. Its `mentions` array uses `doc_id, start, end, type, key`. Its `facts` array contains directed triples of those keys. Use PERSON, ORG and distinct keys for Alice, Bob and Acme. B03 converts spans to occurrence IDs. Never expose labels as input metadata.
- Add small test-only cases for two people with the same spelling, aliases, two predicates per pair, overlapping chunks, a false claim, a changed revision, missing endpoint, an unsupported language and an unknown schema. Include one KGGen-shaped file with native entity names and free-text triples labeled as synthetic. Supply two equivalent Wikipedia URL spellings. Document inputs and hand-computed expected counts inside the fixture directory.
- Include a deliberately long paragraph with an expected split and a case where splitting inside an entity is wrong. Avoid bundled external data or generated predictions as ground truth.

**Prove it.** `tests/test_fixture_oracle.py` independently checks span slicing, text, distinct keys, endpoint validity of the positive examples and known scores with standard Python. No implementation under test should generate its own expected output. Hand the row shapes to B03, B05 and B08.

### A03

**Resolve occurrences and assemble one authoritative graph**

Wave 1 · high · 1–2 days

**Needs** A02, B02.

**Own** `kglab/kg_build/resolve/local.py`, `kglab/kg_build/build/assemble.py`, `tests/test_assembly.py`. A04 owns derived graph views. Keep old writers available until compatibility integration.

- Implement `exact(mentions)` and `assemble(extraction, membership)`. Apply deterministic normalization of name and type, respect explicit entity IDs and reject ambiguous or incomplete resolver mappings. Preserve original aliases, types and all mention assignments. No matching of Chunk or Document records as entities.
- Convert candidate endpoints exactly once. Union source evidence per directed domain predicate. Keep two predicates between the same endpoints distinct. Use the original document ID and passage for evidence. Aggregate identical input occurrences repeated by overlapping chunks deterministically. Keep all candidates for tracing. Never create missing entity placeholders.
- Sorting and label choice must be independent of order. Make the old greedy resolver optional and avoid quietly changing its legacy semantics.

**Prove it.** Run `tests/test_assembly.py`, `tests/test_identity.py` and `tests/test_graph_writer.py` with fixture-built records. Include a namesake with explicit IDs, alias, reversed input, two predicates, unsupported self-merge behavior, a partial mapping and a duplicate passage. Return the exact entity and fact keys expected by A05 and B05. Include the fixture-to-JSON test through the real B03, B04 and A04 components for the coordinator to run on the combined revision.

### A04

**Lossless JSON, one traversal view and honest GraphML export**

Wave 1 · high · 1–1.5 days

**Needs** A02, B02.

**Own** `kglab/kg_export/snapshot.py`, `kglab/kg_export/json/exporter.py`, `kglab/kg_export/graphml/exporter.py`, `kglab/kg_export/rdf/exporter.py`, `kglab/kg_export/__init__.py`, `tests/test_snapshot_io.py`. No SQLite or Neo4j edits.

- Implement the four functions in the shared brief using A02 conversions. Validate before saving and after loading, guard overwrite, honor full paths, preserve caller metadata, and use same-directory temporary output followed by atomic replacement. Reject unknown versions. If a legacy graph and its lists disagree, give an explicit migration error. Preserve original files.
- Derive a fresh NetworkX directed view. Aggregate distinct predicates and their evidence per ordered pair as required by the existing DiGraph API. Derive structural links from chunks and membership only once. Use raw document IDs consistently. Ensure no `next` crosses a parent boundary. Document GraphML projections and encode unsupported property values predictably.
- Collapse the three duplicated exporter implementations to a single compatibility implementation with thin re-exports. Keep old JSON callers readable. Fix filename and metadata loss in convenience wrappers. Avoid inventing an automatic repair of incomplete historical graphs.

**Prove it.** Run `tests/test_snapshot_io.py`, `tests/test_graph.py` and `tests/test_graph_store.py`. Round-trip A02 snapshots without relying on A03. Verify two predicates, multiple sources, Unicode, custom paths, pre-existing files, failing writes, graph mutation isolation, and GraphML readback. Every triple endpoint must be present in its own exported graph.

### B03

**Local data sources, public datasets and compatible chunkers**

Wave 1 · medium · 1–2 days

**Needs** A01, A02, B01, B02.

**Own** `kglab/data/__init__.py`, `kglab/data/local.py`, `kglab/preprocess/local.py`, `kglab/preprocess/load/baseline.py`, `kglab/preprocess/link/normalize.py`, `kglab/kg_build/extract/document_relation/hyperlink.py`, `tests/test_sources.py`.

- Implement `tiny()`, `from_paths(paths)`, `wikipedia(...)` under `kglab.data`. Load B02 from package resources, use B01 for the one online connector, and expose local rows as ordinary Documents. Provide `read_documents(iterable)` in `data/local.py` for validated single-pass input. Define stable file fallback IDs and prefer explicit IDs over URLs. Validate malformed input with file and row details, empty selections and unsupported languages. Never silently accept a changed record with the same ID.
- Implement `whole(document)` and `sentences(document, *, max_words=120)` using original spans, including a bounded fallback for long sentences. Preserve short input, paragraph endings and Unicode offsets. Exact duplicate content with different source IDs must keep both sources. Dedupe replays with the same identity.
- Use Wikipedia-specific matching only for Wikipedia links. Decode equivalent spaces, underscores and percent encoding for lookup while preserving original IDs and URLs. Keep live link enrichment independent.

**Prove it.** Test installed tiny resources, generator, local JSONL and mocked Wikipedia through one contract. Confirm offsets after repeated text, no mutation and no network on read. Demonstrate a third-party post iterator without editing a registry. Run `tests/test_sources.py`, `tests/test_ingest.py` and `tests/test_document_relation.py`.

### B04

**Deterministic extraction that abstains when evidence is weak**

Wave 1 · medium · 1–1.5 days

**Needs** A02, B02.

**Own** `kglab/kg_build/extract/local.py`, `kglab/kg_build/extract/entity/`, `kglab/kg_build/extract/relation/`, `tests/test_local_extraction.py`, `tests/test_extract.py`, `tests/test_benchmarks.py` for the missing spaCy model regression only.

- Implement a small documented English reference extractor with explicit positive `works_at` and `founded` patterns, typed PERSON/ORG occurrences and exact evidence spans. Do not guess an employment relation from co-occurrence or from the first ontology type match. Abstain on negation and unsupported syntax. Correct the existing English heuristic or quarantine it under an explicit experimental name with a safe default.
- Implement `compose(entities, relations)` as an adapter. Entity callback receives document and chunk. Relation callback receives document, chunk and the produced mentions. Both paths yield the common records. Leave model-specific clients optional and injected. Missing requested spaCy model must raise a useful error rather than use blank English.
- Keep this a reference baseline. Do not add a general parser or claim general Wikipedia extraction coverage.

**Prove it.** Run both owned tests. Include the two positive predicates on the same pair, “Alice never worked at Acme.”, plain co-occurrence, repeated names, a later sentence, an overlapping excerpt and a missing model. Verify exact source slices and that a custom composed method and a joint method can agree. No model downloads.

### A05

**Graph API, non-mutating append and reviewed facts**

Wave 2 · high · 1–2 days

**Needs** A03, A04.

**Own** `kglab/graph.py`, `tests/test_graph_updates.py`. Use store injection. A06 implements the concrete SQLite adapter independently.

- Wrap the validated Snapshot. Expose read access, explicit save/load and GraphML export as in the shared brief. Avoid leaking mutable references, especially nested document metadata and NetworkX attributes. Public graph views must never become a second source of truth.
- `combine_extractions(old, new)` unions complete upstream records, requires compatible preparation fingerprints, verifies revisions, and canonicalizes order. A07 re-resolves the complete union. Provide `restore_manual(previous, rebuilt)` operating on Graph instances so A07 can preserve reviewed inputs. If a custom resolver invalidates a reviewed endpoint, fail clearly instead of guessing its identity.
- Implement `graph.add_facts(facts, *, entities=())` for explicitly sourced manual assertions. Reject unknown endpoints, conflicting supplied entity definitions and missing sources. Merge evidence by stable keys. Preserve both manual and text evidence for one fact. Repeated input leaves a semantically identical snapshot.

**Prove it.** Use A03, A04 and a tiny fake store. Test the complete append oracle including before/after deep equality of the old graph, manual fact replay through a subsequent rebuild, unique-source union, conflicts, and injected write failure. Compare actual records after fresh JSON load. Include a SQLite append test for the coordinator to run on the combined revision with A06. Run `tests/test_graph_updates.py` and `tests/test_snapshot_io.py`.

### A06

**SQLite as the first verified second store**

Wave 2 · high · 1–1.5 days

**Needs** A03, A04.

**Own** `kglab/kg_export/sqlite_store.py`, `kglab/kg_build/build/sqlite.py` and `kglab/kg_export/graph_store/sqlite.py` only if required for reuse, `tests/test_sqlite_parity.py`.

- Implement `SQLiteStore(path).save(snapshot, *, overwrite=False)` and `.load()` without importing Graph or Pipeline. Reuse compatible SQLite code where it helps. Store versioned, keyed records with complete membership, provenance and candidates. Keep this simple. No database-specific extraction or duplicate resolver. No single opaque graph blob as a substitute for keyed records.
- Validate before writing and after reading. Use transactions, rollback and explicit close. Avoid silently creating a missing database during load. Refuse an unrelated or unknown database, even if overwrite is requested. Preserve unrelated data. Expose meaningful errors on schema mismatch.
- Snapshot persistence is the target. Bounded-memory construction is deferred. Do not copy graph logic from A03 or claim that a SQLite output solves scaling.

**Prove it.** Run `tests/test_sqlite_parity.py`, `tests/test_graph_store.py` and `tests/test_graph_writer.py`. Check JSON and SQLite equivalence in another process, replacement after append, retry, rollback after an injected mid-write exception, two predicates, non-ASCII evidence and independent connections. Report small-fixture read/write cost without a performance claim.

### B05

**Score the actual facts and explain a change**

Wave 2 · high · 1–2 days

**Needs** A03, B02.

**Own** `kglab/kg_eval/comparison.py`, `kglab/kg_eval/metrics/quality.py`, `kglab/kg_eval/__init__.py`, `tests/test_comparison_metrics.py`.

- Implement `score(snapshot, labels=None)`. Always report counts for documents, chunks, entities, distinct domain facts and evidence. Keep structural health descriptive. No overall score as a proxy for truth. Preserve any historical heuristic only under an explicitly named legacy mode.
- Align labeled entities by occurrence membership. Use deterministic one-to-one maximum overlap between predicted clusters and reference keys with stable tie ordering independent of arbitrary node IDs. Count unmatched in-scope predictions as extra, missed labels as missing. State how unsupported labels and ambiguous spans are counted. Score directed unique domain triples as a set. Report TP/FP/FN, precision, recall and F1. Score resolution using distinct occurrence pairs including same-name occurrences. Distinguish no labels, no eligible pairs and zero predictions against nonempty gold.
- Implement `differences(before, after)` aligned by occurrence spans and cluster membership. Report merges, splits, changed endpoints, gained/lost facts and evidence changes. Include source IDs and offsets. Mark ambiguity when spans changed. Do not turn ID-only renaming into a gain.

**Prove it.** Run `tests/test_comparison_metrics.py` and existing evaluation cases in `tests/test_graph.py` and `tests/test_graph_store.py`. Include the 0.8 oracle, inverse direction, duplicate evidence, structural-only, renamed IDs, one false merge, no labels and zero denominators. Show the explanation for a mistaken merge, not only a score.

### B06

**One explicit extraction checkpoint for cheap experiments**

Wave 2 · high · 1–1.5 days

**Needs** B03, B04.

**Own** `kglab/pipelines/checkpoint.py`, `tests/test_checkpoint.py`. No changes to the old pipeline cache or other pipeline modules.

- Implement B06's interface in the shared brief. Validate input, run a tuple of compatible document transforms in order, then chunk and extract once. Default transforms are empty. V1 transforms must preserve source text and stable IDs. Use one explicit extractor adapter for joint and composed methods. Fail on invalid output types, unmapped offsets and conflicting IDs.
- Provide `preparation_key(*, transforms, chunker, extractor) -> str | None` and document it for A07. Include upstream method IDs, declared versions, model/prompt revisions, ontology content and effective parameters. Exclude resolver, store, tokens and secrets. Unknown custom code is not eligible for automatic sharing. Allow a declared serializable `cache_key` for custom components. Do not hash function repr or assume all instances of one class are equivalent.
- Persist Extraction with schema, preparation fingerprint and independent ordered input digest. Recompute integrity checks on load. Use explicit files, no global mutable cache. Do not treat unknown keys as equal. An explicit frozen artifact can be used without guessing the identity of its producer. Provide a rejection reason for mismatched requests.

**Prove it.** Run `tests/test_checkpoint.py`, `tests/test_sources.py` and `tests/test_local_extraction.py`. Count calls using fakes. Verify same-size text changes, seeds, method revisions and ontology changes invalidate automatic sharing. Verify resolver-only changes do not. Include wrong schema, corruption, missing file, one-shot input, unknown callable and secret redaction.

### A07

**One composable execution path and compatibility bridge**

Wave 3 · high · 1.5–2.5 days

**Needs** A05, B06.

**Own** `kglab/pipelines/local_pipeline.py`, `kglab/pipelines/baseline.py`, `kglab/pipelines/_base.py`, `kglab/pipelines/__init__.py`, `kglab/pipelines/local/semantic.py`, `kglab/_shared/run_manifest.py`, `tests/test_pipeline_contract.py`. Leave root imports for A09.

- Implement the Pipeline contract. Use a small immutable recipe, with `transforms=()`, B03 sentence chunker, B04 rules and A03 exact resolver as defaults. `replace` returns a new recipe and rejects unknown keys. Check method signatures and incompatible declared stage kinds before expensive work when possible. Check outputs at each boundary. No inheritance required for new code.
- Delegate preparation to B06, assembly to A03 and persistence to A05. Expose `preparation_key()` consistent with B06. `describe()` returns the effective redacted stage names and options. `build` returns Graph even when writing. `add` combines saved and incoming extractions, runs the configured resolver on the union and calls A05's manual-fact restoration. Reject unsupported append with no mutation. Never retain a previous call's store or inputs.
- Keep existing `from kglab.pipelines import Baseline` and subclass hooks working where supported. The root public Pipeline will be the new recipe, while the old abstract class remains importable under the legacy module. Route supported legacy defaults through the corrected core. Existing `execute()` consumers need the full graph, entity and triple lists, graph_store and output files. Fix the old document ID mismatch and stale batch lists even for supported custom `PreprocessResult` callers. Generate legacy projections from the full state. Do not silently drop unsupported options. Disable stale full-run cache behavior and never return an empty dict as success. Avoid reading earlier metrics into this run.
- A08 owns old store and upload code. Agree through the snapshot and explicit legacy payload shapes. Keep existing mocked backend tests passing. Break unsupported paths with an informative migration error only if documented and reviewed.

**Prove it.** Run `tests/test_pipeline_contract.py`, `tests/test_graph_store.py`, `tests/test_graph_updates.py`, `tests/test_checkpoint.py` and `tests/test_stage_config.py`. Verify replace isolation, reordered transforms, alternate chunker, same fixture through old and new paths, evidence survival, custom stage counts, prior-store isolation and no cross-run state. Include a regression for the exported Alice and Bob triples after reloading and appending.

### A08

**Make legacy graph stores and optional Neo4j consume the same records**

Wave 3 · medium · 1–1.5 days

**Needs** A05, A06.

**Own** `kglab/kg_export/graph_store/json.py`, `kglab/kg_export/graph_store/networkx.py`, `kglab/kg_export/graph_store/__init__.py`, `kglab/kg_export/neo4j/`, `kglab/kg_export/graph_db/`, `tests/test_neo4j_upload.py`, `tests/test_backend_contract.py`. No pipeline, Makefile or graph writer edits.

- Accept valid versioned snapshots and supported historical payloads. Validate all endpoint IDs before any database connection. Preserve complete relationship and evidence sets. Never prefer an inconsistent partial triple list over full graph data. Reject ambiguous legacy input with a migration diagnostic. Maintain existing old-store read behavior where consistent.
- Optional upload must be non-destructive by default. Keep connection parameters explicit and redact secrets. Use fakes to confirm no database clear on normal calls and no connection on validation failure. Keep full reset separate from normal upload. Do not attempt a live write.
- Separate driver-only tests from core unit tests. Use injected fake drivers or narrow optional integration skips. Run driver-specific tests with the Neo4j extra. Keep native streaming experimental. No broad promise of live DB parity.

**Prove it.** Run `tests/test_neo4j_upload.py`, `tests/test_backend_contract.py` and `tests/test_graph_store.py` with and without the driver. Compare normalized snapshot, JSON and SQLite at the repository boundary, including membership and sources. Feed both supported shapes through upload validation for missing IDs, duplicate predicates, stale triples and unsupported versions. Give A07 any failing cross-boundary example.

### B07

**Paired experiments with faithful execution and replay**

Wave 3 · high · 1–2 days

**Needs** A05, B05, B06.

**Own** `kglab/benchmark_pipeline/paired.py`, `kglab/benchmark_pipeline/runner.py`, `kglab/benchmark_pipeline/compare.py`, `kglab/benchmark_pipeline/__init__.py`, `tests/test_paired_runs.py`. A07 can run concurrently. Use contract-compatible test doubles until both land.

- Implement the compare API and a small report type. Freeze a Dataset once for all recipes, including one-shot iterators. Pass only documents to pipelines. Labels go only to B05. Preserve input order, schema, versions, seed, effective settings and artifact paths. Results include explicit failures, sample counts, observed timings, replay flag, skipped work and optional unavailable metrics. Never reuse stale metrics from the same directory.
- For compatible known preparation keys, run extraction once, then call each actual recipe's `from_extraction`. Otherwise call `build` independently. Accept whole-pipeline objects exposing only `build`. Use a uniform final scoring path where possible. Do not infer stage costs or change custom presets by passing unused `None` defaults.
- Keep the existing runner entry points. Fix direct and config-driven setup, particularly Semantic defaults. A09 owns YAML schema and CLI. Report genuine comparison differences against the first recipe, with method and source information. Serialize structured JSON with no credentials. Keep a plain text summary.

**Prove it.** Run `tests/test_paired_runs.py` and `tests/test_benchmarks.py`. Show one extraction call for a shared artifact, fresh calls for distinct configs or unidentifiable methods, identical data for all arms, zero labels leaked and no duplicate downloads. Check a failed arm, unlabeled input, mismatched corpus, stable results except timing, and empty output directories. Include a test with actual A07 for the coordinator to run on the combined revision.

### B08

**Correct misleading stage benchmarks and add a saved-results adapter**

Wave 3 · medium · 1–1.5 days

**Needs** B04, B05, B06.

**Own** `kglab/benchmark_pipeline/chunking/`, `kglab/benchmark_pipeline/dedup/`, `kglab/benchmark_pipeline/quality/`, `kglab/benchmark_pipeline/resolution/`, `kglab/benchmark_pipeline/extraction/`, `kglab/benchmark_pipeline/benchmark.py`, `kglab/benchmark_pipeline/render.py`, `kglab/benchmark_pipeline/imported.py`, `tests/test_benchmarks.py`, `tests/test_imported_results.py`. Coordinate read-only use of B07's public report, without editing its files.

- Run selected bound methods instead of reconstructing an unrelated stage from incomplete config. If the stage cannot be isolated, return an explicit unsupported diagnostic. Keep old compatibility settings only where the actual method is known. A semantic pipeline must never get sentence scores labeled as semantic. Avoid name deduplication for occurrence-labeled resolution.
- Label the current split metric as entity preservation. Report total splits, entities scored, unalignable spans and token budget violations. A no-split case cannot claim perfect boundary F1. Compute real boundary F1 only on explicit gold offsets. Update tests previously asserting misleading behavior while preserving arithmetic coverage.
- Provide `benchmark_pipeline/imported.py:load_predictions(path)` for a saved KGGen-style set of names and directed tuples. Require run identity, corpus digest and schema. Preserve native predicate strings and indicate missing spans or labels. Provide an adapter exposing `build(documents)` only when inputs and mappings are verifiable. Otherwise allow descriptive review only. Never fabricate evidence or import a fake file as a published score.

**Prove it.** Run both owned tests. Check a sentinel custom callable, semantic and sentence methods with distinct outcomes, one too-long document, no meaningful boundaries, two namesakes, wrong dataset, unmapped predicates and missing evidence. Explicitly document capabilities available to B07 and B09.

### A09

**Make the supported API and CLI work together**

Wave 4 · high · 1–1.5 days

**Needs** A07, A08, B07, B08.

**Own** `kglab/__init__.py`, `kglab/cli.py`, `main.py`, `Makefile`, `kglab/benchmark_pipeline/config.py`, `experiments/kg/001_baseline/config.yaml`, `tests/test_commands.py`. A10 owns pyproject, lock and CI.

- Expose the common Python API from the installed package, including Document, Dataset, Entity, Evidence, Fact, Graph, Pipeline, SQLiteStore, datasets and benchmark. Keep the original abstract Pipeline in its old module for existing subclasses. Re-export the additional root helpers from the shared integration rules. No optional client imports on root import.
- Finalize a thin CLI over the Python API. Support `kg-gen build --input a.jsonl --output a.json`, `kg-gen add --graph a.json --input b.jsonl --output ab.json`, `kg-gen export --graph ab.json --output ab.graphml` and `kg-gen benchmark --dataset tiny --output report.json`. Benchmark runs two documented deterministic variants, exact and per-occurrence separation. Support `--experiment FILE` through the corrected factory. Default example config must run entirely locally, preferably using the packaged tiny dataset.
- Resolve YAML paths consistently relative to the config file and reject unknown keys, missing data and incompatible combinations. Preserve legacy flags via explicit mapping or migration messages. No automatic uploads, credential reads during import, implicit huge installs or accidental overwrite. Write a manifest only for a successful run. Keep CLI output consistent with Python.

**Prove it.** Run `tests/test_commands.py`, `tests/test_install_smoke.py` and the merged paired benchmark tests. Exercise help, every command, YAML from a different directory and a failed append. Compare normalized Python and CLI snapshots. Confirm output paths with spaces, command exit codes and absence of unexpected files.

### A10

**Ship only supported code and enforce the release checks**

Wave 4 · high · 1–2 days

**Needs** A07, A08, B07, B08.

**Own** `pyproject.toml`, `uv.lock`, `.github/workflows/`, `.gitignore`, `kglab/kg_build/resolve/embedding.py`, `kglab/kg_build/resolve/__init__.py`, `kglab/preprocess/_internal/`, `kglab/preprocess/__init__.py`, `kglab/models/`, `tools/cleanup_docs_output_polygraph.py`, `tools/rename_polygraph_to_kglab.py`, `tools/sweep_polygraph_repo.py`, `knowledge_graph.json`, `run_manifest.yaml`. A09 owns CLI and root imports. B09 owns documentation, notebooks and tutorial references.

- Audit actual import edges before removing dependencies. Keep model clients, heavy embeddings, spaCy, Mongo, training and GNN dependencies out of the default install where possible. Address eager NumPy use in embedding resolution and curation helpers imported through preprocessing. Keep optional libraries declared in the right extras. Retain the package resources from A01 and B02. Do not lose `kglab/kg_build/build/` to ignore patterns.
- Exclude `ml*`, unimplemented model tools, unused training packages and research outputs from the released wheel after checking imports. Remove public references to empty presets. Preserve source, unique research, useful tests and history. Remove only verified generated root graph/manifest and unused one-time rename/sweep tools after reference checks. Ignore future generated files. For unique tracked experimental results, document retention before any later removal. B09 consolidates tutorial copies. Never run old migration scripts.
- Separate a fast offline dev job from optional adapter jobs. Test Python 3.11 and 3.12 with the lock, lint maintained code, run full core pytest, build wheel and install it in a second clean venv with no checkout on the import path. Avoid mandatory PyG, CUDA or model downloads. Make driver tests run in an extra job. Ensure the final installed-user check from B10 is included once merged. Do not hide existing coverage or weaken lint to obtain green CI.

**Prove it.** Inspect wheel contents, source tree diff, requires metadata and lock consistency. Run the core suite from a fresh environment and the wheel smoke check outside the repository. Report any retained base dependency and rationale, isolated optional suites and exact deletion inventory. Inspect CI commands for both Python versions. Missing platforms remain unverified until their jobs pass.

### B09

**Teach the one supported workflow and remove conflicting examples**

Wave 4 · medium · 0.5–1 day

**Needs** A07, A08, B07, B08.

**Own** `README.md`, `CONTRIBUTING.md`, `kglab/README.md`, `docs/index.html`, `docs/usage.md`, `docs/tutorial.md`, `docs/input_data_format.md`, `docs/api_reference.md`, `docs/neo4j_setup.md`, `tutorial/`, `examples/`, `experiments/kg/001_baseline/README.md`, `tests/test_examples.py`. Do not edit the planning documents.

- Lead with the installed offline example and exact expected counts. Show the difference between the tiny labeled task and an unlabeled Wikipedia snapshot. Document supported versions, extras and limits of the reference patterns. Include exact CLI commands from the common interface and installed-user task. Remove stale instructions, universal performance claims and unsupported language or production promises. Preserve a brief history separately.
- Supply tiny runnable Python examples for a custom post generator, replacement resolver, composed or joint extraction, reusing extraction, append and SQLite. Use one snapshot for both source-passage retrieval and reviewed evidence-row export. Keep training and RAG outside the library. Show a saved external result with explicit limits. Note migration from old imports and artifacts.
- Make the site point to maintained pages. Fix or label research notebooks. Replace duplicate gold paths with one authoritative source before deleting byte-identical copies. Retain different demo corpora. Declare intended offline commands and expected output in each example. Do not write to the checkout or download data as a side effect of import.

**Prove it.** Run examples in temporary directories against the merged public API and wheel. Use `tests/test_examples.py` to execute published examples. Check local links and stale commands. A09 is concurrently integrating root exports. Test against the common surface after merge rather than adding path workarounds.

### B10

**Independent user acceptance against the built wheel**

Wave 4 · high · 1–1.5 days

**Needs** A07, A08, B07, B08.

**Own** `tests/test_release_workflow.py`, `tools/check_wheel.py`. This is a black-box assignment. Do not edit application code or loosen expected results when a producer fails.

- Write the release workflow test against only documented public imports. Include a standard-library wheel check invoked as `python tools/check_wheel.py path/to/wheel.whl`. It must create a disposable venv, install that exact file and declared base dependencies, clear PYTHONPATH, execute from an unrelated directory and show the actual import location. Isolate installation network access from offline runtime. No installation of the checkout or third-party project with the same name.
- Include sample labels and the shared acceptance oracle without private module imports. Test a post generator, new extractor and resolver outside KGLab, one experimentally changed merge, unsupported configuration, duplicate ingestion, manual evidence, custom paths, SQLite reopening, metadata preservation and report replay. Confirm data from both batches in all representations. Verify no plugin or network access on the default path.
- Exercise installed `kg-gen` with `build --input a.jsonl --output a.json`, `add --graph a.json --input b.jsonl --output ab.json`, `export --graph ab.json --output ab.graphml` and `benchmark --dataset tiny --output report.json`. Verify same normalized results as Python and useful nonzero failures. Run YAML mode against the supplied local experiment. Keep the wheel test independent of source layout by passing an explicit config or creating one in the scratch directory.
- Prepare cases in parallel with A09, A10 and B09. Run the final test and handoff only after integrating their revisions. Do not merge a failing gate as a passing task. Send minimized reproductions back to the responsible owners.

**Prove it.** Run the public test, full suite, wheel check and the B09 examples from scratch. Give both maintainers a table of expectation, observation and status. Include version, wall time after installation, wheel import location and all skipped scenarios. Failure to load the intended wheel blocks release.

## Release check

Both maintainers apply this gate on the exact combined commit. The tests below are **deliverables of the work orders** and will not all exist before implementation. Stop on failure. Rebuild stale wheels rather than selecting one by glob from an old directory.

```bash
set -eu
uv sync --locked --python 3.12 --extra dev
uv run --no-sync ruff check kglab tests examples tools
uv run --no-sync python -m pytest -q -rs -o addopts= --tb=short
wheel_dir="$(mktemp -d)"
uv build --wheel --out-dir "$wheel_dir"
uv run --no-sync python tools/check_wheel.py "$wheel_dir"/*.whl
git diff --check
git status --short
```

| Check | Evidence required on the release revision |
|---|---|
| Installation | Base-only wheel, accurate versions and packaged resources. Public example works outside the checkout with network disabled after setup. Supported Python matrix is green. |
| First use | Someone unfamiliar completes the demo in under five minutes after install. Short valid input works. Missing data, model or unsupported language gives an actionable result. |
| Meaning | A+B has two employment facts, one shared Acme, valid directed endpoints and inspectable source spans. C contributes no positive. D adds evidence. A repeated batch adds nothing. No silent loss on a failed write. |
| Extensibility | An external document generator, reordered compatible transforms, a composed extractor, replacement resolver and whole-pipeline adapter work without edits to KGLab. Invalid recipes fail clearly. |
| Comparison | Identical inputs, actual selected callables, 0.8 oracle, visible changes, zero resolver-only extraction calls on replay. Unlabeled or incompatible imports cannot claim factual accuracy. |
| Storage | JSON and reopened SQLite contain identical normalized facts, membership, predicates, source records and evidence. GraphML projections are documented. Neo4j validation is tested with fakes and never clears by default. |
| Wikipedia | Frozen and mocked cases pass. Record a separate bounded, opt-in live adapter smoke against the declared upstream version before calling the live connector verified. Otherwise label live download experimental. |
| Cleanup | No accidental outputs, duplicate public implementations, unsupported quick starts, secret-bearing manifests or unreviewed research deletion. Explicit optional suite results and remaining limitations are attached. |

**Release only the tested feature set.** A passing plan export or a mocked demonstration is not a pass for the library itself. Live Neo4j, large-scale operation, public package naming and research studies remain separate work.
