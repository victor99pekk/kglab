# Contributing

Thank you for contributing to KGLab.

## Set up

Use Python 3.12 for development. Changes must also work on 3.11.

```bash
git clone --branch integration/kglab https://github.com/victor99pekk/kglab.git
cd kglab
uv sync --locked --python 3.12 --extra dev
uv run --no-sync python -m pytest -q -o addopts= --tb=short
```

The tests need no network, credentials or downloaded model. Tests of optional features are skipped if their extra is not installed.

## Before you open a pull request

```bash
uv run --no-sync ruff check kglab tests examples tools
uv run --no-sync ruff format --check examples tests/test_examples.py
uv run --no-sync mypy --python-version 3.12 kglab ml examples
uv run --no-sync python -m pytest -q -o addopts= --tb=short
git diff --check
```

- Keep a change small and give it a test that would fail without it.
- Add type hints and a docstring to public functions.
- Use small fixtures, temporary folders and fake clients in tests.
- Keep optional packages inside the module that needs them, so that `import kglab` works without them.
- Do not commit credentials, generated graphs or downloaded data.

## Add a source or a step

Most ideas need no change to KGLab. A source is a generator of documents, and a step is a function that you pass to `Pipeline.local().replace(...)`. Start from an [example](examples/README.md).

Propose a built-in step if it is useful to many people, runs offline and has a deterministic result. Put a chunker in [kglab/preprocess](kglab/preprocess), and an extractor or resolver in [kglab/kg_build](kglab/kg_build). If you change what a built-in step returns, also raise its version, so that saved extractions are not reused by mistake. The version of the extractor `rules` is beside it. Those of the chunkers are in [checkpoint.py](kglab/pipelines/checkpoint.py).

## Change the documentation

`tests/test_examples.py` runs every example, and the Python blocks of the README, the guides and the offline notebooks. A `text` block after a Python block is its expected output. If a block cannot run offline, put `<!-- not run: reason -->` on the line above it. The test also checks local links and commands.

Describe what the code does today. Do not claim that a method is better in general because of a small example.
