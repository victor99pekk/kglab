SHELL   := /bin/bash

# ═══════════════════════════════════════════════════════════
# Config & Variables
# ═══════════════════════════════════════════════════════════

INPUT      ?=
OUTPUT     ?= graph.json
VARIANT    ?= surface
NEO4J      ?= 0
CLEAR_NEO4J ?= 0
EXP        ?= kg/001_baseline

WIKI_COUNT        ?= 3
WIKI_ENRICH       := False
WIKI_LANGUAGE     ?= en
WIKI_SNAPSHOT     ?= 20231101
WIKI_OUTPUT       ?= data/wikipedia/random_articles.jsonl
WIKI_MAX_SCAN     ?= 10000
WIKI_SEED         ?=
WIKI_STRATEGY     ?= random
WIKI_TARGET_DEGREE ?= 3.0
WIKI_EXCLUDE_NS   ?= Help:,Template:

# Expands to ", seed=<N>" when WIKI_SEED is set, otherwise to nothing.
# (The comma must live in a variable — it terminates the $(if ...) arguments.)
COMMA := ,
WIKI_SEED_ARG = $(if $(WIKI_SEED),$(COMMA) seed=$(WIKI_SEED),)

GRAPH         ?=
GRAPH_PATH    ?=

WIKIMEDIA_TOPIC_EXP       ?= experiments/ML_models/002_wikimedia_article_topic
WIKIMEDIA_TOPIC_TOOL      := tools/data_retrieval/prepare_wikimedia_topic_labels.py
WIKIMEDIA_TOPIC_MANIFEST  := $(WIKIMEDIA_TOPIC_EXP)/dataset_manifest.yaml
WIKIMEDIA_TOPIC_TAXONOMY  := $(WIKIMEDIA_TOPIC_EXP)/wikimedia_topics_64.yaml
WIKIMEDIA_TOPIC_ARTIFACTS := $(WIKIMEDIA_TOPIC_EXP)/artifacts
WIKIMEDIA_TOPIC_LABELS    := $(WIKIMEDIA_TOPIC_ARTIFACTS)/prepared/article_topic_labels.jsonl
WIKIMEDIA_TOPIC_SUMMARY   := $(WIKIMEDIA_TOPIC_ARTIFACTS)/prepared/summary.json

.PHONY: help install clean test build-kg experiment neo4j-upload download-wikipedia \
	enrich-wikipedia wikipedia-full \
	wikimedia-topic-labels wikimedia-topic-labels-validate \
	wikimedia-topic-labels-download wikimedia-topic-labels-prepare

## help: Show available targets and their descriptions
help:
	@echo "Usage: make <target> [INPUT=...] [OUTPUT=...] [EXP=...] [WIKI_COUNT=20]"
	@echo ""
	@echo "── Setup ────────────────────────────────────────────"
	@echo "   install           Sync locked core dependencies with uv"
	@echo "   clean             Remove generated output folders"
	@echo ""
	@echo "── Data ─────────────────────────────────────────────"
	@echo "   download-wikipedia  Download Wikipedia articles as JSONL"
	@echo "   enrich-wikipedia    Add outgoing hyperlinks to existing Wikipedia JSONL"
	@echo "   wikipedia-full      Download + enrich Wikipedia articles in one step"
	@echo ""
	@echo "   Wikipedia vars: WIKI_COUNT WIKI_LANGUAGE WIKI_STRATEGY WIKI_TARGET_DEGREE WIKI_OUTPUT"
	@echo "   wikimedia-topic-labels           Prepare pinned Wikimedia topic labels"
	@echo "   wikimedia-topic-labels-validate  Validate label manifest and taxonomy"
	@echo "   wikimedia-topic-labels-download  Download and verify English labels"
	@echo "   wikimedia-topic-labels-prepare   Normalize labels and create QID splits"
	@echo ""
	@echo "── Pipeline ─────────────────────────────────────────"
	@echo "   build-kg          Build a local JSON snapshot (default OUTPUT=graph.json)"
	@echo "   experiment        Run experiments/$(EXP)/config.yaml (set EXP to change it)"
	@echo "   neo4j-upload      Upload an existing knowledge_graph.json to Neo4j without clearing the database"
	@echo ""
	@echo "── Dev ──────────────────────────────────────────────"
	@echo "   test              Run the test suite"
	@echo ""
	@echo "── Quick Start ──────────────────────────────────────"
	@echo "   make install                                   # one-time setup"
	@echo "   make test                                      # verify everything works"
	@echo "   make build-kg INPUT=corpus/ OUTPUT=base.json   # local graph"
	@echo "   make experiment                                # baseline experiment (001)"
	@echo "   make neo4j-upload GRAPH_PATH=base.json"
	@echo "   make download-wikipedia WIKI_COUNT=50          # download 50 articles"
	@echo "   make wikipedia-full WIKI_COUNT=50              # download and enrich with live hyperlinks"

# ═══════════════════════════════════════════════════════════
# Setup
# ═══════════════════════════════════════════════════════════

## install: Install core dependencies
install:
	uv sync --locked

## clean: Remove generated output folders
clean:
	rm -rf output/ generated_KGs/

# ═══════════════════════════════════════════════════════════
# Pipeline
# ═══════════════════════════════════════════════════════════

## build-kg: Build a local JSON snapshot (default OUTPUT=graph.json)
build-kg: export INPUT := $(INPUT)
build-kg: export OUTPUT := $(OUTPUT)
build-kg:
	@test -n "$$INPUT" || { echo "Set INPUT to a corpus path." >&2; exit 2; }
	@test "$(NEO4J)" = 0 && test "$(CLEAR_NEO4J)" = 0 || { echo "Use neo4j-upload separately. Clearing is unsupported." >&2; exit 2; }
	@case "$(VARIANT)" in surface|baseline) ;; *) echo "Use an experiment YAML file for other variants." >&2; exit 2 ;; esac
	uv run --locked kg-gen build --input "$$INPUT" --output "$$OUTPUT"

## experiment: Run experiments/$(EXP)/config.yaml
experiment: export CONFIG = experiments/$(EXP)/config.yaml
experiment:
	uv run --locked kg-gen --experiment "$$CONFIG"

## neo4j-upload: Upload a knowledge_graph.json to Neo4j without clearing the database
##   make neo4j-upload GRAPH=kg/002_llm                  # experiments/kg/002_llm/results/
##   make neo4j-upload GRAPH_PATH=/tmp/polygraph_test/knowledge_graph.json   # arbitrary path
neo4j-upload: export UPLOAD_PATH = $(if $(GRAPH_PATH),$(GRAPH_PATH),$(if $(GRAPH),experiments/$(GRAPH)/results/knowledge_graph.json))
neo4j-upload:
	@test -n "$$UPLOAD_PATH" || { echo "Set GRAPH_PATH to a graph JSON file or GRAPH to an experiment." >&2; exit 2; }
	uv run --locked --extra neo4j python -c "import os; from kglab.kg_export.neo4j.upload import upload_graph; upload_graph(os.environ['UPLOAD_PATH'], clear=False)"

# ═══════════════════════════════════════════════════════════
# Dev
# ═══════════════════════════════════════════════════════════

## test: Run the test suite
test:
	uv run --locked --extra dev python -m pytest tests/ -v

## download-wikipedia: Download Wikipedia articles as KGLab JSONL
##   make download-wikipedia WIKI_STRATEGY=degree WIKI_COUNT=20 WIKI_TARGET_DEGREE=3.0
##   make download-wikipedia WIKI_EXCLUDE_NS=""  # include all namespaces
download-wikipedia:
	uv run --extra data python -c "from kglab.data import Data, RandomSampler, SpecificSampler, DegreeSampler; \
	sampler = DegreeSampler(count=$(WIKI_COUNT), target_degree=$(WIKI_TARGET_DEGREE), max_scan=$(WIKI_MAX_SCAN)$(WIKI_SEED_ARG), exclude_namespaces=[ns for ns in '$(WIKI_EXCLUDE_NS)'.split(',') if ns]) if '$(WIKI_STRATEGY)' == 'degree' else (SpecificSampler() if '$(WIKI_STRATEGY)' == 'specific' else RandomSampler(count=$(WIKI_COUNT), max_scan=$(WIKI_MAX_SCAN)$(WIKI_SEED_ARG))); \
	Data.download('wikipedia', path='$(WIKI_OUTPUT)', language='$(WIKI_LANGUAGE)', snapshot='$(WIKI_SNAPSHOT)', sampler=sampler, enrich=$(WIKI_ENRICH))"

## enrich-wikipedia: Add outgoing Wikipedia hyperlinks to existing JSONL
enrich-wikipedia:
	uv run --extra data python -c "from kglab.data import Data; Data.enrich('wikipedia', input_path='$(WIKI_OUTPUT)', language='$(WIKI_LANGUAGE)')"

## download-data: Download Wikipedia data (edit values in tools/data_retrieval/download_data.py)
download-data:
	uv run --extra data python tools/data_retrieval/download_data.py

## wikipedia-full: Download Wikipedia articles and request live enrichment
wikipedia-full: WIKI_ENRICH = True
wikipedia-full: download-wikipedia
	@echo "Done — $(WIKI_OUTPUT) ready with hyperlinks"

## benchmarks-data: Fetch benchmark golds NOT bundled with the library (RAG)
benchmarks-data:
	uv run python -c "
	from kglab.data import Data
	# Dedup/chunking/NER/quality/resolution golds ship bundled with the
	# library — nothing to fetch. RAG is network-gated, so it is fetched here.
	Data.download('bench_rag', path='benchmarks/data/rag_gold.jsonl')
	print('Done — RAG gold cached; the other stage golds ship with the library')
	"

## wikimedia-topic-labels-validate: Validate pinned Wikimedia manifest and taxonomy
wikimedia-topic-labels-validate:
	uv run $(WIKIMEDIA_TOPIC_TOOL) \
		--manifest $(WIKIMEDIA_TOPIC_MANIFEST) \
		--taxonomy $(WIKIMEDIA_TOPIC_TAXONOMY) \
		--artifacts-dir $(WIKIMEDIA_TOPIC_ARTIFACTS) \
		validate

## wikimedia-topic-labels-download: Download and verify pinned English topic labels
wikimedia-topic-labels-download: wikimedia-topic-labels-validate
	uv run $(WIKIMEDIA_TOPIC_TOOL) \
		--manifest $(WIKIMEDIA_TOPIC_MANIFEST) \
		--taxonomy $(WIKIMEDIA_TOPIC_TAXONOMY) \
		--artifacts-dir $(WIKIMEDIA_TOPIC_ARTIFACTS) \
		download labels_en

## wikimedia-topic-labels-prepare: Normalize labels and create deterministic QID splits
wikimedia-topic-labels-prepare: wikimedia-topic-labels-download
	@if test -s $(WIKIMEDIA_TOPIC_LABELS) && test -s $(WIKIMEDIA_TOPIC_SUMMARY); then \
		echo "Wikimedia topic labels already prepared: $(WIKIMEDIA_TOPIC_LABELS)"; \
	else \
		uv run $(WIKIMEDIA_TOPIC_TOOL) \
			--manifest $(WIKIMEDIA_TOPIC_MANIFEST) \
			--taxonomy $(WIKIMEDIA_TOPIC_TAXONOMY) \
			--artifacts-dir $(WIKIMEDIA_TOPIC_ARTIFACTS) \
			prepare; \
	fi

## wikimedia-topic-labels: Complete Experiment 002 label preparation workflow
wikimedia-topic-labels: wikimedia-topic-labels-prepare
