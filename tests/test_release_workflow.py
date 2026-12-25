"""Release acceptance as an installed user sees it, using only documented public names.

``ReleaseWorkflow`` runs twice: here against the checkout, and in the clean environment of
``tools/check_wheel.py`` against the built wheel. It therefore uses only the standard library,
KGLab and NetworkX, which ``Graph.to_networkx`` returns. The first line of each docstring is
the expectation shown in the release table.

The network is blocked in this process and in every child process. A refused attempt fails
the test even if KGLab handles the error.
"""

import importlib.util
import json
import re
import shutil
import socket
import subprocess
import sys
import sysconfig
import tempfile
import unittest
import zipfile
from importlib.metadata import version
from pathlib import Path
from unittest import mock

import networkx as nx

import kglab

ROOT = Path(__file__).resolve().parents[1]

#: Names that the shared contract promises from ``import kglab``.
PUBLIC = [
    "Candidate",
    "Chunk",
    "Dataset",
    "Document",
    "Entity",
    "Evidence",
    "Extraction",
    "Fact",
    "Graph",
    "Labels",
    "Mention",
    "Pipeline",
    "SQLiteStore",
    "Snapshot",
    "benchmark",
    "compose",
    "datasets",
    "load_extraction",
    "make_chunk",
    "make_mention",
    "save_extraction",
]

#: Packages from the optional extras, and spaCy, which the default recipe never needs.
OPTIONAL = [
    "bs4",
    "datasets",
    "datasketch",
    "deepeval",
    "dotenv",
    "faiss",
    "ftfy",
    "huggingface_hub",
    "langchain",
    "lxml",
    "neo4j",
    "openai",
    "peft",
    "pymongo",
    "requests",
    "sentence_transformers",
    "spacy",
    "torch",
    "torch_geometric",
    "trafilatura",
    "transformers",
    "underthesea",
]

GUARD = """
import atexit, os, sys
attempts = []
def refuse(event, args):
    if event in ("socket.connect", "socket.getaddrinfo", "socket.gethostbyname", "socket.sendto"):
        attempts.append(event)
        raise OSError("the network is disabled in this test")
def report():
    if attempts:
        print("NETWORK ATTEMPT", attempts, file=sys.stderr, flush=True)
        os._exit(97)
sys.addaudithook(refuse)
atexit.register(report)
"""
LAUNCH = """
import runpy
sys.argv = sys.argv[1:]
runpy.run_path(sys.argv[0], run_name="__main__")
"""

#: The example in the shared contract, unchanged apart from the checks at the end.
EXAMPLE = """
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

assert (len(graph.entities), len(replayed.entities)) == (3, 4)
import os
assert sorted(os.listdir()) == ["base.json", "comparison.json", "expanded.db", "graph.graphml"]
loaded = {name.partition(".")[0] for name in sys.modules}
assert not loaded.intersection(OPTIONAL), sorted(loaded.intersection(OPTIONAL))
"""

ALICE = ("Alice", "works_at", "Acme")
BOB = ("Bob", "works_at", "Acme")
A_AND_B = {
    ALICE: {("A", "Alice works at Acme.")},
    BOB: {("B", "Bob works at Acme.")},
}
ALL_FOUR = {**A_AND_B, ALICE: {("A", "Alice works at Acme."), ("D", "Alice works at Acme.")}}

# What a user might write for posts from a forum. Nothing is registered with KGLab.
POSTS = [
    {"id": "t3_1", "body": "Dana joined Initech. Søren joined Globex.", "score": 7},
    {"id": "t3_2", "body": "🎉 Priya joined InitechCorp!", "score": 0},
]
JOINED = re.compile(r"(\w+) joined (\w+)")


def posts(rows=POSTS):
    for row in rows:
        yield kglab.Document(
            content=row["body"],
            source="forum",
            doc_id=f"posts:{row['id']}",
            metadata={
                "url": f"https://forum.example/{row['id']}?a=1&b=2",
                "score": row["score"],
                "tags": ["çà", {"nested": None}],
            },
        )


class Joined:
    """A joint extractor that counts its calls."""

    cache_key = {"method": "joined", "version": 1}

    def __init__(self):
        self.calls = 0

    def __call__(self, document, chunk):
        self.calls += 1
        mentions, candidates = [], []
        for match in JOINED.finditer(document.content, chunk.start, chunk.end):
            person = kglab.make_mention(document, *match.span(1), "PERSON")
            company = kglab.make_mention(document, *match.span(2), "ORG")
            mentions += person, company
            candidates.append(
                kglab.Candidate(person.id, "works_at", company.id, chunk.id, *match.span())
            )
        return mentions, candidates


def same_company(mentions):
    """Merge one alias that exact names keep apart."""
    return {m.id: f"entity:{m.type}:{m.name.removesuffix('Corp')}" for m in mentions}


def separate(mentions):
    return {m.id: f"entity:{m.id}" for m in mentions}


def cited(graph):
    """Map each fact, by entity names, to the source and passage of its citations."""
    names = {entity.id: entity.name for entity in graph.entities}
    texts = {doc.doc_id: doc.content for doc in graph.snapshot.extraction.documents}
    return {
        (names[fact.subject], fact.predicate, names[fact.object]): {
            (e.source, "" if e.start is None else texts[e.source][e.start : e.end])
            for e in fact.evidence
        }
        for fact in graph.facts
    }


def cited_in_view(view):
    """Read the same from a NetworkX view or a GraphML file, where lists are JSON strings."""
    found = {}
    for source, target, edge in view.edges(data=True):
        relations = edge["relations"]
        for row in json.loads(relations) if isinstance(relations, str) else relations:
            if row["predicate"] not in ("part_of", "next", "appears_in"):
                key = view.nodes[source]["name"], row["predicate"], view.nodes[target]["name"]
                found.setdefault(key, set()).add((row["source"], row["evidence_sentence"]))
    return found


def numbers(result):
    """Keep only the parts of a benchmark result that do not depend on names or time."""
    metrics = result["metrics"]
    rates = ("status", "tp", "fp", "fn", "precision", "recall", "f1")
    return {
        "counts": metrics["counts"],
        **{
            section: [metrics[section][rate] for rate in rates]
            for section in ("mentions", "entities", "facts", "resolution")
        },
    }


def without_time(report):
    """Return a report as saved, without the observed durations."""
    data = json.loads(json.dumps(report.to_dict()))
    for result in data["results"].values():
        del result["seconds"]
    return data


def write_rows(path, documents):
    rows = ({"id": d.doc_id, "text": d.content, "source": d.source} for d in documents)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def run_python(code, *args, cwd):
    """Run code in a fresh process without a network or any PYTHON* settings."""
    done = subprocess.run(
        [sys.executable, "-I", "-X", "utf8", "-c", GUARD + code, *map(str, args)],
        cwd=cwd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=300,
    )
    assert "NETWORK ATTEMPT" not in done.stderr, done.stderr
    return done


def kg_gen(*args, cwd):
    """Run the installed command."""
    script = Path(sysconfig.get_path("scripts")) / "kg-gen"
    return run_python(LAUNCH, script, *args, cwd=cwd)


class ReleaseWorkflow(unittest.TestCase):
    def setUp(self):
        # Spaces and non-ASCII letters must work in every path.
        scratch = Path(tempfile.mkdtemp(prefix="kglab release ü "))
        self.addCleanup(shutil.rmtree, scratch)
        self.scratch = scratch.resolve()

        def refuse(*args, **kwargs):
            raise OSError("the network is disabled in this test")

        for owner, name in ((socket, "getaddrinfo"), (socket.socket, "connect")):
            patch = mock.patch.object(owner, name, side_effect=refuse)
            blocked = patch.start()
            # Cleanups run in reverse, so this also sees attempts whose error was handled.
            self.addCleanup(blocked.assert_not_called)
            self.addCleanup(patch.stop)

    def refused(self, *args):
        """Run a command that must fail with an explanation and leave every file as it was."""

        def files():
            return {p: p.read_bytes() for p in self.scratch.rglob("*") if p.is_file()}

        before = files()
        done = kg_gen(*args, cwd=self.scratch)
        assert done.returncode != 0, done.stdout
        assert done.stderr.strip()
        assert "Traceback" not in done.stderr, done.stderr
        assert files() == before
        return done.stderr

    # ── Surface ────────────────────────────────────────────────

    def test_public_names(self):
        """Every documented name is importable from kglab, next to the older entry points"""
        assert [name for name in PUBLIC if not hasattr(kglab, name)] == []
        for owner, names in (
            (kglab.datasets, ("tiny", "from_paths", "wikipedia")),
            (kglab.benchmark, ("compare",)),
        ):
            assert [name for name in names if not callable(getattr(owner, name, None))] == []
        assert kglab.__version__ == version("kglab")

        from kglab.pipelines import Baseline
        from kglab.pipelines import Pipeline as LegacyPipeline

        assert issubclass(Baseline, LegacyPipeline)
        assert kglab.Pipeline is not LegacyPipeline

    def test_documented_example(self):
        """The documented example runs offline in a new process without optional packages"""
        done = run_python(f"OPTIONAL = {OPTIONAL}\n{EXAMPLE}", cwd=self.scratch)
        assert done.returncode == 0, done.stderr
        assert "'Acme' became 2 entities" in done.stdout

    # ── Meaning ────────────────────────────────────────────────

    def test_first_batch(self):
        """A and B give 3 entities, 4 occurrences, 2 directed facts and 7 nodes"""
        sample = kglab.datasets.tiny()
        assert [(d.doc_id, d.content) for d in sample.documents] == [
            ("A", "Alice works at Acme."),
            ("B", "Bob works at Acme."),
        ]
        graph = kglab.Pipeline.local().build(sample.documents)
        extraction = graph.snapshot.extraction
        assert len(extraction.documents) == len(extraction.chunks) == 2
        assert len(extraction.mentions) == 4
        assert sorted((e.name, e.type) for e in graph.entities) == [
            ("Acme", "ORG"),
            ("Alice", "PERSON"),
            ("Bob", "PERSON"),
        ]
        assert cited(graph) == A_AND_B
        acme = {graph.snapshot.membership[m.id] for m in extraction.mentions if m.name == "Acme"}
        assert len(acme) == 1

        view = graph.to_networkx()
        assert view.number_of_nodes() == 7
        assert cited_in_view(view) == A_AND_B
        # Structural links exist in the view only.
        assert view.has_edge(extraction.chunks[0].id, "A")
        assert {fact.predicate for fact in graph.facts} == {"works_at"}

    def test_second_batch_in_every_representation(self):
        """C adds no fact, D adds evidence, and all formats hold both batches"""
        sample = kglab.datasets.tiny()
        base = kglab.Pipeline.local()
        graph = base.add(base.build(sample.documents), documents=sample.more_documents)
        assert [d.doc_id for d in sample.more_documents] == ["C", "D"]
        assert len(graph.entities) == 3

        store = kglab.SQLiteStore(self.scratch / "both.db")
        graph.save(store)
        graph.save(self.scratch / "both.json")
        graph.export(self.scratch / "both.graphml")
        loaded = [
            graph,
            kglab.Graph.load(self.scratch / "both.json"),
            kglab.Graph.load(kglab.SQLiteStore(self.scratch / "both.db")),
        ]
        for copy in loaded:
            copy.validate()
            assert copy.snapshot == graph.snapshot
            assert cited(copy) == ALL_FOUR
            assert [d.doc_id for d in copy.snapshot.extraction.documents] == list("ABCD")
        for view in (graph.to_networkx(), nx.read_graphml(self.scratch / "both.graphml")):
            assert cited_in_view(view) == ALL_FOUR
            assert set("ABCD") < set(view)
            assert view.nodes["C"]["content"] == "Alice never worked at Beta."

    def test_batches_in_any_order(self):
        """A+B at once, B added to a reloaded A, and B+A give the same graph"""
        a, b = kglab.datasets.tiny().documents
        base = kglab.Pipeline.local()
        together = base.build([a, b])
        base.build([a]).save(self.scratch / "a.json")
        later = base.add(kglab.Graph.load(self.scratch / "a.json"), documents=[b])
        assert later.snapshot == together.snapshot == base.build([b, a]).snapshot

    def test_duplicate_ingestion(self):
        """Replaying documents changes nothing, and a changed record is refused"""
        sample = kglab.datasets.tiny()
        base = kglab.Pipeline.local()
        a, b = sample.documents
        graph = base.build([a, b, a])
        before = graph.snapshot
        assert cited(graph) == A_AND_B
        assert base.add(graph, documents=[b, a]).snapshot == before

        changed_text = kglab.Document("Alice founded Acme.", source=a.source, doc_id="A")
        changed_url = kglab.Document(
            a.content, source=a.source, doc_id="A", metadata={"url": "https://example.org/a"}
        )
        for changed in (changed_text, changed_url):
            with self.assertRaisesRegex(ValueError, "'A'"):
                base.add(graph, documents=[changed])
            with self.assertRaisesRegex(ValueError, "'A'"):
                base.build([a, changed])
        assert graph.snapshot == before

    def test_manual_evidence(self):
        """A reviewed fact keeps its own source through storage and later batches"""
        sample = kglab.datasets.tiny()
        base = kglab.Pipeline.local()
        graph = base.build(sample.documents)
        names = {e.name: e.id for e in graph.entities}
        carol = kglab.Entity("person:carol", "Carol", "PERSON")
        review = (kglab.Evidence("review:2024-05"),)
        reviewed = graph.add_facts(
            [
                kglab.Fact(carol.id, "works_at", names["Acme"], review),
                kglab.Fact(names["Alice"], "works_at", names["Acme"], review),
            ],
            entities=[carol],
        )
        assert cited(graph) == A_AND_B

        store = kglab.SQLiteStore(self.scratch / "reviewed.db")
        reviewed.save(store)
        later = base.add(kglab.Graph.load(store), documents=sample.more_documents)
        manual = ("review:2024-05", "")
        expected = {
            BOB: ALL_FOUR[BOB],
            ALICE: ALL_FOUR[ALICE] | {manual},
            ("Carol", "works_at", "Acme"): {manual},
        }
        assert cited(later) == cited_in_view(later.to_networkx()) == expected

        with self.assertRaisesRegex(ValueError, "[Mm]issing manual evidence"):
            graph.add_facts([kglab.Fact(names["Bob"], "knows", names["Alice"], ())])
        with self.assertRaisesRegex(ValueError, "endpoint"):
            graph.add_facts([kglab.Fact("person:nobody", "works_at", names["Acme"], review)])

    # ── Extension ──────────────────────────────────────────────

    def test_own_source_extractor_and_resolver(self):
        """A post generator, extractor and resolver work without registration"""
        joined = Joined()
        base = kglab.Pipeline.local().replace(extractor=joined)
        plain = base.build(posts())
        dana, soren, priya = (
            ("Dana", "works_at", "Initech"),
            ("Søren", "works_at", "Globex"),
            ("Priya", "works_at", "InitechCorp"),
        )
        first, second = "posts:t3_1", "posts:t3_2"
        assert cited(plain) == {
            dana: {(first, "Dana joined Initech")},
            soren: {(first, "Søren joined Globex")},
            priya: {(second, "Priya joined InitechCorp")},
        }

        merged = base.replace(resolver=same_company).build(posts())
        companies = [e for e in merged.entities if e.type == "ORG"]
        assert len(companies) == 2
        (initech,) = (e for e in companies if e.name.startswith("Initech"))
        assert {initech.name, *initech.aliases} == {"Initech", "InitechCorp"}
        assert len(merged.facts) == 3

        def people_and_companies(document, chunk):
            return joined(document, chunk)[0]

        def employment(document, chunk, mentions):
            return joined(document, chunk)[1]

        composed = base.replace(extractor=kglab.compose(people_and_companies, employment))
        result = composed.build(posts()).snapshot
        assert (result.facts, result.membership) == (
            plain.snapshot.facts,
            plain.snapshot.membership,
        )
        # Without a declared cache key, an append could mix two methods.
        assert composed.preparation_key() is None
        with self.assertRaisesRegex(ValueError, "cache key"):
            composed.add(composed.build(posts()), documents=kglab.datasets.tiny().documents)

    def test_transforms_and_metadata(self):
        """Transforms run in the given order, and metadata survives storage"""

        def step(name):
            def add_step(document):
                steps = [*document.metadata.get("steps", []), name]
                return kglab.Document(
                    document.content,
                    document.source,
                    document.doc_id,
                    document.language,
                    {**document.metadata, "steps": steps},
                )

            return add_step

        one, two = step("one"), step("two")
        base = kglab.Pipeline.local().replace(extractor=Joined())
        original = next(posts())
        for transforms, steps in (((one, two), ["one", "two"]), ((two, one), ["two", "one"])):
            graph = base.replace(transforms=transforms).build(posts())
            path = self.scratch / f"{steps[0]}.db"
            graph.save(kglab.SQLiteStore(path))
            graph.save(path.with_suffix(".json"))
            for target in (kglab.SQLiteStore(path), path.with_suffix(".json")):
                document = kglab.Graph.load(target).snapshot.extraction.documents[0]
                assert document.metadata == {**original.metadata, "steps": steps}
                assert (document.content, document.source, document.doc_id) == (
                    original.content,
                    original.source,
                    original.doc_id,
                )
        assert "steps" not in original.metadata

    # ── Comparison ─────────────────────────────────────────────

    def test_one_changed_merge(self):
        """Changing one merge shows that merge with its passages and extracts only once"""
        documents = tuple(posts())
        at = documents[1].content.index
        clusters = {}
        for document, name, kind, key in (
            (documents[0], "Dana", "PERSON", "dana"),
            (documents[0], "Initech", "ORG", "initech"),
            (documents[0], "Søren", "PERSON", "soren"),
            (documents[0], "Globex", "ORG", "globex"),
            (documents[1], "Priya", "PERSON", "priya"),
            (documents[1], "InitechCorp", "ORG", "initech"),
        ):
            start = document.content.index(name)
            mention = kglab.make_mention(document, start, start + len(name), kind)
            clusters[mention.id] = key
        facts = (
            ("dana", "works_at", "initech"),
            ("soren", "works_at", "globex"),
            ("priya", "works_at", "initech"),
        )
        labeled = kglab.Dataset(documents, labels=kglab.Labels(facts, clusters))

        joined = Joined()
        base = kglab.Pipeline.local().replace(extractor=joined)
        recipes = {"exact": base, "alias": base.replace(resolver=same_company)}
        report = kglab.benchmark.compare(recipes, dataset=labeled)
        # Two sentences in the first post and one in the second.
        assert joined.calls == 3
        exact, alias = report.results["exact"], report.results["alias"]
        assert alias["replayed"] and alias["shared_with"] == "exact"
        assert alias["differences"]["changed_settings"] == ["resolver"]
        assert (exact["metrics"]["facts"]["f1"], alias["metrics"]["facts"]["f1"]) == (2 / 3, 1.0)
        assert alias["metrics"]["resolution"]["f1"] == 1.0

        (merge,) = (d for d in report.differences(limit=None) if d["kind"] == "merge")
        occurrences = [o for entity in merge["before"] for o in entity["occurrences"]]
        assert {(o["source"], o["start"], o["text"]) for o in occurrences} == {
            ("posts:t3_1", documents[0].content.index("Initech"), "Initech"),
            ("posts:t3_2", at("InitechCorp"), "InitechCorp"),
        }

    def test_replay(self):
        """A saved extraction and a saved report are reproduced without extracting again"""
        joined = Joined()
        base = kglab.Pipeline.local().replace(extractor=joined)
        trial = base.replace(resolver=separate)
        path = self.scratch / "extraction.json"
        kglab.save_extraction(base.extract(posts()), path)
        calls = joined.calls
        frozen = kglab.load_extraction(path)
        graphs = base.from_extraction(frozen), trial.from_extraction(frozen)
        assert joined.calls == calls
        assert [len(graph.entities) for graph in graphs] == [6, 6]
        assert graphs[0].snapshot == base.build(posts()).snapshot
        assert graphs[1].snapshot == trial.build(posts()).snapshot

        def compare():
            recipe = kglab.Pipeline.local()
            return kglab.benchmark.compare(
                {"base": recipe, "trial": recipe.replace(resolver=separate)},
                dataset=kglab.datasets.tiny(),
            )

        report = compare()
        assert [r["metrics"]["counts"]["entities"] for r in report.results.values()] == [3, 4]
        saved = self.scratch / "report.json"
        report.save(saved)
        assert json.loads(saved.read_text(encoding="utf-8")) == report.to_dict()
        assert without_time(compare()) == without_time(report)

    def test_scoring_oracle(self):
        """One spurious fact gives F1 0.8, links alone give 0, and no labels give no score"""
        sample = kglab.datasets.tiny()
        base = kglab.Pipeline.local()

        class Spurious:
            """A whole pipeline of another kind, with build() only."""

            def build(self, documents):
                graph = base.build(documents)
                names = {e.name: e.id for e in graph.entities}
                wrong = kglab.Fact(
                    names["Alice"], "works_at", names["Bob"], (kglab.Evidence("model:other"),)
                )
                return graph.add_facts([wrong])

        def only_mentions(document, chunk):
            return (kglab.make_mention(document, 0, document.content.index(" "), "PERSON"),), ()

        arms = {"base": base, "other": Spurious(), "links": base.replace(extractor=only_mentions)}
        results = kglab.benchmark.compare(arms, dataset=sample).results
        facts = {name: result["metrics"]["facts"] for name, result in results.items()}
        assert [facts["other"][k] for k in ("tp", "fp", "fn", "f1")] == [2, 1, 0, 0.8]
        assert [facts["links"][k] for k in ("tp", "fp", "fn", "f1")] == [0, 0, 2, 0.0]
        assert facts["base"]["f1"] == 1.0

        unlabeled = kglab.benchmark.compare({"base": base}, dataset=sample.documents)
        section = unlabeled.results["base"]["metrics"]["facts"]
        assert (section["status"], section["f1"]) == ("no_labels", None)
        assert "No labels" in unlabeled.summary()

    def test_unsupported_configuration(self):
        """Unusable recipes, languages and incompatible appends are refused with a reason"""
        base = kglab.Pipeline.local()
        documents = kglab.datasets.tiny().documents
        with self.assertRaisesRegex(TypeError, "linker"):
            base.replace(linker=separate)
        with self.assertRaisesRegex(TypeError, "resolver"):
            base.replace(resolver="embedding")
        with self.assertRaisesRegex(TypeError, "build"):
            kglab.benchmark.compare({"base": object()}, dataset=documents)

        vietnamese = kglab.Document("Lan làm việc tại Acme.", doc_id="vi:1", language="vi")
        with self.assertRaisesRegex(ValueError, "vi:1"):
            base.build([vietnamese])
        with self.assertRaises(ValueError):
            base.build([])

        graph = base.build(documents)
        with self.assertRaisesRegex(ValueError, "[Rr]ebuild"):
            base.replace(extractor=Joined()).add(graph, documents=posts())

        def fails(mentions):
            raise RuntimeError("resolver is offline")

        arms = {"base": base, "broken": base.replace(resolver=fails)}
        report = kglab.benchmark.compare(arms, dataset=documents)
        assert [r["status"] for r in report.results.values()] == ["ok", "failed"]
        assert report.results["broken"]["metrics"] is None
        assert "resolver is offline" in report.summary()

    # ── Files ──────────────────────────────────────────────────

    def test_custom_paths(self):
        """Local files load from any path, and existing output is never replaced silently"""
        folder = self.scratch / "my données"
        folder.mkdir()
        write_rows(folder / "rows.jsonl", kglab.datasets.tiny().documents)
        (folder / "note.txt").write_text("Zoë works at Acme.", encoding="utf-8")
        dataset = kglab.datasets.from_paths([folder])
        assert dataset.labels is None
        base = kglab.Pipeline.local()
        graph = base.build(dataset.documents)
        assert cited(graph) == A_AND_B | {
            ("Zoë", "works_at", "Acme"): {("file:note.txt", "Zoë works at Acme.")}
        }

        smaller = base.build(kglab.datasets.tiny().documents)
        target = self.scratch / "new" / "sub folder"
        for path, store in (
            (target / "graph.json", target / "graph.json"),
            (target / "graph.db", kglab.SQLiteStore(target / "graph.db")),
        ):
            graph.save(store)
            saved = path.read_bytes()
            with self.assertRaises(FileExistsError):
                smaller.save(store)
            assert path.read_bytes() == saved
            smaller.save(store, overwrite=True)
            assert kglab.Graph.load(store).snapshot == smaller.snapshot
        with self.assertRaisesRegex(FileNotFoundError, "absent"):
            kglab.datasets.from_paths([self.scratch / "absent.jsonl"])

    def test_sqlite_in_another_process(self):
        """Another process reopens the database, appends to it and gets the same graph"""
        sample = kglab.datasets.tiny()
        base = kglab.Pipeline.local()
        graph = base.build(sample.documents)
        graph.save(kglab.SQLiteStore(self.scratch / "graph.db"))
        done = run_python(
            """
from kglab import Graph, Pipeline, SQLiteStore, datasets
store = SQLiteStore("graph.db")
later = Pipeline.local().add(Graph.load(store), documents=datasets.tiny().more_documents)
later.save(store, overwrite=True)
""",
            cwd=self.scratch,
        )
        assert done.returncode == 0, done.stderr
        reopened = kglab.Graph.load(kglab.SQLiteStore(self.scratch / "graph.db"))
        assert reopened.snapshot == base.add(graph, documents=sample.more_documents).snapshot
        assert cited(reopened) == ALL_FOUR

    # ── Commands ───────────────────────────────────────────────

    def command(self, *args):
        done = kg_gen(*args, cwd=self.scratch)
        assert done.returncode == 0, done.stderr
        return done

    def test_commands_match_python(self):
        """kg-gen build, add, export and benchmark give the same results as Python"""
        sample = kglab.datasets.tiny()
        a, b = self.scratch / "a.jsonl", self.scratch / "b.jsonl"
        write_rows(a, sample.documents)
        write_rows(b, sample.more_documents)
        self.command("build", "--input", "a.jsonl", "--output", "a.json")
        self.command("add", "--graph", "a.json", "--input", "b.jsonl", "--output", "ab.json")
        self.command("export", "--graph", "ab.json", "--output", "ab.graphml")
        self.command("benchmark", "--dataset", "tiny", "--output", "report.json")

        base = kglab.Pipeline.local()
        first = base.build(kglab.datasets.from_paths([a]).documents)
        both = base.add(first, documents=kglab.datasets.from_paths([b]).documents)
        assert kglab.Graph.load(self.scratch / "a.json").snapshot == first.snapshot
        assert kglab.Graph.load(self.scratch / "ab.json").snapshot == both.snapshot
        assert cited(both) == ALL_FOUR

        both.export(self.scratch / "python.graphml")
        exported, expected = (
            nx.read_graphml(self.scratch / name) for name in ("ab.graphml", "python.graphml")
        )
        assert dict(exported.nodes(data=True)) == dict(expected.nodes(data=True))
        assert list(exported.edges(data=True)) == list(expected.edges(data=True))

        report = json.loads((self.scratch / "report.json").read_text(encoding="utf-8"))
        python = kglab.benchmark.compare(
            {"exact": base, "separate": base.replace(resolver=separate)}, dataset=sample
        )
        assert next(iter(report["results"])) == report["control"]
        assert [numbers(r) for r in report["results"].values()] == [
            numbers(r) for r in python.results.values()
        ]

        written = {p.name for p in self.scratch.iterdir()}
        asked = {"a.jsonl", "b.jsonl", "a.json", "ab.json", "ab.graphml", "report.json"}
        # A successful run may add a manifest. Nothing else is expected.
        assert [n for n in written - asked - {"python.graphml"} if "manifest" not in n] == []

    def test_command_failures(self):
        """A failed command exits nonzero, names the problem and leaves files unchanged"""
        a, _ = kglab.datasets.tiny().documents
        write_rows(self.scratch / "a.jsonl", [a])
        self.command("build", "--input", "a.jsonl", "--output", "a.json")
        write_rows(
            self.scratch / "changed.jsonl",
            [kglab.Document("Alice founded Acme.", source=a.source, doc_id="A")],
        )
        (self.scratch / "broken.jsonl").write_text('{"id": "X", "text": \n', encoding="utf-8")
        (self.scratch / "vi.jsonl").write_text(
            '{"id": "vi:1", "text": "Lan works at Acme.", "language": "vi"}\n', encoding="utf-8"
        )

        def build(path, output="new.json"):
            return self.refused("build", "--input", path, "--output", output)

        assert "absent.jsonl" in build("absent.jsonl")
        assert "broken.jsonl:1" in build("broken.jsonl")
        assert "vi:1" in build("vi.jsonl")
        assert "a.json" in build("a.jsonl", output="a.json")

        add = ("add", "--graph", "a.json", "--output", "new.json", "--input")
        assert "'A'" in self.refused(*add, "changed.jsonl")
        assert "absent.json" in self.refused(
            "export", "--graph", "absent.json", "--output", "new.graphml"
        )
        assert "nonesuch" in self.refused(
            "benchmark", "--dataset", "nonesuch", "--output", "new.json"
        )
        self.refused("build", "--input", "a.jsonl", "--linking", "--output", "new.json")

    def test_supplied_experiment(self):
        """The supplied YAML experiment runs offline from another directory"""
        source = ROOT / "experiments/kg/001_baseline"
        copy = self.scratch / "my experiment"
        shutil.copytree(source, copy, ignore=shutil.ignore_patterns("results", "outputs"))
        config = copy / "config.yaml"
        elsewhere = self.scratch / "elsewhere"
        elsewhere.mkdir()

        invalid = copy / "invalid.yaml"
        text = config.read_text(encoding="utf-8")
        invalid.write_text(f"{text}\nunexpected_setting: 1\n", encoding="utf-8")
        assert "unexpected_setting" in self.refused("--experiment", invalid)
        assert "absent.yaml" in self.refused("--experiment", copy / "absent.yaml")

        done = kg_gen("--experiment", config, cwd=elsewhere)
        assert done.returncode == 0, done.stderr
        (summary,) = self.scratch.rglob("results_summary.json")
        result = json.loads(summary.read_text(encoding="utf-8"))
        metrics = result["metrics"]
        assert (metrics["num_entities"], metrics["num_triples"], metrics["num_nodes"]) == (3, 2, 7)
        assert metrics["facts"]["status"] == "no_labels"
        expected = kglab.Pipeline.local().build(kglab.datasets.tiny().documents)
        saved = kglab.Graph.load(copy / "outputs" / "knowledge_graph.json")
        assert saved.snapshot == expected.snapshot
        self.refused("--experiment", config)
        assert json.loads(summary.read_text(encoding="utf-8")) == result
        # Paths in a config are relative to the config, not to the caller.
        assert list(elsewhere.iterdir()) == []


@unittest.skipUnless((ROOT / "tools/check_wheel.py").exists(), "only in a checkout")
class WheelCheckTool(unittest.TestCase):
    """Offline checks of the tool itself. Its full run needs a package index."""

    tool = ROOT / "tools/check_wheel.py"

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)

    def load(self):
        spec = importlib.util.spec_from_file_location("check_wheel", self.tool)
        tool = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(tool)
        return tool

    def rejected(self, path):
        done = subprocess.run(
            [sys.executable, self.tool, path], capture_output=True, text=True, timeout=60
        )
        assert done.returncode == 1, done.stdout + done.stderr
        assert "Traceback" not in done.stderr
        return done.stderr

    def wheel(self, name, *files):
        path = self.folder / f"{name}-1.0-py3-none-any.whl"
        with zipfile.ZipFile(path, "w") as archive:
            archive.writestr(f"{name}-1.0.dist-info/METADATA", f"Name: {name}\nVersion: 1.0\n")
            for file in files:
                archive.writestr(file, "")
        return path

    def test_rejects_other_files_before_installing(self):
        assert "No such wheel" in self.rejected(self.folder / "absent.whl")
        (self.folder / "text.whl").write_text("not a zip archive")
        assert "not a wheel" in self.rejected(self.folder / "text.whl")
        assert "expected kglab" in self.rejected(self.wheel("other"))

    def test_empty_workflow_cannot_pass_on_packaging_checks_alone(self):
        cases = self.folder / "empty.py"
        cases.write_text(
            "import unittest\nclass ReleaseWorkflow(unittest.TestCase): pass\n", encoding="utf-8"
        )
        result = self.folder / "results.json"
        done = subprocess.run(
            [sys.executable, "-I", "-c", self.load().RUN_CASES, cases, result],
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert done.returncode != 0
        assert "No workflow checks discovered" in done.stderr
        assert not result.exists()

    def test_incomplete_results_fail(self):
        tool = self.load()
        passed = tool.Row("a", "as expected", "PASS")
        with mock.patch("builtins.print"):
            assert tool.report([passed]) == 0
            for status in ("SKIP", "FAIL"):
                assert tool.report([passed, tool.Row("b", "why", status)]) == 1
            assert tool.report([]) == 1

    def test_unexpected_contents_are_reported(self):
        rows = self.load().check_contents(self.wheel("kglab", "kglab/__init__.py", "ml/train.py"))
        assert [row.status for row in rows] == ["FAIL", "FAIL"]
        assert "ml" in rows[0].observation
        assert "tiny.json" in rows[1].observation
        for stale in ("kglab/models/old.py", "kglab/pipelines/llm/old.py"):
            row, _ = self.load().check_contents(self.wheel("kglab", "kglab/__init__.py", stale))
            assert row.status == "FAIL"
            assert stale in row.observation

    def test_another_installed_package_is_refused(self):
        tool = self.load()
        wheel = self.wheel("kglab", "kglab/__init__.py")
        venv = self.folder / "venv"
        installed = venv / "kglab" / "__init__.py"
        installed.parent.mkdir(parents=True)
        installed.write_text("")
        good = {
            "location": str(installed),
            "root": str(venv),
            "version": "1.0",
            "metadata_version": "1.0",
            "direct_url": {"archive_info": {"hashes": {"sha256": "abc"}}},
        }

        def verify(**changes):
            return tool.verify_installed(wheel, "abc", "1.0", venv, {**good, **changes})

        assert verify() == installed.resolve()
        for changes, reason in (
            ({"location": kglab.__file__}, "outside the new environment"),
            ({"version": "2.0"}, "__version__ is 2.0"),
            # An index install has no direct_url.json.
            ({"direct_url": {}}, "from another file"),
        ):
            with self.assertRaisesRegex(tool.CheckError, reason):
                verify(**changes)
        installed.write_text("changed = True")
        with self.assertRaisesRegex(tool.CheckError, "differs"):
            verify()


if __name__ == "__main__":
    unittest.main()
