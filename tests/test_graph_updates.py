"""Non-mutating append through real source, resolution and persistence boundaries."""

from dataclasses import replace

import networkx as nx
import pytest

from kglab._shared.records import Entity, Evidence, Extraction, Fact, to_record
from kglab.data import tiny
from kglab.graph import Graph, combine_extractions, restore_manual
from kglab.kg_build.build.assemble import assemble
from kglab.kg_build.extract.local import rules
from kglab.kg_build.resolve.local import exact
from kglab.kg_export.sqlite_store import SQLiteStore
from kglab.preprocess.local import sentences

SAMPLE = tiny()
A, B = SAMPLE.documents
C, D = SAMPLE.more_documents


def _extraction(*documents):
    chunks, mentions, candidates = [], [], []
    for doc in documents:
        for chunk in sentences(doc):
            chunks.append(chunk)
            found, claims = rules(doc, chunk)
            mentions.extend(found)
            candidates.extend(claims)
    return Extraction(documents, tuple(chunks), tuple(mentions), tuple(candidates), "fixture")


def _resolve(extraction):
    return Graph(assemble(extraction, exact(extraction.mentions)))


def _append(graph, *documents):
    union = combine_extractions(graph.snapshot.extraction, _extraction(*documents))
    return restore_manual(graph, _resolve(union))


def test_json_append_order_and_source_oracle(tmp_path):
    path = tmp_path / "base.json"
    initial = _resolve(_extraction(A))
    before = to_record(initial.snapshot)
    assert initial.save(str(path)) == path
    old = Graph.load(path)
    assert to_record(old.snapshot) == before
    graph = _append(old, B)
    graph.validate()
    assert to_record(old.snapshot) == to_record(Graph.load(path).snapshot) == before
    assert graph.snapshot == _resolve(_extraction(A, B)).snapshot
    assert graph.snapshot == _resolve(_extraction(B, A)).snapshot
    assert len(graph.snapshot.extraction.documents) == len(graph.snapshot.extraction.chunks) == 2
    assert len(graph.snapshot.membership) == 4
    assert len(graph.entities) == 3
    assert len(graph.to_networkx()) == 7
    names = {e.id: e.name for e in graph.entities}
    assert {(names[f.subject], f.predicate, names[f.object]) for f in graph.facts} == {
        ("Alice", "works_at", "Acme"),
        ("Bob", "works_at", "Acme"),
    }
    negative = _append(graph, C)
    assert negative.facts == graph.facts
    expanded = _append(negative, D, B)
    assert expanded.snapshot == _resolve(_extraction(D, C, B, A)).snapshot
    assert {names[f.subject]: [e.source for e in f.evidence] for f in expanded.facts} == {
        "Alice": ["A", "D"],
        "Bob": ["B"],
    }
    assert to_record(_append(expanded, D, A).snapshot) == to_record(expanded.snapshot)
    with pytest.raises(FileExistsError):
        expanded.save(path)
    expanded.save(path, overwrite=True)
    assert to_record(Graph.load(str(path)).snapshot) == to_record(expanded.snapshot)
    output = tmp_path / "expanded.graphml"
    assert expanded.export(output) == output
    with pytest.raises(FileExistsError):
        graph.export(output)
    graph.export(output, overwrite=True)
    assert set(nx.read_graphml(output).edges) == set(graph.to_networkx().edges)


def test_store_and_snapshot_errors_explain_how_to_reopen(tmp_path):
    graph = _resolve(_extraction(A))
    db = tmp_path / "saved.db"
    graph.save(SQLiteStore(db))
    with pytest.raises(ValueError, match="Graph.load.*SQLiteStore"):
        Graph.load(db)
    with pytest.raises(ValueError, match="SQLiteStore"):
        graph.save(db, overwrite=True)
    assert Graph.load(SQLiteStore(db)).snapshot == graph.snapshot
    with pytest.raises(TypeError, match="JSON path"):
        Graph.load(None)
    with pytest.raises(TypeError, match="JSON path"):
        graph.save(None)
    view = graph.export(tmp_path / "view.graphml")
    with pytest.raises(ValueError, match="original JSON snapshot"):
        Graph.load(view)

    snapshot = graph.save(tmp_path / "graph.json")
    with pytest.raises(FileExistsError, match="overwrite=True"):
        graph.save(snapshot)
    with pytest.raises(ValueError, match=".db"):
        graph.save(SQLiteStore(snapshot), overwrite=True)
    with pytest.raises(ValueError, match=".graphml"):
        graph.export(snapshot, overwrite=True)
    assert Graph.load(snapshot).snapshot == graph.snapshot


def test_graph_and_traversal_views_are_independent():
    source = _resolve(_extraction(replace(A, metadata={"tags": [{"labels": ["α"]}]}))).snapshot
    before = to_record(source)
    graph = Graph(source)
    for snapshot in (source, graph.snapshot):
        snapshot.extraction.documents[0].metadata["tags"][0]["labels"].clear()
        snapshot.extraction.documents[0].content = ""
        snapshot.membership.clear()
    (fact,) = graph.facts
    view = graph.to_networkx()
    view.nodes["A"]["metadata"]["tags"].clear()
    view.edges[fact.subject, fact.object]["relations"][0]["source"] = "changed"
    view.remove_node(fact.object)
    assert to_record(graph.snapshot) == before
    assert graph.to_networkx().edges[fact.subject, fact.object]["relations"][0]["source"] == "A"
    with pytest.raises(ValueError, match="Membership"):
        Graph(replace(graph.snapshot, membership={}))
    with pytest.raises(TypeError, match="Snapshot"):
        Graph(graph.snapshot.extraction)


def test_injected_store_isolated_even_on_write_failure():
    class Store:
        def save(self, snapshot, *, overwrite=False):
            if overwrite:
                snapshot.membership.clear()
                snapshot.extraction.documents[0].metadata["tags"].clear()
                raise OSError("disk full")
            self.saved = snapshot

        def load(self):
            return self.saved

    store = Store()
    graph = _resolve(_extraction(replace(A, metadata={"tags": ["α"]})))
    before = to_record(graph.snapshot)
    graph.save(store)
    loaded = Graph.load(store)
    store.saved.extraction.documents[0].metadata.clear()
    assert to_record(loaded.snapshot) == before
    with pytest.raises(OSError, match="disk full"):
        graph.save(store, overwrite=True)
    assert to_record(graph.snapshot) == before
    store.saved.membership.clear()
    with pytest.raises(ValueError, match="Membership"):
        Graph.load(store)


@pytest.mark.parametrize(
    "change",
    [
        {"content": A.content + " "},
        {"source": "https://example.org/a"},
        {"language": "en-GB"},
        {"metadata": {"url": "https://example.org/a"}},
        {"metadata": {"url": "https://example.org/A", "score": 1}},
    ],
)
def test_document_conflict_leaves_old_graph_intact(change):
    original = replace(A, source="https://example.org/A", metadata={"url": "https://example.org/A"})
    graph = _resolve(_extraction(original))
    before = to_record(graph.snapshot)
    with pytest.raises(ValueError, match="document 'A'"):
        _append(graph, B, replace(original, **change))
    assert to_record(graph.snapshot) == before


def test_replay_requires_the_same_complete_upstream_records():
    first = _extraction(A)
    person, company = first.mentions
    for changed in (
        replace(first, mentions=(replace(person, external_id="new"), company)),
        replace(first, candidates=()),
        replace(first, mentions=(), candidates=(), chunks=()),
    ):
        with pytest.raises(ValueError, match="extraction records for document 'A'"):
            combine_extractions(_extraction(B, A), changed)


def test_replay_preserves_operational_metadata_and_canonical_order():
    first = replace(A, metadata={"timestamp": 1})
    replay = replace(A, metadata={"timestamp": 2})
    expected = _extraction(first, B, C, D)
    union = combine_extractions(_extraction(D, first), _extraction(C, replay, B))
    assert to_record(union) == to_record(expected)


@pytest.mark.parametrize("old,new", [(None, None), (None, "v1"), ("v1", None), ("v1", "v2")])
def test_preparation_must_be_known_and_match(old, new):
    with pytest.raises(ValueError, match="preparation fingerprint"):
        combine_extractions(
            replace(_extraction(A), fingerprint=old), replace(_extraction(B), fingerprint=new)
        )


def test_review_survives_reload_full_resolution_and_multiple_appends(tmp_path):
    initial = _resolve(_extraction(A))
    before = to_record(initial.snapshot)
    (job,) = initial.facts
    reviewer = Entity("reviewer", "Zoë", "PERSON")
    isolated = Entity("extra", "Additional", "ORG")
    review = replace(job, evidence=(Evidence("A"), Evidence("editor"), Evidence("editor")))
    second = replace(job, evidence=(Evidence("editor"), Evidence("auditor")))
    other = Fact(reviewer.id, "knows", job.subject, (Evidence("interview"),))
    facts = (review, second, other)
    added = initial.add_facts(iter(facts), entities=iter((reviewer, isolated)))
    assert to_record(initial.snapshot) == before
    assert added.snapshot == added.add_facts(reversed(facts), entities=(reviewer,)).snapshot
    assert (
        added.snapshot == initial.add_facts(reversed(facts), entities=(isolated, reviewer)).snapshot
    )
    path = tmp_path / "reviewed.json"
    added.save(path)
    loaded = Graph.load(path)
    assert to_record(loaded.snapshot) == to_record(added.snapshot)
    result = _append(_append(loaded, B), C, D)
    assert to_record(loaded.snapshot) == to_record(added.snapshot)
    full = _resolve(_extraction(A, B, C, D))
    assert result.snapshot == full.add_facts(facts, entities=(reviewer, isolated)).snapshot
    assert other in result.facts and isolated in result.entities
    reviewed = next(f for f in result.facts if f.subject == job.subject)
    assert {e.source for e in reviewed.evidence if e.chunk_id} == {"A", "D"}
    assert {e.source for e in reviewed.evidence if not e.chunk_id} == {"A", "editor", "auditor"}
    assert len(reviewed.evidence) == 5


def test_manual_inputs_require_consistent_endpoints_and_manual_sources():
    graph = _resolve(_extraction(A))
    before = to_record(graph.snapshot)
    (job,) = graph.facts
    review = replace(job, evidence=(Evidence("editor"),))
    for fact, message in (
        (replace(review, subject="unknown"), "endpoint"),
        (replace(review, object="unknown"), "endpoint"),
        (replace(review, evidence=()), "source"),
        (replace(review, evidence=(Evidence(" "),)), "source"),
        (replace(review, evidence=(Evidence("editor", start=1),)), "offsets"),
        (job, "manual"),
    ):
        with pytest.raises(ValueError, match=message):
            graph.add_facts([review, fact])
    supplied = Entity("reviewer", "Zoë", "PERSON")
    for entities in (
        [replace(graph.entities[0], type="changed")],
        [supplied, replace(supplied, aliases=("Z",))],
    ):
        with pytest.raises(ValueError, match="Conflicting entity"):
            graph.add_facts([review], entities=entities)
    assert to_record(graph.snapshot) == before


def test_restore_rejects_lost_or_reassigned_reviewed_endpoint():
    initial = _resolve(_extraction(A))
    (job,) = initial.facts
    previous = initial.add_facts([replace(job, evidence=(Evidence("review"),))])
    before = to_record(previous.snapshot)
    union = _extraction(A, B)
    membership = exact(union.mentions)
    for m in union.mentions:
        if m.name == "Alice":
            membership[m.id] = "renamed"
    for reuse in (False, True):
        if reuse:
            for m in union.mentions:
                if m.name == "Bob":
                    membership[m.id] = job.subject
        rebuilt = Graph(assemble(union, membership))
        with pytest.raises(ValueError, match="reviewed endpoint"):
            restore_manual(previous, rebuilt)
    assert to_record(previous.snapshot) == before


def test_restore_rejects_merging_an_old_group_into_a_reviewed_endpoint():
    union = _extraction(A, B)
    initial = _resolve(union)
    alice = next(e.id for e in initial.entities if e.name == "Alice")
    acme = next(e.id for e in initial.entities if e.name == "Acme")
    previous = initial.add_facts([Fact(alice, "founded", acme, (Evidence("review"),))])
    mapping = exact(union.mentions)
    bob = next(m for m in union.mentions if m.name == "Bob")
    mapping[bob.id] = alice
    with pytest.raises(ValueError, match="reviewed endpoint"):
        restore_manual(previous, Graph(assemble(union, mapping)))


def test_matching_names_do_not_authorize_reusing_a_manual_id():
    initial = _resolve(_extraction(A))
    rebuilt = _resolve(_extraction(A, B))
    bob = next(e for e in rebuilt.entities if e.name == "Bob")
    review = Fact(bob.id, "knows", initial.facts[0].subject, (Evidence("editor"),))
    previous = initial.add_facts([review], entities=[bob])
    with pytest.raises(ValueError, match="manual entity ID"):
        restore_manual(previous, rebuilt)


def test_sqlite_append(tmp_path):
    path = tmp_path / "graph.db"
    graph = _resolve(_extraction(A))
    (job,) = graph.facts
    reviewed = graph.add_facts([replace(job, evidence=(Evidence("review"),))])
    reviewed.save(SQLiteStore(path))
    loaded = Graph.load(SQLiteStore(path))
    expanded = _append(loaded, B, C, D)
    assert to_record(Graph.load(SQLiteStore(path)).snapshot) == to_record(reviewed.snapshot)
    expanded.save(SQLiteStore(path), overwrite=True)
    assert to_record(Graph.load(SQLiteStore(path)).snapshot) == to_record(expanded.snapshot)
    assert to_record(loaded.snapshot) == to_record(reviewed.snapshot)


def test_manual_document_entity_is_distinct_from_a_source_node(tmp_path):
    graph = _resolve(_extraction(A))
    manual = Entity("review:handbook", "Handbook", "Document")
    reviewed = graph.add_facts(
        [Fact(graph.facts[0].subject, "authored", manual.id, (Evidence("review"),))],
        entities=[manual],
    )
    for store in (tmp_path / "review.json", SQLiteStore(tmp_path / "review.db")):
        reviewed.save(store)
        updated = _append(Graph.load(store), B)
        assert manual in updated.entities
        assert updated.to_networkx().has_edge(graph.facts[0].subject, manual.id)
        assert not updated.to_networkx().has_edge(manual.id, A.doc_id)
    assert graph.snapshot == _resolve(_extraction(A)).snapshot
