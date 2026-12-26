"""Exercise typed boundaries without installing any optional service or model."""

import json
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from kglab import Document, Pipeline, datasets
from kglab._shared.stage_config import ExportConfig
from kglab.pipelines.streaming import StreamingPipeline
from kglab.preprocess.chunk.semantic import SemanticChunker
from kglab.preprocess.dedup.semantic import SemanticDeduplicator
from ml.training_utils import load_graph_entities


def test_streaming_accepts_pipeline_arguments_and_closes_the_session(tmp_path):
    class Stream(StreamingPipeline):
        def preprocess(self):
            assert self.input_paths == [tmp_path / "input"]
            return [Document("Alice founded Acme.", doc_id="A")]

        def build_kg_streaming(self, chunks, builder):
            assert chunks[0].doc_id == "A"

    stream = Stream()
    stream._connect = Mock()
    stream._disconnect = Mock()
    stream._builder = Mock(stats={"nodes_written": 1, "edges_written": 0})
    stream._session = Mock()
    stream._session.run.side_effect = lambda q: (
        [{"props": {"id": "A", "name": "Alice"}}] if "MATCH (n)" in q else []
    )
    out = tmp_path / "output"
    result = stream.execute(
        [tmp_path / "input"],
        out,
        export_config=ExportConfig(formats=["json", "graphml"]),
        cache=True,
        force=True,
    )
    assert result["neo4j_stats"]["nodes_written"] == 1
    assert (out / "knowledge_graph.graphml").is_file()
    assert json.loads((out / "knowledge_graph.json").read_text())["graph"]["nodes"][0]["id"] == "A"
    assert stream.input_paths == []
    stream._builder.clear_database.assert_not_called()
    stream._disconnect.assert_called_once()
    stream._session.run.side_effect = RuntimeError("offline")
    with pytest.raises(RuntimeError, match="offline"):
        stream.execute([tmp_path / "input"], tmp_path / "failed")
    assert stream._disconnect.call_count == 2


@pytest.mark.parametrize("stage", [SemanticChunker, SemanticDeduplicator])
def test_optional_encoder_is_lazy_and_reused(stage, monkeypatch):
    factory = Mock()
    factory.return_value.encode.return_value = [[1.0], [0.0]]
    monkeypatch.setitem(
        sys.modules, "sentence_transformers", SimpleNamespace(SentenceTransformer=factory)
    )
    method = stage(model_name="demo")
    factory.assert_not_called()
    for _ in range(2):
        assert method._encode(["a", "b"]) == [[1.0], [0.0]]
    factory.assert_called_once_with("demo")


def test_training_loaders_share_snapshot_and_legacy_entity_semantics(tmp_path):
    graph = Pipeline.local().build(datasets.tiny().documents)
    path = tmp_path / "graph.json"
    graph.save(path)
    expected = {e.id for e in graph.entities}
    assert {row["id"] for row in load_graph_entities(path)} == expected
    rows = [data for _, data in graph.to_networkx().nodes(data=True)]
    for payload in ({"entities": rows}, {"graph": {"nodes": rows}}):
        path.write_text(json.dumps(payload))
        assert {row["id"] for row in load_graph_entities(path)} == expected
    path.write_text('{"entities": ["broken"]}')
    with pytest.raises(ValueError, match="entity objects"):
        load_graph_entities(path)
