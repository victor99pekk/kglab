"""In-memory (NetworkX-backed) graph store."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from typing import Any, cast

import networkx as nx

from kglab._shared.records import Snapshot, from_record
from kglab.kg_export.graph_store._base import GraphStore
from kglab.kg_export.snapshot import to_networkx


def _embedded_snapshot(graph: Any) -> Snapshot | None:
    """Recover a Baseline snapshot only from its matching traversal projection."""
    if not isinstance(graph, nx.DiGraph) or "snapshot" not in graph.graph:
        return None
    snapshot = cast(Snapshot, from_record(Snapshot, graph.graph["snapshot"]))
    _check_view(graph, snapshot)
    return snapshot


def _check_view(graph: nx.DiGraph, snapshot: Snapshot) -> None:
    expected = to_networkx(snapshot)
    # nx.node_link_graph uses id as the node key and drops the attribute.
    if graph.adj != expected.adj or any(
        {"id": key, **attrs} != expected.nodes[key] for key, attrs in graph.nodes(data=True)
    ):
        raise ValueError("Graph disagrees with its snapshot. Rebuild from source")


class NetworkXGraphStore(GraphStore):
    """``GraphStore`` backed by an in-memory ``nx.DiGraph``.

    Also accepts any object that mirrors the small ``nx.DiGraph`` read API
    (``number_of_nodes``, ``nodes(data=...)``, ``edges(data=...)``,
    ``successors``, ...) — e.g. ``SQLiteGraph``.
    """

    def __init__(
        self,
        graph: Any | None = None,
        *,
        loader: Callable[[], Any] | None = None,
    ) -> None:
        self._snapshot = replace(graph) if isinstance(graph, Snapshot) else None
        self._graph = to_networkx(self._snapshot) if self._snapshot is not None else graph
        self._loader = loader

    @property
    def graph(self) -> Any:
        """The underlying graph object (lazily loaded via ``loader``)."""
        if self._graph is None and self._loader is not None:
            self._graph = self._loader()
        return self._graph

    @property
    def snapshot(self) -> Snapshot | None:
        """Return independent records when a complete snapshot is available."""
        graph = self.graph
        if self._snapshot is None:
            return _embedded_snapshot(graph)
        _check_view(graph, self._snapshot)
        return replace(self._snapshot)

    def load(self) -> Snapshot:
        snapshot = self.snapshot
        if snapshot is None:
            raise ValueError("Legacy graph migration requires the original extraction records")
        return snapshot

    # ── GraphStore ──────────────────────────────────────────────

    def number_of_nodes(self) -> int:
        return int(self.graph.number_of_nodes())

    def number_of_edges(self) -> int:
        return int(self.graph.number_of_edges())

    def nodes(self, data: bool = False):
        return self.graph.nodes(data=data)

    def edges(self, data: bool = False):
        return self.graph.edges(data=data)

    def has_node(self, node: str) -> bool:
        return node in self.graph

    def get_node(self, node: str) -> dict[str, Any] | None:
        if node not in self.graph:
            return None
        return dict(self.graph.nodes[node])

    def has_edge(self, u: str, v: str) -> bool:
        return bool(self.graph.has_edge(u, v))

    def get_edge(self, u: str, v: str) -> dict[str, Any] | None:
        if not self.graph.has_edge(u, v):
            return None
        return dict(self.graph.edges[u, v])

    def successors(self, node: str):
        return self.graph.successors(node)

    def predecessors(self, node: str):
        return self.graph.predecessors(node)

    def in_degree(self, node: str) -> int:
        return int(self.graph.in_degree(node))

    def out_degree(self, node: str) -> int:
        return int(self.graph.out_degree(node))

    def to_networkx(self) -> Any:
        return self.graph

    def close(self) -> None:
        """Nothing to release for an in-memory graph."""


__all__ = ["NetworkXGraphStore"]
