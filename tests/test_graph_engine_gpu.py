"""The cuGraph code path, run against stand-ins that keep cuGraph's rules.

The real library needs a GPU. These check what the engine asks of it;
scripts/gpu_check.py checks its answers on real hardware.
"""
from types import SimpleNamespace

import networkx
import pandas as pd
import pytest

from forge.graph import engine as engine_module
from forge.graph.models import EdgeType, NodeType
from forge.graph.store import GraphStore


class _Column(list):
    def to_pandas(self):
        return pd.Series(list(self))


class _Graph:
    def __init__(self, directed=False):
        self.directed = directed
        self.edges = []

    def from_cudf_edgelist(self, frame, source, destination):
        self.edges = list(zip(frame[source], frame[destination]))


def _louvain(graph):
    if graph.directed:
        raise ValueError("input graph must be undirected")
    groups = list(networkx.connected_components(networkx.Graph(graph.edges)))
    vertices = [node for group in groups for node in group]
    partitions = [number for number, group in enumerate(groups) for _ in group]
    return {"vertex": _Column(vertices), "partition": _Column(partitions)}, 0.0


@pytest.fixture
def gpu(monkeypatch, tmp_path):
    """Alice -> Graphs -> Bob, a separate pair, and a node with no edges."""
    monkeypatch.setattr(engine_module, "HAS_CUGRAPH", True)
    monkeypatch.setattr(engine_module, "cudf",
                        SimpleNamespace(DataFrame=pd.DataFrame), raising=False)
    monkeypatch.setattr(engine_module, "cugraph",
                        SimpleNamespace(Graph=_Graph, louvain=_louvain,
                                        shortest_path=lambda graph, source: None),
                        raising=False)
    store = GraphStore(data_dir=str(tmp_path))
    ids = {
        name: store.add_node(name, NodeType.concept).id
        for name in ("alice", "graphs", "bob", "carol", "dave", "alone")
    }
    store.add_edge(ids["alice"], ids["graphs"], EdgeType.expert_in)
    store.add_edge(ids["graphs"], ids["bob"], EdgeType.expert_in)
    store.add_edge(ids["carol"], ids["dave"], EdgeType.expert_in)
    engine = engine_module.GraphEngine(store, reload_interval=3600)
    engine.load()
    return engine, ids


def test_shortest_path_returns_every_step(gpu):
    engine, ids = gpu

    assert engine.shortest_path(ids["alice"], ids["bob"]) == [
        ids["alice"], ids["graphs"], ids["bob"]]


def test_shortest_path_follows_edge_direction(gpu):
    engine, ids = gpu

    assert engine.shortest_path(ids["bob"], ids["alice"]) == []
    assert engine.shortest_path(ids["alice"], ids["dave"]) == []


def test_every_node_gets_a_community(gpu):
    engine, ids = gpu

    communities = engine.find_communities()

    groups = {}
    for node_id, community in communities.items():
        groups.setdefault(community, set()).add(node_id)
    assert sorted(groups.values(), key=len) == [
        {ids["alone"]},
        {ids["carol"], ids["dave"]},
        {ids["alice"], ids["graphs"], ids["bob"]},
    ]


def test_a_point_in_time_view_applies_to_paths(gpu):
    engine, ids = gpu
    old_edge = engine.store.add_edge(ids["alice"], ids["dave"], EdgeType.expert_in)
    engine.store.update_edge(old_edge.id, valid_from="2000-01-01T00:00:00")

    engine.get_graph_as_of("2001-01-01T00:00:00")

    assert engine.shortest_path(ids["alice"], ids["dave"]) == [ids["alice"], ids["dave"]]
    assert engine.shortest_path(ids["alice"], ids["bob"]) == []
