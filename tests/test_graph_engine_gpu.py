"""The cuGraph code path, run against stand-ins that keep cuGraph's rules.

The real library needs a GPU. These check what the engine asks of it;
scripts/gpu_check.py checks its answers on real hardware.
"""
import os
import subprocess
import sys
from pathlib import Path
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


def _pagerank(graph):
    """Like cuGraph, this only knows the nodes that appear in the edge list."""
    scores = networkx.pagerank(networkx.DiGraph(graph.edges))
    return {"vertex": _Column(scores), "pagerank": _Column(scores.values())}


@pytest.fixture
def gpu(monkeypatch, tmp_path):
    """Alice -> Graphs -> Bob, a separate pair, and a node with no edges."""
    monkeypatch.setattr(engine_module, "HAS_CUGRAPH", True)
    monkeypatch.setattr(engine_module, "cudf",
                        SimpleNamespace(DataFrame=pd.DataFrame), raising=False)
    monkeypatch.setattr(engine_module, "cugraph",
                        SimpleNamespace(Graph=_Graph, louvain=_louvain, pagerank=_pagerank,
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


def _expected_pagerank(store):
    """networkx over every node and current edge, including the unlinked ones."""
    edges = store.current_edges()
    graph = networkx.DiGraph(list(zip(edges["source_id"], edges["target_id"])))
    graph.add_nodes_from(store.nodes_df["id"])
    return networkx.pagerank(graph)


def test_pagerank_scores_nodes_without_edges(gpu):
    engine, _ = gpu
    engine.store.add_node("also alone", NodeType.concept)

    scores = engine.pagerank()

    assert scores == pytest.approx(_expected_pagerank(engine.store), abs=1e-4)
    assert sum(scores.values()) == pytest.approx(1.0)


def test_pagerank_of_a_graph_without_edges_is_uniform(gpu, tmp_path):
    store = GraphStore(data_dir=str(tmp_path / "bare"))
    ids = [store.add_node(name, NodeType.concept).id for name in ("a", "b", "c", "d")]
    engine = engine_module.GraphEngine(store, reload_interval=3600)
    engine.load()

    assert engine.pagerank() == pytest.approx(dict.fromkeys(ids, 0.25))


def test_a_graph_without_edges_gives_every_node_its_own_community(gpu, tmp_path):
    store = GraphStore(data_dir=str(tmp_path / "bare"))
    ids = [store.add_node(name, NodeType.concept).id for name in ("a", "b", "c")]
    engine = engine_module.GraphEngine(store, reload_interval=3600)
    engine.load()

    communities = engine.find_communities()

    assert set(communities) == set(ids)
    assert len(set(communities.values())) == 3


# ---------------------------------------------------------------------------
# Which backend is chosen
# ---------------------------------------------------------------------------

_REPO = Path(__file__).resolve().parent.parent

_STAND_IN = """
class Column(list):
    def to_pandas(self): return self
class Graph:
    def __init__(self, directed=False): pass
    def from_cudf_edgelist(self, frame, source, destination):
        self.names = [*frame[source], *frame[destination]]
def pagerank(graph):
    {body}
louvain = pagerank
"""

_PROGRAM = """
import sys, tempfile
from forge.graph import engine
from forge.graph.models import EdgeType, NodeType
from forge.graph.store import GraphStore
print(engine.HAS_CUGRAPH)
store = GraphStore(data_dir=tempfile.mkdtemp(dir=sys.argv[1]))
a, b = (store.add_node(name, NodeType.concept).id for name in "ab")
store.add_edge(a, b, EdgeType.related_to)
graph = engine.GraphEngine(store)
assert set(graph.pagerank()) == {a, b}
if not engine.HAS_CUGRAPH:
    assert len(graph.find_communities()) == 2
    assert graph.shortest_path(a, b) == [a, b]
"""


def _start_with(folder, pagerank_body: str):
    """Start a fresh interpreter that finds stand-in cudf and cugraph first."""
    (folder / "cudf.py").write_text("def DataFrame(data):\n    return data\n")
    (folder / "cugraph.py").write_text(_STAND_IN.format(body=pagerank_body))
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(folder), str(_REPO)])}
    return subprocess.run([sys.executable, "-c", _PROGRAM, str(folder)], cwd=_REPO,
                          env=env, capture_output=True, text=True, timeout=120)


def test_a_gpu_that_cannot_be_used_leaves_the_graph_on_networkx(tmp_path):
    # RAPIDS imports without a GPU and fails only when it is first used.
    done = _start_with(tmp_path, 'raise RuntimeError("cudaErrorInsufficientDriver")')

    assert done.returncode == 0, done.stderr[-800:]
    assert done.stdout.strip() == "False"
    assert "cudaErrorInsufficientDriver" in done.stderr  # says why
    assert "networkx" in done.stderr


def test_a_gpu_that_works_is_used(tmp_path):
    done = _start_with(tmp_path, 'return {"vertex": Column(graph.names), '
                                 '"pagerank": Column([0.5] * len(graph.names))}')

    assert done.returncode == 0, done.stderr[-800:]
    assert done.stdout.strip() == "True"
