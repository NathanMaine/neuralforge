"""scripts/gpu_check.py must pass a correct backend and fail a wrong one."""
from types import SimpleNamespace

import networkx
import pandas as pd
import pytest

from forge.graph import engine as engine_module
from scripts import gpu_check
from tests.test_graph_engine_gpu import _Column, _Graph


def _pagerank(graph):
    scores = networkx.pagerank(networkx.DiGraph(graph.edges))
    return {"vertex": _Column(scores), "pagerank": _Column(scores.values())}


def _louvain(graph):
    groups = networkx.community.louvain_communities(networkx.Graph(graph.edges), seed=42)
    vertices = [node for group in groups for node in group]
    partitions = [number for number, group in enumerate(groups) for _ in group]
    return {"vertex": _Column(vertices), "partition": _Column(partitions)}, 0.0


def _backend(monkeypatch, **algorithms):
    monkeypatch.setattr(engine_module, "HAS_CUGRAPH", True)
    monkeypatch.setattr(engine_module, "cudf",
                        SimpleNamespace(DataFrame=pd.DataFrame), raising=False)
    monkeypatch.setattr(engine_module, "cugraph",
                        SimpleNamespace(Graph=_Graph, **algorithms), raising=False)


def test_a_correct_backend_passes(monkeypatch, capsys):
    _backend(monkeypatch, pagerank=_pagerank, louvain=_louvain)

    assert gpu_check.main() == 0
    assert "FAIL" not in capsys.readouterr().out


def test_a_failing_algorithm_is_reported_and_the_rest_still_run(monkeypatch, capsys):
    def broken(graph):
        raise RuntimeError("no kernel image is available")

    _backend(monkeypatch, pagerank=broken, louvain=_louvain)

    assert gpu_check.main() == 1
    output = capsys.readouterr().out
    assert "FAIL  pagerank: RuntimeError" in output
    assert "PASS  communities" in output


def test_without_cugraph_it_says_so(monkeypatch, capsys):
    monkeypatch.setattr(engine_module, "HAS_CUGRAPH", False)

    assert gpu_check.main() == 1
    assert "cannot be imported" in capsys.readouterr().out
