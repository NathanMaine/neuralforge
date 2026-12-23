#!/usr/bin/env python3
"""Compare the cuGraph graph answers with networkx on this machine's GPU.

Run inside the API container:
    docker compose exec neuralforge python scripts/gpu_check.py
It builds a temporary graph; the knowledge base is not touched. Exits 1 if any
answer differs or cuGraph is not available.
"""
import sys
import tempfile
from pathlib import Path

import networkx as nx

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from forge.graph import engine as engine_module  # noqa: E402
from forge.graph.models import EdgeType, NodeType  # noqa: E402
from forge.graph.store import GraphStore  # noqa: E402


def _groups(communities: dict) -> set:
    groups: dict = {}
    for node_id, community in communities.items():
        groups.setdefault(community, set()).add(node_id)
    return {frozenset(members) for members in groups.values()}


def _example(store: GraphStore):
    """Two tightly linked groups of four, joined by one edge, and a node with none."""
    ids = [store.add_node(f"n{i}", NodeType.concept).id for i in range(8)]
    links = [(a, b) for group in (ids[:4], ids[4:])
             for i, a in enumerate(group) for b in group[i + 1:]]
    links.append((ids[3], ids[4]))
    for source, target in links:
        store.add_edge(source, target, EdgeType.related_to)
    ids.append(store.add_node("unlinked", NodeType.concept).id)
    reference = nx.DiGraph(links)
    reference.add_nodes_from(ids)
    return ids, reference


def main() -> int:
    if not engine_module.HAS_CUGRAPH:
        print("FAIL  cuGraph cannot be imported here, so the GPU path cannot be checked")
        return 1

    with tempfile.TemporaryDirectory() as folder:
        store = GraphStore(data_dir=folder)
        ids, reference = _example(store)
        engine = engine_module.GraphEngine(store)

        def pagerank():
            want = nx.pagerank(reference)
            got = engine.pagerank()
            assert set(got) == set(want), "different nodes scored"
            worst = max(abs(got[node] - want[node]) for node in want)
            assert worst < 0.01, f"scores differ by up to {worst:.4f}"
            return f"scores within {worst:.5f} of networkx"

        def communities():
            want = {frozenset(ids[:4]), frozenset(ids[4:8]), frozenset(ids[8:])}
            got = _groups(engine.find_communities())
            assert got == want, f"expected two groups of four and one alone, got sizes {sorted(map(len, got))}"
            return "the two groups were found"

        def shortest_path():
            want = nx.shortest_path(reference, ids[0], ids[7])
            got = engine.shortest_path(ids[0], ids[7])
            assert len(got) == len(want) and got[0] == ids[0] and got[-1] == ids[7], got
            return f"{len(got) - 1} steps"

        failed = 0
        for label, action in (("load", lambda: engine.load() or "graph built on the GPU"),
                              ("pagerank", pagerank),
                              ("communities", communities),
                              ("shortest path", shortest_path)):
            try:
                detail = action()
            except Exception as exc:  # report each algorithm on its own
                failed += 1
                print(f"FAIL  {label}: {type(exc).__name__}: {exc}")
            else:
                print(f"PASS  {label}: {detail}")

    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
