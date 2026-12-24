#!/usr/bin/env python3
"""Print the example responses shown in docs/GRAPH_ALGORITHMS.md.

    python3 scripts/demo/graph_examples.py

Puts invented people and topics into a temporary graph through the API's own
routes, calls three of them and passes each real response through ``jq``.
Nothing is read from or written to ``data/``, no service is contacted and no
background job runs.
"""
from __future__ import annotations

import os
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

TECHNIQUES = ["4-bit quantization"]
CONCEPTS = ["quantization", "retrieval"]
EXPERTS = ["Alex Rivera", "Jordan Taylor", "Sam Okafor", "Riley Chen", "Casey Morgan"]
EDGES = [
    ("Alex Rivera", "expert_in", "quantization"),
    ("Alex Rivera", "expert_in", "4-bit quantization"),
    ("Jordan Taylor", "expert_in", "quantization"),
    ("Jordan Taylor", "contradicts", "Alex Rivera"),  # carries a topic, as discovery records
    ("Sam Okafor", "agrees_with", "Jordan Taylor"),
    ("Riley Chen", "expert_in", "retrieval"),
    ("Casey Morgan", "expert_in", "retrieval"),
    ("Riley Chen", "agrees_with", "Casey Morgan"),
]
EXAMPLES = [
    ("/api/graph/experts-for?topic=quantization",
     "{topic, rankings: [.rankings[] | {expert_name, score, edge_count}]}"),
    ("/api/graph/communities",
     "{num_communities, total_nodes, communities: ([.communities[] | [.[].name] | sort] | sort)}"),
    ("/api/graph/contradictions?topic=quantization",
     "{count, contradictions: [.contradictions[] | "
     "{explanation, edge_a: .edge_a.edge_type, edge_b: .edge_b.edge_type}]}"),
]


def main() -> None:
    with tempfile.TemporaryDirectory(prefix="nf-graph-examples-") as work:
        os.environ.update(DATA_DIR=work, LOG_DIR=f"{work}/logs", GRAPH_DATA_DIR=f"{work}/graph")
        os.environ.pop("NEURALFORGE_API_KEY", None)

        from fastapi.testclient import TestClient

        from forge.api import main as app_module  # reads the settings above

        app_module.graph_store = app_module.GraphStore()
        app_module.graph_engine = app_module.GraphEngine(app_module.graph_store)
        app_module.graph_engine.load()
        client = TestClient(app_module.app, base_url="http://localhost")  # no startup tasks

        ids = {}
        for node_type, names in (("technique", TECHNIQUES), ("concept", CONCEPTS), ("expert", EXPERTS)):
            for name in names:
                reply = client.post("/api/graph/nodes", json={"name": name, "node_type": node_type})
                reply.raise_for_status()
                ids[name] = reply.json()["id"]
        for source, edge_type, target in EDGES:
            client.post("/api/graph/edges", json={
                "source_id": ids[source], "target_id": ids[target], "edge_type": edge_type,
                "metadata": {"topic": "quantization"} if edge_type == "contradicts" else None,
            }).raise_for_status()

        for path, jq_filter in EXAMPLES:
            reply = client.get(path)
            reply.raise_for_status()
            shown = subprocess.run(["jq", jq_filter], input=reply.text, check=True,
                                   capture_output=True, text=True, timeout=30).stdout
            print(f'curl -s "http://localhost:8090{path}" | jq \'{jq_filter}\'\n{shown}')


if __name__ == "__main__":
    main()
