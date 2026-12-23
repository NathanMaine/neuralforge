#!/usr/bin/env python3
"""List where the knowledge graph records disagreement.

Usage:
    python examples/find_contradictions.py
    python examples/find_contradictions.py --topic quantization

Requires a running NeuralForge API. Set NEURALFORGE_API_KEY if the server uses one.
"""
import argparse
import os
import sys

import httpx

API = "http://localhost:8090"
KEY = os.environ.get("NEURALFORGE_API_KEY", "")
HEADERS = {"X-API-Key": KEY} if KEY else {}


def get(path: str, **params) -> dict:
    resp = httpx.get(f"{API}{path}", params=params, headers=HEADERS, timeout=60)
    resp.raise_for_status()
    return resp.json()


def describe(edge: dict) -> str:
    source = get(f"/api/graph/nodes/{edge['source_id']}")
    target = get(f"/api/graph/nodes/{edge['target_id']}")
    name = lambda node: node.get("node", node)["name"]
    return f"{name(source)} --[{edge['edge_type']}]--> {name(target)}"


def main():
    global API
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--topic", "-t", help="Filter by topic")
    parser.add_argument("--api", default=API, help="NeuralForge API URL")
    args = parser.parse_args()
    API = args.api

    try:
        params = {"topic": args.topic} if args.topic else {}
        found = get("/api/graph/contradictions", **params)["contradictions"]
        if not found:
            print("No contradictions recorded.")
        for number, item in enumerate(found, 1):
            print(f"{number}. {item['explanation']}")
            print(f"   {describe(item['edge_a'])}")
            print(f"   {describe(item['edge_b'])}")
    except httpx.ConnectError:
        print(f"Error: cannot connect to NeuralForge at {API}", file=sys.stderr)
        sys.exit(1)
    except httpx.HTTPStatusError as e:
        print(f"Error: {e.response.status_code} {e.response.text}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
