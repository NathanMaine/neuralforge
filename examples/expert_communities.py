#!/usr/bin/env python3
"""Show clusters of connected experts and concepts.

Usage:
    python examples/expert_communities.py
    python examples/expert_communities.py --min-size 2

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


def main():
    global API
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--min-size", type=int, default=1, help="Smallest community to show")
    parser.add_argument("--api", default=API, help="NeuralForge API URL")
    args = parser.parse_args()
    API = args.api

    try:
        groups = get("/api/graph/communities")["communities"]
        if not groups:
            print("No communities yet. Ingest a few experts first.")
        for community_id, members in sorted(groups.items(), key=lambda g: -len(g[1])):
            if len(members) < args.min_size:
                continue
            print(f"Community {community_id} ({len(members)} members):")
            for member in sorted(members, key=lambda m: m["name"]):
                print(f"  - {member['name']} ({member['node_type']})")
    except httpx.ConnectError:
        print(f"Error: cannot connect to NeuralForge at {API}", file=sys.stderr)
        sys.exit(1)
    except httpx.HTTPStatusError as e:
        print(f"Error: {e.response.status_code} {e.response.text}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
