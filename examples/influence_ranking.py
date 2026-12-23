#!/usr/bin/env python3
"""Rank experts on a topic by their graph connections.

Usage:
    python examples/influence_ranking.py --topic quantization
    python examples/influence_ranking.py --topic LoRA --global-rank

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
    parser.add_argument("--topic", "-t", required=True, help="Topic to rank experts on")
    parser.add_argument("--top", type=int, default=10, help="Number of results")
    parser.add_argument("--global-rank", action="store_true", help="Also show PageRank")
    parser.add_argument("--api", default=API, help="NeuralForge API URL")
    args = parser.parse_args()
    API = args.api

    try:
        rankings = get("/api/graph/experts-for", topic=args.topic)["rankings"][:args.top]
        if not rankings:
            print(f"No experts are connected to: {args.topic}")
        for place, entry in enumerate(rankings, 1):
            print(f"{place:<4} {entry['expert_name']:<30} {entry['score']:.4f} ({entry['edge_count']} edges)")
        if args.global_rank:
            print("\nPageRank across the whole graph:")
            for entry in get("/api/graph/pagerank")["pagerank"][:args.top]:
                print(f"  {entry['name']:<40} {entry['score']:.6f}")
    except httpx.ConnectError:
        print(f"Error: cannot connect to NeuralForge at {API}", file=sys.stderr)
        sys.exit(1)
    except httpx.HTTPStatusError as e:
        print(f"Error: {e.response.status_code} {e.response.text}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
