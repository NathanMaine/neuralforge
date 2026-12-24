#!/usr/bin/env python3
"""Ask the knowledge base a question.

With --expert, show that expert's matching passages instead of a model answer.

Usage:
    python examples/query_experts.py --query "What is LoRA and why does it work?"
    python examples/query_experts.py --query "Quantizing 70B models" --expert "Tim Dettmers"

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
    parser.add_argument("--query", "-q", required=True, help="Your question")
    parser.add_argument("--expert", "-e", help="Search one expert's material")
    parser.add_argument("--api", default=API, help="NeuralForge API URL")
    args = parser.parse_args()
    API = args.api

    try:
        if args.expert:
            for hit in get("/api/search", q=args.query, expert=args.expert)["results"]:
                print(f"[{hit['expert']}] {hit['title']} (score {hit['score']:.3f})")
                print(f"  {hit['text'][:300]}")
            return
        resp = httpx.post(
            f"{API}/v1/chat/completions",
            json={"messages": [{"role": "user", "content": args.query}]},
            headers=HEADERS,
            timeout=120,
        )
        resp.raise_for_status()
        result = resp.json()
        print(result["choices"][0]["message"]["content"])
        experts = result.get("neuralforge_provenance", {}).get("experts_referenced", [])
        if experts:
            print(f"\nExperts referenced: {', '.join(experts)}")
    except httpx.ConnectError:
        print(f"Error: cannot connect to NeuralForge at {API}", file=sys.stderr)
        sys.exit(1)
    except httpx.HTTPStatusError as e:
        print(f"Error: {e.response.status_code} {e.response.text}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
