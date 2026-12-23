#!/usr/bin/env python3
"""Fetch a blog's articles into the knowledge base.

Usage:
    python examples/ingest_blog.py --url https://timdettmers.com --expert "Tim Dettmers"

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
    parser.add_argument("--url", required=True, help="Blog URL (public http or https)")
    parser.add_argument("--expert", required=True, help="Expert to credit")
    parser.add_argument("--max-articles", type=int, default=50)
    parser.add_argument("--api", default=API, help="NeuralForge API URL")
    args = parser.parse_args()
    API = args.api

    try:
        resp = httpx.post(
            f"{API}/api/ingest/blog",
            json={"url": args.url, "name": args.expert, "creator": args.expert,
                  "max_articles": args.max_articles},
            headers=HEADERS,
            timeout=900,  # the call returns when the scrape has finished
        )
        resp.raise_for_status()
        result = resp.json()
        print(f"Stored {result['ingested']} chunks from {result['extracted']} of "
              f"{result['discovered']} articles; {result['failed']} failed.")
    except httpx.ConnectError:
        print(f"Error: cannot connect to NeuralForge at {API}", file=sys.stderr)
        sys.exit(1)
    except httpx.HTTPStatusError as e:
        print(f"Error: {e.response.status_code} {e.response.text}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
