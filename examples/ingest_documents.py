#!/usr/bin/env python3
"""Upload a folder of documents, crediting one expert.

Usage:
    python examples/ingest_documents.py --folder ./papers --expert "Research Team"
    python examples/ingest_documents.py --folder ./reports --expert "Jane Smith" --recursive

Requires a running NeuralForge API. Set NEURALFORGE_API_KEY if the server uses one.
"""
import argparse
import os
import sys
from pathlib import Path

import httpx

API = "http://localhost:8090"
KEY = os.environ.get("NEURALFORGE_API_KEY", "")
HEADERS = {"X-API-Key": KEY} if KEY else {}


def get(path: str, **params) -> dict:
    resp = httpx.get(f"{API}{path}", params=params, headers=HEADERS, timeout=60)
    resp.raise_for_status()
    return resp.json()

SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt", ".md", ".html", ".csv"}


def upload(path: Path, expert: str) -> dict:
    with path.open("rb") as handle:
        resp = httpx.post(
            f"{API}/api/ingest/documents",
            files={"file": (path.name, handle, "application/octet-stream")},
            data={"creator": expert},
            headers=HEADERS,
            timeout=300,
        )
    resp.raise_for_status()
    return resp.json()


def main():
    global API
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--folder", required=True, help="Folder of documents")
    parser.add_argument("--expert", required=True, help="Expert to credit")
    parser.add_argument("--recursive", action="store_true", help="Include subfolders")
    parser.add_argument("--api", default=API, help="NeuralForge API URL")
    args = parser.parse_args()
    API = args.api

    try:
        folder = Path(args.folder)
        if not folder.is_dir():
            print(f"Error: {args.folder} is not a directory", file=sys.stderr)
            sys.exit(1)
        pattern = "**/*" if args.recursive else "*"
        documents = sorted(p for p in folder.glob(pattern) if p.suffix.lower() in SUPPORTED_EXTENSIONS)
        stored = failed = 0
        for path in documents:
            try:
                result = upload(path, args.expert)
                print(f"  {path.name}: {result['ingested']} chunks")
                stored += 1
            except httpx.HTTPStatusError as e:
                print(f"  {path.name}: FAILED ({e.response.status_code})")
                failed += 1
        print(f"Done: {stored} uploaded, {failed} failed")
        if failed:
            sys.exit(1)
    except httpx.ConnectError:
        print(f"Error: cannot connect to NeuralForge at {API}", file=sys.stderr)
        sys.exit(1)
    except httpx.HTTPStatusError as e:
        print(f"Error: {e.response.status_code} {e.response.text}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
