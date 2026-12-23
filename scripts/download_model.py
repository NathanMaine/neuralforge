#!/usr/bin/env python3
"""Fetch the embedding model and prepare it for Triton.

The published ONNX export returns one vector per token. This adds mean
pooling and L2 normalization to the graph, so Triton returns one
``sentence_embedding`` per text.

    pip install onnx
    python scripts/download_model.py                      # GPU repository
    python scripts/download_model.py --cpu --repo DIR     # CPU-only copy
"""
import argparse
import hashlib
import os
import re
from pathlib import Path

import httpx
import onnx

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_REPO = ROOT / "triton" / "models"

REPO_ID = "nomic-ai/nomic-embed-text-v1.5"
REVISION = "e9b6763023c676ca8431644204f50c2b100d9aab"
FILES = {
    "onnx/model.onnx": "147d5aa88c2101237358e17796cf3a227cead1ec304ec34b465bb08e9d952965",
    "tokenizer.json": "d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66",
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def fetch(name: str, target: Path) -> None:
    """Download *name* to *target* unless a verified copy is already there."""
    expected = FILES[name]
    if target.exists() and _sha256(target) == expected:
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + ".part")
    url = f"https://huggingface.co/{REPO_ID}/resolve/{REVISION}/{name}"
    print(f"Downloading {url}")
    timeout = httpx.Timeout(60.0, connect=10.0)
    with httpx.stream("GET", url, follow_redirects=True, timeout=timeout) as response:
        response.raise_for_status()
        with partial.open("wb") as out:
            for block in response.iter_bytes(1 << 20):
                out.write(block)
    if _sha256(partial) != expected:
        partial.unlink()
        raise SystemExit(f"Checksum mismatch for {name}; nothing was installed.")
    os.replace(partial, target)


def add_pooling(source: Path, target: Path) -> None:
    """Replace ``last_hidden_state`` with a pooled, normalized embedding."""
    model = onnx.load(str(source))
    graph, helper = model.graph, onnx.helper
    hidden = graph.output[0].name
    width = graph.output[0].type.tensor_type.shape.dim[-1].dim_value

    graph.initializer.extend([
        helper.make_tensor("pool_axis_last", onnx.TensorProto.INT64, [1], [2]),
        helper.make_tensor("pool_axis_tokens", onnx.TensorProto.INT64, [1], [1]),
        helper.make_tensor("pool_min", onnx.TensorProto.FLOAT, [], [1e-9]),
    ])
    graph.node.extend([
        helper.make_node("Cast", ["attention_mask"], ["pool_mask_f"], to=onnx.TensorProto.FLOAT),
        helper.make_node("Unsqueeze", ["pool_mask_f", "pool_axis_last"], ["pool_mask"]),
        helper.make_node("Mul", [hidden, "pool_mask"], ["pool_masked"]),
        helper.make_node("ReduceSum", ["pool_masked", "pool_axis_tokens"], ["pool_sum"], keepdims=0),
        helper.make_node("ReduceSum", ["pool_mask", "pool_axis_tokens"], ["pool_count"], keepdims=0),
        helper.make_node("Max", ["pool_count", "pool_min"], ["pool_safe_count"]),
        helper.make_node("Div", ["pool_sum", "pool_safe_count"], ["pool_mean"]),
        helper.make_node("LpNormalization", ["pool_mean"], ["sentence_embedding"], axis=1, p=2),
    ])
    del graph.output[:]
    graph.output.append(helper.make_tensor_value_info(
        "sentence_embedding", onnx.TensorProto.FLOAT, ["batch_size", width or None]
    ))
    onnx.save(model, str(target))


def cpu_config(config: str) -> str:
    """Return the Triton config with the GPU placement and TensorRT removed."""
    body = config.split("instance_group", 1)[0]
    batching = re.search(r"dynamic_batching \{.*?\n\}", config, re.S)
    return (
        body
        + "instance_group [\n  {\n    count: 1\n    kind: KIND_CPU\n  }\n]\n\n"
        + (batching.group(0) + "\n" if batching else "")
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--repo", type=Path, default=DEFAULT_REPO, help="Triton model repository")
    parser.add_argument("--cpu", action="store_true", help="write a CPU-only config (needs --repo)")
    args = parser.parse_args()
    repo = args.repo.resolve()
    if args.cpu and repo == DEFAULT_REPO:
        parser.error("--cpu would overwrite the GPU config; pass --repo with another directory")

    model_dir = repo / "embedding"
    fetch("tokenizer.json", model_dir / "tokenizer.json")
    raw = repo.parent / ".download" / "model.onnx"
    fetch("onnx/model.onnx", raw)
    (model_dir / "1").mkdir(parents=True, exist_ok=True)
    add_pooling(raw, model_dir / "1" / "model.onnx")

    if repo != DEFAULT_REPO:
        config = (DEFAULT_REPO / "embedding" / "config.pbtxt").read_text()
        (model_dir / "config.pbtxt").write_text(cpu_config(config) if args.cpu else config)
    print(f"Embedding model ready in {model_dir}")


if __name__ == "__main__":
    main()
