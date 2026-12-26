"""Triton Inference Server HTTP client for embeddings."""
import asyncio
import logging
from pathlib import Path
from typing import Any

import httpx
from tokenizers import Tokenizer

from forge.config import (
    TRITON_URL,
    EMBED_MODEL,
    EMBED_BATCH_SIZE,
    EMBED_MAX_TOKENS,
    TOKENIZER_PATH,
)

logger = logging.getLogger(__name__)

# Shared async client — created lazily per event-loop via _get_client()
_client: httpx.AsyncClient | None = None

_TIMEOUT = httpx.Timeout(30.0, connect=5.0)


async def _get_client() -> httpx.AsyncClient:
    """Return (and lazily create) a module-level async HTTP client."""
    global _client
    if _client is None or _client.is_closed:
        _client = httpx.AsyncClient(timeout=_TIMEOUT)
    return _client


_tokenizer: Tokenizer | None = None


def _get_tokenizer() -> Tokenizer | None:
    """Load the tokenizer once. Returns *None* when the file is missing."""
    global _tokenizer
    if _tokenizer is None:
        if not Path(TOKENIZER_PATH).is_file():
            logger.error(
                "No tokenizer at %s. Run: python scripts/download_model.py",
                TOKENIZER_PATH,
            )
            return None
        tokenizer = Tokenizer.from_file(TOKENIZER_PATH)
        tokenizer.enable_truncation(max_length=EMBED_MAX_TOKENS)
        tokenizer.enable_padding(pad_id=0, pad_token="[PAD]")
        _tokenizer = tokenizer
    return _tokenizer


def _build_token_payload(tokenizer: Tokenizer, texts: list[str]) -> dict[str, Any]:
    """Build the Triton v2 request: one padded INT64 tensor per model input."""
    encoded = tokenizer.encode_batch(texts)
    shape = [len(texts), len(encoded[0].ids)]
    tensors = {
        "input_ids": [i for e in encoded for i in e.ids],
        "attention_mask": [i for e in encoded for i in e.attention_mask],
        "token_type_ids": [i for e in encoded for i in e.type_ids],
    }
    return {
        "inputs": [
            {"name": name, "shape": shape, "datatype": "INT64", "data": data}
            for name, data in tensors.items()
        ]
    }


async def infer_embedding(texts: list[str]) -> list[list[float]] | None:
    """Batch embed via Triton ``/v2/models/{model}/infer`` endpoint.

    Automatically chunks the input list into batches of
    ``EMBED_BATCH_SIZE`` to stay within Triton limits.

    Returns a list of embedding vectors (one per input text), or *None*
    if the request fails.
    """
    if not texts:
        return []

    tokenizer = _get_tokenizer()
    if tokenizer is None:
        return None

    client = await _get_client()
    url = f"{TRITON_URL}/v2/models/{EMBED_MODEL}/infer"
    all_embeddings: list[list[float]] = []

    try:
        # Process in batches
        for start in range(0, len(texts), EMBED_BATCH_SIZE):
            batch = texts[start : start + EMBED_BATCH_SIZE]
            payload = await asyncio.to_thread(_build_token_payload, tokenizer, batch)

            resp = await client.post(url, json=payload)
            resp.raise_for_status()

            data = resp.json()
            outputs = data.get("outputs", [])
            if not outputs:
                logger.error("Triton embedding response missing 'outputs': %s", data)
                return None

            # Triton returns a flat list; reshape by output shape
            raw = outputs[0].get("data", [])
            shape = outputs[0].get("shape", [])

            if len(shape) == 2:
                dim = shape[1]
                embeddings = [
                    raw[i * dim : (i + 1) * dim] for i in range(shape[0])
                ]
            elif len(shape) == 1:
                # Single-vector response (one text)
                embeddings = [raw]
            else:
                logger.error("Unexpected output shape from Triton: %s", shape)
                return None

            if len(embeddings) != len(batch):
                logger.error(
                    "Triton returned %d embeddings for %d texts", len(embeddings), len(batch)
                )
                return None

            all_embeddings.extend(embeddings)

        return all_embeddings

    except httpx.HTTPStatusError as exc:
        logger.error(
            "Triton embedding HTTP %s: %s",
            exc.response.status_code,
            exc.response.text[:200],
        )
        return None
    except httpx.TimeoutException:
        logger.error("Triton embedding request timed out")
        return None
    except Exception:
        logger.exception("Unexpected error during Triton embedding inference")
        return None


async def close_client() -> None:
    """Shut down the shared HTTP client (call at app shutdown)."""
    global _client
    if _client is not None and not _client.is_closed:
        await _client.aclose()
        _client = None
