"""Batch upserter -- embeds chunks via Triton and upserts to Qdrant.

Uses :func:`forge.core.embeddings.get_embeddings_batch` for efficient
batched embedding instead of one-at-a-time calls.
"""
import asyncio
import json
import logging
import uuid
from typing import Optional
from weakref import WeakValueDictionary

from forge.cleanup.record import fingerprint
from forge.core import embeddings, qdrant_client
from forge.core.sync import DataSync
from forge.core.utils import now_iso

logger = logging.getLogger(__name__)

# These are stored with every chunk, and a title can come from inside a file.
MAX_NAME_CHARS = 300
MAX_SOURCE_CHARS = 2000  # room for a long URL
MAX_LABEL_CHARS = 100  # embedded with every passage, so it must stay short


# One lock for each document being changed, dropped once nobody holds it.
_changing: WeakValueDictionary[tuple[str, str], asyncio.Lock] = WeakValueDictionary()


def changing(creator: str, source: str) -> asyncio.Lock:
    """Hold this around comparing, storing, marking and deleting one document's passages.

    Without it an upload can delete what another one has just stored, because
    going back to an earlier text uses the same ids again.
    """
    return _changing.setdefault(stored_name(creator, source), asyncio.Lock())


def _encodable(value: str) -> str:
    """Replace half characters, which the embedding and database calls refuse."""
    return value.encode("utf-8", errors="replace").decode("utf-8")


def stored_name(creator: str, source: str) -> tuple[str, str]:
    """*creator* and *source* as they are stored, which together name a document."""
    return _encodable(creator[:MAX_NAME_CHARS]), _encodable(source[:MAX_SOURCE_CHARS])


def with_label(chunks: list[str], label: str) -> list[str]:
    """What is embedded for *chunks*: each after the name of its document, if that has one."""
    label = _encodable(" ".join(label.split())[:MAX_LABEL_CHARS])
    return [f"{label}\n{chunk}" for chunk in chunks] if label else chunks


def point_ids(chunks: list[str], creator: str, source: str) -> list[str]:
    """Derived from content, so a retry or re-upload overwrites, not duplicates.

    *creator* and *source* as :func:`stored_name` gives them.
    """
    return [
        str(uuid.uuid5(uuid.NAMESPACE_URL, json.dumps([creator, source, i, _encodable(text)])))
        for i, text in enumerate(chunks)
    ]


async def compare_stored(
    chunks: list[str], creator: str, source: str, source_type: str,
) -> tuple[set[str], set[str]]:
    """Compare this version of a document with what is stored under its source.

    Returns the ids that are not stored yet, and the stored ids this version no
    longer has.  Hold :func:`changing` until the difference has been acted on.

    Raises
    ------
    BackendUnavailable
        If Qdrant cannot be reached.
    """
    creator, source = stored_name(creator, source)
    ids = set(point_ids(chunks, creator, source))
    stored = await asyncio.to_thread(qdrant_client.stored_ids, creator, source, source_type)
    return ids - stored, stored - ids


async def ingest_chunks(
    chunks: list[str],
    creator: str,
    title: str,
    source: str,
    source_type: str = "document",
    label: str = "",
    marks: Optional[dict] = None,
) -> int:
    """Batch embed chunks via Triton and upsert to Qdrant.

    Parameters
    ----------
    chunks:
        Text chunks to ingest.
    creator:
        Expert/creator name for these chunks.
    title:
        Document or content title.
    source:
        Source URL or file path.
    source_type:
        Type of source (default ``"document"``).
    label:
        Name of the document, embedded ahead of each chunk so that a question
        naming the document can find a passage from the middle of it. It is
        not stored: stored text and point ids are the same with or without it.
    marks:
        What the passages carry if the document no longer applies, see
        ``forge.cleanup.library.marks_for``. Point ids are the same either way.

    Returns
    -------
    int
        Number of chunks successfully upserted.
    """
    if not chunks:
        return 0
    chunks = [_encodable(chunk) for chunk in chunks]
    title = _encodable(title[:MAX_NAME_CHARS])
    creator, source = stored_name(creator, source)

    # Batch embed all chunks
    vecs = await embeddings.get_embeddings_batch(with_label(chunks, label))

    # Build points, skipping any with failed embeddings
    points: list[dict] = []
    timestamp = now_iso()
    whole = fingerprint(chunks)  # also when some passages cannot be stored
    ids = point_ids(chunks, creator, source)

    for i, (text, vec) in enumerate(zip(chunks, vecs)):
        if vec is None:
            logger.warning("Skipping chunk %d -- embedding is None", i)
            continue
        points.append({
            "id": ids[i],
            "vector": vec,
            "payload": {
                "text": text,
                "creator": creator,
                "title": title,
                "source": source,
                "source_type": source_type,
                "chunk_index": i,
                "ingested_at": timestamp,
                "fingerprint": whole,
                **(marks or {}),
            },
        })

    if not points:
        logger.warning("No valid embeddings produced for %d chunks", len(chunks))
        return 0

    upserted = await asyncio.to_thread(qdrant_client.upsert_points, points)
    logger.info(
        "Upserted %d/%d chunks for %r (%s)",
        upserted, len(chunks), creator, title,
    )
    if upserted:
        _register_expert(creator, source_type)
    return upserted


def _register_expert(creator: str, source_type: str) -> None:
    """Record *creator* in the knowledge graph (no-op outside the running app)."""
    from forge.api.main import get_graph_engine  # api imports this module

    engine = get_graph_engine()
    if engine is not None:
        DataSync(engine).register_expert(creator, source_type)
