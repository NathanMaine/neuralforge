"""Qdrant REST client for NeuralForge.

Provides synchronous helpers around the Qdrant HTTP API using httpx.
All calls are wrapped in try/except with logging and graceful fallbacks.
"""
import logging
from collections.abc import Collection
from typing import Optional

import httpx

from forge.config import QDRANT_URL, QDRANT_COLLECTION
from forge.core.errors import BackendUnavailable

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

_TIMEOUT = 30.0  # seconds
_BATCH_SIZE = 100


def _url(path: str) -> str:
    """Build a full Qdrant REST URL from a path fragment."""
    base = QDRANT_URL.rstrip("/")
    return f"{base}{path}"


def _collection_url(path: str = "") -> str:
    """Build a URL scoped to the configured collection."""
    return _url(f"/collections/{QDRANT_COLLECTION}{path}")


def _get(path: str, **kwargs) -> httpx.Response:
    """Issue an HTTP GET to the Qdrant REST API."""
    return httpx.get(_url(path), timeout=_TIMEOUT, **kwargs)


def _post(path: str, **kwargs) -> httpx.Response:
    """Issue an HTTP POST to the Qdrant REST API."""
    return httpx.post(_url(path), timeout=_TIMEOUT, **kwargs)


def _put(path: str, **kwargs) -> httpx.Response:
    """Issue an HTTP PUT to the Qdrant REST API."""
    return httpx.put(_url(path), timeout=_TIMEOUT, **kwargs)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def get_collection_info() -> Optional[dict]:
    """Return collection metadata, or ``None`` on any failure.

    Returns the ``result`` object from the Qdrant response which includes
    ``vectors_count``, ``points_count``, ``status``, ``config``, etc.
    """
    try:
        resp = _get(f"/collections/{QDRANT_COLLECTION}")
        resp.raise_for_status()
        data = resp.json()
        return data.get("result")
    except httpx.TimeoutException:
        logger.warning("Timeout fetching collection info from Qdrant")
        return None
    except httpx.HTTPStatusError as exc:
        if exc.response.status_code == 404:
            # Reachable, nothing ingested yet.
            return {"status": "missing"}
        logger.warning("Qdrant returned %s for collection info", exc.response.status_code)
        return None
    except Exception:
        logger.exception("Unexpected error fetching collection info")
        return None


def get_total_chunks() -> int:
    """Return the total number of points (chunks) in the collection.

    Falls back to ``0`` on any error.
    """
    info = get_collection_info()
    if info is None:
        return 0
    return int(info.get("points_count", 0))


def get_status() -> str:
    """Return collection health as ``'green'``, ``'yellow'``, or ``'red'``.

    * ``green``  -- collection exists and is in status ``'green'``
    * ``yellow`` -- not yet created, or status is not ``'green'``
    * ``red``    -- unreachable or returning errors
    """
    info = get_collection_info()
    if info is None:
        return "red"
    status = info.get("status", "").lower()
    if status == "green":
        return "green"
    return "yellow"


def count_chunks_for_expert(creator: str) -> int:
    """Count how many points belong to a specific expert/creator.

    Uses the Qdrant ``/count`` endpoint with a filter on the ``creator``
    payload field.  Returns ``0`` on any error.
    """
    payload = {
        "filter": {
            "must": [
                {"key": "creator", "match": {"value": creator}}
            ]
        },
        "exact": True,
    }
    try:
        resp = _post(
            f"/collections/{QDRANT_COLLECTION}/points/count",
            json=payload,
        )
        resp.raise_for_status()
        data = resp.json()
        return int(data.get("result", {}).get("count", 0))
    except httpx.TimeoutException:
        logger.warning("Timeout counting chunks for expert %r", creator)
        return 0
    except httpx.HTTPStatusError as exc:
        logger.warning(
            "Qdrant returned %s counting chunks for expert %r",
            exc.response.status_code,
            creator,
        )
        return 0
    except Exception:
        logger.exception("Unexpected error counting chunks for expert %r", creator)
        return 0


def sample_points(expert: str, limit: int) -> list[dict]:
    """Return up to *limit* of *expert*'s passages as ``{text, vector}``.

    Raises
    ------
    BackendUnavailable
        If Qdrant cannot be reached.
    """
    payload = {
        "limit": limit,
        "with_payload": ["text"],
        "with_vector": True,
        "filter": {"must": [{"key": "creator", "match": {"value": expert}}]},
    }
    try:
        resp = _post(f"/collections/{QDRANT_COLLECTION}/points/scroll", json=payload)
        if resp.status_code == 404:
            return []
        resp.raise_for_status()
        points = resp.json().get("result", {}).get("points", [])
    except Exception as exc:
        logger.warning("Failed to sample passages for %s: %s", expert, exc)
        raise BackendUnavailable("vector database") from exc
    return [
        {"text": p["payload"]["text"], "vector": p["vector"]}
        for p in points
        if p.get("vector") and (p.get("payload") or {}).get("text")
    ]


def stored_ids(creator: str, source: str, source_type: Optional[str] = None) -> set[str]:
    """Return the id of every passage stored under *creator* and *source*.

    With *source_type*, only passages that came in that way, such as ``blog``.

    Raises
    ------
    BackendUnavailable
        If Qdrant cannot be reached.
    """
    wanted = {"creator": creator, "source": source}
    if source_type:
        wanted["source_type"] = source_type
    payload: dict = {
        "limit": 1000,
        "with_payload": False,
        "with_vector": False,
        "filter": {"must": [
            {"key": key, "match": {"value": value}} for key, value in wanted.items()
        ]},
    }
    ids: set[str] = set()
    try:
        while True:
            resp = _post(f"/collections/{QDRANT_COLLECTION}/points/scroll", json=payload)
            if resp.status_code == 404:
                return set()  # nothing ingested yet
            resp.raise_for_status()
            page = resp.json()["result"]
            ids.update(str(point["id"]) for point in page["points"])
            if page.get("next_page_offset") is None:
                return ids
            payload["offset"] = page["next_page_offset"]
    except Exception as exc:
        logger.warning("Failed to look up stored passages: %s", type(exc).__name__)
        raise BackendUnavailable("vector database") from exc


def delete_points(ids: Collection[str]) -> None:
    """Delete passages by id.

    Raises
    ------
    BackendUnavailable
        If Qdrant cannot be reached.  Some may already be gone; asking again is safe.
    """
    remaining = sorted(ids)
    try:
        for i in range(0, len(remaining), 1000):
            resp = _post(
                f"/collections/{QDRANT_COLLECTION}/points/delete",
                json={"points": remaining[i : i + 1000]},
                params={"wait": "true"},
            )
            resp.raise_for_status()
    except Exception as exc:
        logger.warning("Failed to delete passages: %s", type(exc).__name__)
        raise BackendUnavailable("vector database") from exc


def get_all_expert_names(strict: bool = False) -> list[str]:
    """Return a deduplicated, sorted list of all expert/creator names.

    Scrolls through *all* points in the collection, extracting the
    ``creator`` payload field from each.  On an error it returns an empty
    list, or raises :class:`BackendUnavailable` when *strict*.
    """
    experts: set[str] = set()
    offset: Optional[str | int] = None  # first call has no offset
    try:
        while True:
            payload: dict = {
                "limit": 100,
                "with_payload": ["creator"],
                "with_vector": False,
            }
            if offset is not None:
                payload["offset"] = offset

            resp = _post(
                f"/collections/{QDRANT_COLLECTION}/points/scroll",
                json=payload,
            )
            resp.raise_for_status()
            data = resp.json().get("result", {})
            points = data.get("points", [])
            for pt in points:
                creator = (pt.get("payload") or {}).get("creator")
                if creator:
                    experts.add(creator)

            next_offset = data.get("next_page_offset")
            if next_offset is None or not points:
                break
            offset = next_offset

        return sorted(experts)
    except httpx.TimeoutException as exc:
        logger.warning("Timeout scrolling expert names from Qdrant")
        failure: Exception = exc
    except httpx.HTTPStatusError as exc:
        if exc.response.status_code == 404:
            return []  # nothing ingested yet
        logger.warning("Qdrant returned %s scrolling expert names", exc.response.status_code)
        failure = exc
    except Exception as exc:
        logger.exception("Unexpected error scrolling expert names")
        failure = exc
    if strict:
        raise BackendUnavailable("vector database") from failure
    return []


def search_vectors(
    vector: list[float],
    limit: int = 10,
    expert: Optional[str] = None,
    current_only: bool = False,
) -> list[dict]:
    """Search the collection by vector similarity.

    Parameters
    ----------
    vector:
        The query embedding.
    limit:
        Maximum number of results to return.
    expert:
        Optional creator/expert name to filter on.
    current_only:
        Leave out passages of withdrawn documents.

    Returns
    -------
    list[dict]
        Each dict has keys: ``score``, ``expert``, ``title``, ``text``,
        ``source``, ``chunk_index``, ``withdrawn``.  Empty list when nothing matches.

    Raises
    ------
    BackendUnavailable
        If Qdrant cannot be reached or returns an error other than 404.
    """
    payload: dict = {
        "vector": vector,
        "limit": limit,
        "with_payload": True,
        "with_vector": False,
    }

    qdrant_filter: dict = {}
    if expert:
        qdrant_filter["must"] = [{"key": "creator", "match": {"value": expert}}]
    if current_only:
        qdrant_filter["must_not"] = [{"key": "withdrawn", "match": {"value": True}}]
    if qdrant_filter:
        payload["filter"] = qdrant_filter

    try:
        resp = _post(
            f"/collections/{QDRANT_COLLECTION}/points/search",
            json=payload,
        )
        resp.raise_for_status()
        raw_results = resp.json().get("result", [])
        results: list[dict] = []
        for hit in raw_results:
            p = hit.get("payload") or {}
            results.append({
                "score": hit.get("score", 0.0),
                "expert": p.get("creator", ""),
                "title": p.get("title", ""),
                "text": p.get("text", ""),
                "source": p.get("source", ""),
                "chunk_index": p.get("chunk_index", 0),
                "withdrawn": p.get("withdrawn", False),
            })
        return results
    except httpx.TimeoutException as exc:
        logger.warning("Timeout during vector search")
        raise BackendUnavailable("vector database") from exc
    except httpx.HTTPStatusError as exc:
        if exc.response.status_code == 404:
            return []
        logger.warning("Qdrant returned %s during vector search", exc.response.status_code)
        raise BackendUnavailable("vector database") from exc
    except Exception as exc:
        logger.exception("Unexpected error during vector search")
        raise BackendUnavailable("vector database") from exc


def search_candidates(vector: list[float], limit: int, expert: Optional[str] = None) -> list[dict]:
    """The closest passages, plus the closest current ones if any of those are withdrawn.

    A long withdrawn document can fill every place, which would leave nothing
    current to prefer.
    """
    hits = search_vectors(vector, limit=limit, expert=expert)
    if not any(hit.get("withdrawn") for hit in hits):
        return hits

    def key(hit):
        return hit["source"], hit["chunk_index"], hit["text"]

    found = {key(hit) for hit in hits}
    current = search_vectors(vector, limit=limit, expert=expert, current_only=True)
    # Any current passage closer than the last hit is in hits already, so
    # what is added here is farther and the list stays closest first.
    return hits + [hit for hit in current if key(hit) not in found]


def _create_collection(vector_size: int) -> bool:
    """Create the configured collection. ``True`` if it exists afterwards."""
    try:
        resp = _put(
            f"/collections/{QDRANT_COLLECTION}",
            json={"vectors": {"size": vector_size, "distance": "Cosine"}},
        )
        if resp.status_code != 409:  # 409: another writer created it first
            resp.raise_for_status()
    except Exception:
        logger.exception("Could not create Qdrant collection %r", QDRANT_COLLECTION)
        return False
    logger.info(
        "Qdrant collection %r ready (vector size %d)", QDRANT_COLLECTION, vector_size
    )
    return True


def upsert_points(points: list[dict]) -> int:
    """Upsert points into the collection in batches.

    Each point dict must have ``id``, ``vector``, and ``payload`` keys.
    Points are sent in batches of :data:`_BATCH_SIZE` (100).  A missing
    collection is created on first use, sized from the vectors themselves.

    Returns the total number of successfully upserted points.
    """
    if not points:
        return 0

    upserted = 0
    for i in range(0, len(points), _BATCH_SIZE):
        batch = points[i : i + _BATCH_SIZE]
        payload = {"points": batch}
        path = f"/collections/{QDRANT_COLLECTION}/points"
        try:
            resp = _put(path, json=payload, params={"wait": "true"})
            if resp.status_code == 404 and _create_collection(len(batch[0]["vector"])):
                resp = _put(path, json=payload, params={"wait": "true"})
            resp.raise_for_status()
            upserted += len(batch)
        except httpx.TimeoutException:
            logger.warning(
                "Timeout upserting batch %d-%d", i, i + len(batch)
            )
        except httpx.HTTPStatusError as exc:
            logger.warning(
                "Qdrant returned %s upserting batch %d-%d",
                exc.response.status_code,
                i,
                i + len(batch),
            )
        except Exception:
            logger.exception(
                "Unexpected error upserting batch %d-%d", i, i + len(batch)
            )
    return upserted
