"""Qdrant REST client for NeuralForge.

Provides synchronous helpers around the Qdrant HTTP API using httpx.
All calls are wrapped in try/except with logging and graceful fallbacks.
"""
import logging
import re
from collections.abc import Collection
from typing import Optional

import httpx

from forge.config import LEVEL_2, QDRANT_URL, QDRANT_COLLECTION
from forge.core.errors import BackendUnavailable
from forge.core.part_numbers import (
    Definition, definition, may_define, named_numbers, section_end, spellings,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

_TIMEOUT = 30.0  # seconds
_BATCH_SIZE = 100

# Looking up a number that a question names.
_MOST_MENTIONS = 1000     # passages read to find the ones that define it
_MOST_HEADINGS = 60       # of those, passages whose next ones are read too
_HEADINGS_EACH = 10       # and no more than this of one document, or it could use them all up
_DEFINING_DOCUMENTS = 3   # documents that number their parts alike are each given a place
_READ_ON = 2              # passages after the first; that holds 95% of the SP 800-53 controls

# "CMMC Level 2", "levels 1 and 2", "level two", "L2" and "AC.L2-3.1.1". Not "Level 20", nor
# the levels of FIPS 140 ("security level 2", "FIPS 140-2 Level 2"), SP 800-63 (assurance)
# and the cloud guide (impact).
_ABOUT_LEVEL_2 = re.compile(
    r"(?<!140-[23] )(?<!assurance )(?<!impact )\b(?:"
    r"(?<!\bsecurity )(?:(?:levels?|lvl)[\s:-]*"
    r"(?:(?:1|one|i)\s*(?:and|or|to|through|vs\.?|versus|[&/\u2013-])\s*)?(?:2|two|ii)"
    r"|levels 1, ?2)|L-?2)\b",
    re.IGNORECASE,
)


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
    where: Optional[dict] = None,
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
    where:
        One more Qdrant condition. Every passage is then compared: an approximate
        search can miss matches of a filter it has no index for. The passages then
        also have ``ingested_at``, which tells two uploads of a document apart.

    Returns
    -------
    list[dict]
        Each dict has keys: ``score``, ``expert``, ``title``, ``text``,
        ``source``, ``chunk_index``, ``withdrawn``, and ``required_for`` where a
        rule still requires a withdrawn edition.  Empty list when nothing matches.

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
    must = [{"key": "creator", "match": {"value": expert}}] if expert else []
    if where:
        must.append(where)
        payload["params"] = {"exact": True}
    if must:
        qdrant_filter["must"] = must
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
                **({"required_for": p["required_for"]} if p.get("required_for") else {}),
                **({"ingested_at": p["ingested_at"]} if where and p.get("ingested_at") else {}),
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


def _passages_after(vector: list[float], hits: list[dict]) -> dict[tuple, dict]:
    """The next few passages of the document each of *hits* is from, by document and place."""
    if not hits:
        return {}
    found = search_vectors(vector, _MOST_MENTIONS, where={"should": [
        {"must": [
            {"key": "creator", "match": {"value": hit["expert"]}},
            {"key": "title", "match": {"value": hit["title"]}},
            {"key": "source", "match": {"value": hit["source"]}},
            {"key": "chunk_index",
             "match": {"any": [hit["chunk_index"] + n for n in range(1, _READ_ON + 1)]}},
        ]} for hit in hits
    ]})
    after: dict[tuple, dict] = {}
    for hit in found:
        after.setdefault((*_document(hit), hit["chunk_index"]), hit)
    return after


def _document(hit: dict) -> tuple:
    return hit["expert"], hit["title"], hit["source"], hit.get("ingested_at")


def _defining_passages(
    vector: list[float], question: str, expert: Optional[str], level_2: bool
) -> list[dict]:
    """The passages that define the numbers *question* names, with the text that follows each.

    For each number, a few documents that define it: current ones first, then those that
    spell it as the question does, then those that give it as a CMMC practice or that Level 2
    requires, then the closest. The numbers take turns.
    """
    def rank(pair: tuple[Definition, dict]) -> tuple:
        found, hit = pair
        required = level_2 and bool(hit.get("required_for"))
        old = bool(hit["withdrawn"]) and not required
        return old, not found.as_written, not (found.practice or required), -hit["score"]

    by_number: list[list[list[dict]]] = []
    for number in named_numbers(question):
        phrases = [{"key": "text", "match": {"phrase": s}} for s in spellings(number)]
        mentions = search_vectors(vector, _MOST_MENTIONS, expert, where={"should": phrases})
        by_document: dict[tuple, list[dict]] = {}
        for hit in mentions:
            if may_define(hit["text"], number):
                by_document.setdefault(_document(hit), []).append(hit)
        headings = [
            hit for hits in by_document.values()
            for hit in sorted(hits, key=lambda hit: hit["chunk_index"])[:_HEADINGS_EACH]
        ][:_MOST_HEADINGS]
        after = _passages_after(vector, headings)

        defining: dict[tuple, list[tuple[Definition, dict]]] = {}
        for hit in headings:
            following = after.get((*_document(hit), hit["chunk_index"] + 1))
            found = definition(hit["text"], number, following["text"] if following else "")
            if found:
                defining.setdefault(_document(hit), []).append((found, hit))
        # Uploaded again without `replace`, a document's earlier text stays: the newest counts.
        # The title is no part of its name: it can come from inside the file, and change.
        newest = {(document[0], document[2]): pairs for document, pairs in sorted(
            defining.items(), key=lambda item: item[0][3] or "")}
        # The first page of a section states what it is about, and later ones can repeat the
        # number. A line in a summary, much shorter than the section, is not its first page.
        chosen = sorted((
            next(pair for pair in pairs if pair[0].length * 2 >= max(d.length for d, _ in pairs))
            for pairs in newest.values()
        ), key=rank)
        once: dict[tuple, tuple[Definition, dict]] = {}
        for pair in chosen:  # a file can be stored under two creators
            once.setdefault((pair[1]["source"], pair[1]["text"]), pair)
        chosen = list(once.values())
        used, rest = chosen[:_DEFINING_DOCUMENTS], chosen[_DEFINING_DOCUMENTS:]
        if not level_2 and all(found.as_written for found, _ in used):
            # Another edition can be the current one: Rev. 3 writes 3.5.3 as 03.05.03.
            other = [pair for pair in rest if not pair[0].as_written and not rank(pair)[0]]
            used[-1:] = other[:1] or used[-1:]

        sections = []
        for found, hit in used:
            section = [hit]
            for n in range(1, 1 if found.ends_here else _READ_ON + 1):
                following = after.get((*_document(hit), hit["chunk_index"] + n))
                end = section_end(following["text"], number) if following else 0
                if following and end != 0:  # 0: another section starts right there
                    section.append(following)
                if end is not None:
                    break
            sections.append(section)
        by_number.append(sections)

    return [
        hit
        for turn in range(_DEFINING_DOCUMENTS)
        for sections in by_number if turn < len(sections)
        for hit in sections[turn]
    ]


def search_candidates(
    vector: list[float], limit: int, expert: Optional[str] = None, query: str = ""
) -> list[dict]:
    """The passages to choose from for *query*.

    Those are the closest ones, plus the closest current ones if any of those are
    withdrawn: a long withdrawn document can fill every place, which would leave nothing
    current to prefer. A passage that defines a number *query* names carries ``named``,
    its place among those. All are closest first. ``required_for`` is kept only if the
    question is about what requires that edition.
    """
    def passage(hit: dict) -> tuple:  # as in its id: two creators can have the same file
        return hit["expert"], hit["source"], hit["chunk_index"], hit["text"]

    level_2 = bool(_ABOUT_LEVEL_2.search(query))
    hits = search_vectors(vector, limit=limit, expert=expert)
    more: list[dict] = []
    if any(hit.get("withdrawn") for hit in hits):
        more = search_vectors(vector, limit=limit, expert=expert, current_only=True)
        if level_2:
            more += search_vectors(vector, limit=limit, expert=expert, where={
                "key": "required_for", "match": {"value": LEVEL_2}})
    named = _defining_passages(vector, query, expert, level_2)

    if named or more:
        once: dict[tuple, dict] = {}
        for hit in hits + more:
            once.setdefault(passage(hit), hit)
        for place, hit in enumerate(named):
            once.setdefault(passage(hit), hit).setdefault("named", place)
        hits = sorted(once.values(), key=lambda hit: -hit["score"])
    for hit in hits:
        hit.pop("ingested_at", None)
        if not level_2:
            hit.pop("required_for", None)
    return hits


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
