"""Blog scraper with multi-strategy discovery and trafilatura extraction.

Discovers articles via sitemap, RSS, and link-crawl strategies,
extracts clean text with trafilatura, scrubs PII, and ingests
via the batch upserter (Triton).
"""
import asyncio
import json
import logging
import re
import threading
import time
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Optional
from urllib.parse import urljoin, urlparse

import requests

from forge import __version__
from forge.cleanup import library, loading, record
from forge.cleanup.record import RecordUnavailable
from forge.config import DATA_DIR, SCRAPE_REQUEST_DELAY, SCRAPE_REQUEST_TIMEOUT
from forge.core.errors import BackendUnavailable
from forge.core.qdrant_client import delete_points
from forge.core.utils import content_hash, now_iso, write_json
from forge.ingest.chunker import chunk_text
from forge.ingest.pii_scrubber import scrub_pii
from forge.ingest.url_guard import safe_get
from forge.ingest.upserter import MAX_SOURCE_CHARS, changing, compare_stored, ingest_chunks

logger = logging.getLogger(__name__)

_SOURCES_PATH = Path(DATA_DIR) / "sources.json"
# Where sources were kept before; read until the first save under DATA_DIR.
_OLD_SOURCES_PATH = Path(__file__).parent / "sources.json"
# When each address was last read: {creator: {url: seconds}}. Losing it only
# makes the next run start from the top again.
_PROGRESS_PATH = Path(DATA_DIR) / "scrape_progress.json"
_progress_lock = threading.Lock()

# What one discovery reads, however many files a site names.
_MAX_SITEMAPS = 500
_MAX_URLS = 50_000  # kept by each strategy; the most one sitemap file may list
_MAX_ADDRESS = MAX_SOURCE_CHARS  # a longer address would be cut when stored
_MAX_ROBOTS_CHARS = 500 * 1024  # RFC 9309 asks crawlers to read at least this

# ---- User-Agent for polite scraping ----
_HEADERS = {
    "User-Agent": f"NeuralForge/{__version__} (Knowledge Graph Builder)",
}


# ---------------------------------------------------------------------------
# Source management
# ---------------------------------------------------------------------------


class SourcesUnreadable(RuntimeError):
    """sources.json is there but cannot be read, so it must not be replaced."""


def load_sources() -> list[dict]:
    """Load configured blog sources from sources.json.

    Returns
    -------
    list[dict]
        Each dict has at least ``url``, ``name``, and ``creator`` keys.

    Raises
    ------
    SourcesUnreadable
        If the file is there but holds no list.
    """
    path = _SOURCES_PATH if _SOURCES_PATH.exists() else _OLD_SOURCES_PATH
    if not path.exists():
        return []
    try:
        data = json.loads(path.read_text())
    except (ValueError, OSError) as exc:
        raise SourcesUnreadable(f"sources.json cannot be read: {exc}") from exc
    if not isinstance(data, list):
        raise SourcesUnreadable("sources.json cannot be read: it is not a list")
    return data


def add_source(
    url: str,
    name: str,
    creator: str,
    strategy: str = "auto",
) -> dict:
    """Add a blog source to sources.json.

    Parameters
    ----------
    url:
        Base URL of the blog.
    name:
        Human-readable name.
    creator:
        Expert/creator name for ingested chunks.
    strategy:
        Discovery strategy: ``'sitemap'``, ``'rss'``, ``'crawl'``, or ``'auto'``.

    Returns
    -------
    dict
        The newly added source entry.

    Raises
    ------
    SourcesUnreadable
        If the existing list cannot be read. It is left as it is.
    """
    sources = load_sources()
    entry = {
        "url": url.rstrip("/"),
        "name": name,
        "creator": creator,
        "strategy": strategy,
        "added_at": now_iso(),
    }
    sources.append(entry)
    write_json(_SOURCES_PATH, sources)
    logger.info("Added source: %s (%s)", name, url)
    return entry


# ---------------------------------------------------------------------------
# Discovery strategies
# ---------------------------------------------------------------------------


def _listed(sitemap: str) -> list[str]:
    """The addresses a sitemap lists, leaving out any too long to be real."""
    found = (loc.strip() for loc in re.findall(r"<loc>([^<]*)</loc>", sitemap))
    return [loc for loc in found if len(loc) < _MAX_ADDRESS]


def _keep(found: dict[str, None], addresses: Iterable[str]) -> bool:
    """Add *addresses* to *found*, each once, leaving out any too long to be real.

    Returns False when *found* is full and an address had to be left out.
    """
    for address in addresses:
        if len(address) >= _MAX_ADDRESS or address in found:
            continue
        if len(found) >= _MAX_URLS:
            return False
        found[address] = None
    return True


def _matches(pattern: str, text: str) -> Iterator[str]:
    """The first group of each match, one at a time: a page can hold millions."""
    return (match.group(1) for match in re.finditer(pattern, text))


def _discover_sitemap(base_url: str) -> list[str]:
    """Discover article URLs from sitemap.xml.

    Tries ``/sitemap.xml``, ``/sitemap_index.xml``, and
    ``/robots.txt`` to find sitemap URLs.

    Returns
    -------
    list[str]
        Discovered article URLs.
    """
    found: dict[str, None] = {}  # in the order first seen
    sitemap_candidates = [
        urljoin(base_url, "/sitemap.xml"),
        urljoin(base_url, "/sitemap_index.xml"),
    ]

    # Check robots.txt for sitemap references
    try:
        resp = safe_get(
            urljoin(base_url, "/robots.txt"),
            headers=_HEADERS,
            timeout=SCRAPE_REQUEST_TIMEOUT,
        )
        if resp.ok:
            for line in resp.text[:_MAX_ROBOTS_CHARS].splitlines():
                if line.lower().startswith("sitemap:"):
                    sitemap_url = line.split(":", 1)[1].strip()
                    if sitemap_url not in sitemap_candidates:
                        sitemap_candidates.append(sitemap_url)
    except requests.RequestException:
        pass

    asked: set[str] = set()
    fetched, cut = 0, False
    for sitemap_url in sitemap_candidates:
        if sitemap_url in asked:
            continue
        if fetched >= _MAX_SITEMAPS or len(found) >= _MAX_URLS:
            cut = True
            break
        fetched += 1
        asked.add(sitemap_url)
        try:
            resp = safe_get(
                sitemap_url,
                headers=_HEADERS,
                timeout=SCRAPE_REQUEST_TIMEOUT,
            )
            if not resp.ok:
                continue
            # Extract <loc> entries
            locs = _listed(resp.text)
            for loc in locs:
                # Sub-sitemaps: recurse one level
                if "sitemap" in loc.lower() and loc.endswith(".xml"):
                    if loc in asked:
                        continue
                    if fetched >= _MAX_SITEMAPS or len(found) >= _MAX_URLS:
                        cut = True
                        continue
                    fetched += 1
                    asked.add(loc)
                    try:
                        sub_resp = safe_get(
                            loc,
                            headers=_HEADERS,
                            timeout=SCRAPE_REQUEST_TIMEOUT,
                        )
                        if sub_resp.ok:
                            sub_locs = _listed(sub_resp.text)
                            cut |= not _keep(found, sub_locs)
                            # An index is only expanded when read from the
                            # top, so let robots.txt name it again.
                            if any("sitemap" in s.lower() and s.endswith(".xml")
                                   for s in sub_locs):
                                asked.discard(loc)
                    except requests.RequestException:
                        pass
                else:
                    cut |= not _keep(found, [loc])
        except requests.RequestException:
            continue

    if cut:
        logger.warning("Stopped reading the sitemaps of %s at the limit", base_url)
    return list(found)


def _discover_rss(base_url: str) -> list[str]:
    """Discover article URLs from RSS/Atom feeds.

    Tries common feed paths: ``/feed``, ``/rss``, ``/atom.xml``,
    ``/feed.xml``, ``/rss.xml``, ``/index.xml``.

    Returns
    -------
    list[str]
        Discovered article URLs.
    """
    found: dict[str, None] = {}
    cut = False
    feed_paths = ["/feed", "/rss", "/atom.xml", "/feed.xml", "/rss.xml", "/index.xml"]

    for path in feed_paths:
        if len(found) >= _MAX_URLS:
            cut = True
            break
        feed_url = urljoin(base_url, path)
        try:
            resp = safe_get(
                feed_url,
                headers=_HEADERS,
                timeout=SCRAPE_REQUEST_TIMEOUT,
            )
            if not resp.ok:
                continue
            # Extract <link> entries (RSS and Atom)
            # Patterns over fetched pages stop at "<": running past it lets
            # unclosed tags take quadratic time and stall the server.
            links = (link.strip() for link in _matches(r"<link>([^<]*)</link>", resp.text))
            cut |= not _keep(found, links)
            # Also try href attribute (Atom)
            href_links = _matches(r'<link[^<>]+href=["\']([^"\'<>]+)["\']', resp.text)
            cut |= not _keep(found, href_links)
        except requests.RequestException:
            continue

    if cut:
        logger.warning("Stopped reading the feeds of %s at the limit", base_url)
    return list(found)


def _discover_crawl(base_url: str) -> list[str]:
    """Discover article URLs by crawling the homepage for links.

    Extracts all ``<a href="...">`` links from the base URL page
    and filters for likely article paths (containing ``/blog/``,
    ``/post/``, ``/article/``, year patterns like ``/2024/``, etc.).

    Returns
    -------
    list[str]
        Discovered article URLs.
    """
    found: dict[str, None] = {}
    try:
        resp = safe_get(
            base_url,
            headers=_HEADERS,
            timeout=SCRAPE_REQUEST_TIMEOUT,
        )
        if not resp.ok:
            return []

        links = _matches(r'href=["\']([^"\']+)["\']', resp.text)
        parsed_base = urlparse(base_url)

        article_patterns = re.compile(
            r"/(blog|post|article|news|insights|writing|essays?)/|"
            r"/20\d{2}/",
            re.IGNORECASE,
        )

        for link in links:
            # Make absolute
            try:
                absolute = urljoin(base_url, link)
                parsed = urlparse(absolute)
            except ValueError:
                continue  # one unparsable link must not end discovery

            # Same domain only
            if parsed.netloc != parsed_base.netloc:
                continue

            # Filter for article-like paths
            if article_patterns.search(parsed.path) and not _keep(found, [absolute]):
                logger.warning("Stopped reading the links of %s at the limit", base_url)
                break

    except requests.RequestException:
        pass

    return list(found)


def discover_articles(
    base_url: str,
    strategy: str = "auto",
) -> list[str]:
    """Discover article URLs from a blog using the specified strategy.

    Parameters
    ----------
    base_url:
        Base URL of the blog.
    strategy:
        ``'sitemap'``, ``'rss'``, ``'crawl'``, or ``'auto'`` (try all).

    Returns
    -------
    list[str]
        Deduplicated list of discovered article URLs.
    """
    base_url = base_url.rstrip("/")
    urls: list[str] = []

    if strategy == "sitemap":
        urls = _discover_sitemap(base_url)
    elif strategy == "rss":
        urls = _discover_rss(base_url)
    elif strategy == "crawl":
        urls = _discover_crawl(base_url)
    elif strategy == "auto":
        # Try all strategies, merge results
        urls.extend(_discover_sitemap(base_url))
        urls.extend(_discover_rss(base_url))
        urls.extend(_discover_crawl(base_url))
    else:
        logger.warning("Unknown strategy %r, falling back to auto", strategy)
        return discover_articles(base_url, strategy="auto")

    # Deduplicate while preserving order
    seen: set[str] = set()
    deduped: list[str] = []
    for url in urls:
        normalized = url.rstrip("/")
        if normalized not in seen:
            seen.add(normalized)
            deduped.append(normalized)

    logger.info(
        "Discovered %d articles from %s (strategy=%s)",
        len(deduped),
        base_url,
        strategy,
    )
    return deduped


# ---------------------------------------------------------------------------
# Extraction
# ---------------------------------------------------------------------------


def extract_article(url: str) -> Optional[dict]:
    """Extract clean text from an article URL using trafilatura.

    Parameters
    ----------
    url:
        The article URL to fetch and extract.

    Returns
    -------
    dict or None
        ``{url, title, text, extracted_at}`` on success, None on failure.
    """
    try:
        import trafilatura

        resp = safe_get(
            url,
            headers=_HEADERS,
            timeout=SCRAPE_REQUEST_TIMEOUT,
        )
        if not resp.ok:
            logger.warning("HTTP %d fetching %s", resp.status_code, url)
            return None

        text = trafilatura.extract(
            resp.text,
            include_comments=False,
            include_tables=True,
            favor_precision=True,
        )
        if not text or not text.strip():
            logger.debug("No text extracted from %s", url)
            return None

        # Extract title via trafilatura metadata
        metadata = trafilatura.extract_metadata(resp.text)
        title = ""
        if metadata and metadata.title:
            title = metadata.title
        if not title:
            # Fallback: extract from <title> tag
            title_match = re.search(r"<title>([^<]*)</title>", resp.text, re.IGNORECASE)
            if title_match:
                title = title_match.group(1).strip()

        return {
            "url": url,
            "title": title or url.split("/")[-1],
            "text": text,
            "extracted_at": now_iso(),
        }

    except ImportError:
        logger.error("trafilatura not installed")
        return None
    except requests.RequestException as exc:
        logger.warning("Request failed for %s: %s", url, exc)
        return None
    except Exception as exc:
        logger.exception("Unexpected error extracting %s: %s", url, exc)
        return None


# ---------------------------------------------------------------------------
# Full pipeline
# ---------------------------------------------------------------------------

# The address each article text was stored from, by creator and content hash,
# to skip a second address that serves the same article.
_seen_hashes: dict[tuple[str, str], str] = {}


def _load_progress() -> dict[str, dict[str, float]]:
    try:
        progress = json.loads(_PROGRESS_PATH.read_text())
        return {creator: {url: float(at) for url, at in read.items()}
                for creator, read in progress.items()}
    except FileNotFoundError:
        return {}
    except (OSError, ValueError, TypeError, AttributeError) as exc:
        logger.warning("Starting scrape progress again, %s is unreadable: %s", _PROGRESS_PATH, exc)
        return {}


def _record_progress(creator: str, read: dict[str, float]) -> None:
    if not read:
        return
    with _progress_lock:  # another source may have finished since this one began
        progress = _load_progress()
        progress.setdefault(creator, {}).update(read)
        try:
            write_json(_PROGRESS_PATH, progress)
        except OSError as exc:
            logger.warning("Scrape progress was not saved, the next run repeats this one: %s", exc)


async def _store_article(url: str, article: dict, creator: str) -> tuple[str, int, int]:
    """Store one article in place of its earlier text.

    Returns ``"stored"``, ``"skipped"`` (nothing new, or in the library at another address),
    ``"removed"`` (from the library, so left out) or ``"failed"``, how many passages were
    stored, and how many older ones were removed.
    """
    scrubbed_text, pii_counts = scrub_pii(article["text"])
    if pii_counts:
        logger.info("Scrubbed PII from %s: %s", url, pii_counts)

    chunks = chunk_text(scrubbed_text)
    if not chunks:
        return "stored", 0, 0

    key = (creator, content_hash(article["text"]))
    count = 0
    try:
        # The other address may have changed since, so look whether it still has the text.
        same = _seen_hashes.get(key, url)
        twice = same != url and not (await compare_stored(chunks, creator, same, "blog"))[0]

        async with changing(creator, url):
            missing, older = await compare_stored(chunks, creator, url, "blog")
            decision, left_out = await asyncio.to_thread(
                loading.for_article, creator, url, chunks, same if twice else None,
                stored=bool(older) or len(missing) < len(chunks))
            if left_out:
                logger.debug("Leaving out %s", url)
                return ("removed" if decision and decision.state == "removed" else "skipped"), 0, 0
            if missing or older:  # all of it, so that it is one upload
                marks = await asyncio.to_thread(library.marks_for, decision) if decision else {}
                count = await ingest_chunks(
                    chunks=chunks,
                    creator=creator,
                    title=scrub_pii(article.get("title") or "")[0],
                    source=url,
                    source_type="blog",
                    marks=marks,
                )
                if count < len(chunks):
                    logger.warning("Stored %d/%d chunks of %s", count, len(chunks), url)
                    if count and marks:  # its earlier text can have been another matter
                        await asyncio.to_thread(library.mark_the_rest, creator, url, marks)
                    return "failed", count, 0
            if older:  # an address is one article, so its old text goes
                await asyncio.to_thread(delete_points, older)
                logger.info("Replaced %d older passages of %s", len(older), url)
    except BackendUnavailable:
        return "failed", count, 0
    _seen_hashes[key] = url
    return ("stored" if count else "skipped"), count, len(older)


async def scrape_blog(
    source: dict,
    max_articles: int = 50,
) -> dict:
    """Full pipeline: discover, extract, PII-scrub, chunk, and ingest.

    Parameters
    ----------
    source:
        Source config dict with ``url``, ``name``, ``creator``, and
        optionally ``strategy`` keys.
    max_articles:
        Maximum number of articles to process per run. Addresses never read
        come first, then the ones read longest ago, so repeated runs work
        through a long blog and then pick up edited articles.

    Returns
    -------
    dict
        Summary with ``source``, ``discovered``, ``extracted``,
        ``ingested``, ``skipped`` (already stored, ``unfetched`` or
        ``removed``), ``unfetched`` (could not be fetched or extracted),
        ``removed`` (left out because they were removed as outdated),
        ``failed`` (articles not fully stored; they come first on the next
        run) and ``replaced`` (older passages of changed articles, removed)
        counts.

    Raises
    ------
    RecordUnavailable
        If the clean-up decisions cannot be read: a removed article could come back.
        The message says what was stored before.
    """
    try:
        decisions = await asyncio.to_thread(record.load)
    except RecordUnavailable as exc:
        raise RecordUnavailable(f"Nothing was stored. {exc}") from exc
    base_url = source["url"]
    creator = source["creator"]
    strategy = source.get("strategy", "auto")
    name = source.get("name", base_url)

    # Discover (blocking HTTP, so off the event loop)
    article_urls = await asyncio.to_thread(discover_articles, base_url, strategy=strategy)

    discovered = len(article_urls)
    extracted = 0
    ingested = 0
    skipped = 0
    failed = 0
    unfetched = 0
    left_out = 0
    replaced = 0

    before = (await asyncio.to_thread(_load_progress)).get(creator, {})
    article_urls.sort(key=lambda url: before.get(url, 0.0))  # keeps the order of ties
    read: dict[str, float] = {}
    # An article that was decided about comes first: its decision only moves to another address
    # that shows it if the library has nothing at its own.
    decided = {d.source for d in decisions.values() if d.of_the_article}

    try:
        for url in sorted(article_urls[:max_articles], key=lambda url: url not in decided):
            # Polite delay
            await asyncio.sleep(SCRAPE_REQUEST_DELAY)

            # Extract
            article = await asyncio.to_thread(extract_article, url)
            if article is None:
                skipped += 1
                unfetched += 1
                read[url] = time.time()
                continue

            outcome, count, removed = await _store_article(url, article, creator)
            ingested += count
            replaced += removed
            left_out += outcome == "removed"
            skipped += outcome in ("skipped", "removed")
            extracted += outcome not in ("skipped", "removed")
            failed += outcome == "failed"
            if outcome != "failed":
                read[url] = time.time()
    except RecordUnavailable as exc:
        raise RecordUnavailable(
            f"The scrape stopped at {url}, and what was stored before that stays. {exc}") from exc
    finally:
        # Also when the run is stopped, so that the next one carries on.
        await asyncio.to_thread(_record_progress, creator, read)

    summary = {
        "source": name,
        "discovered": discovered,
        "extracted": extracted,
        "ingested": ingested,
        "skipped": skipped,
        "failed": failed,
        "unfetched": unfetched,
        "removed": left_out,
        "replaced": replaced,
    }
    logger.info("Scrape complete for %s: %s", name, summary)
    return summary
