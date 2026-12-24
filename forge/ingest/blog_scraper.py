"""Blog scraper with multi-strategy discovery and trafilatura extraction.

Discovers articles via sitemap, RSS, and link-crawl strategies,
extracts clean text with trafilatura, scrubs PII, and ingests
via the batch upserter (Triton).
"""
import asyncio
import json
import logging
import os
import re
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Optional
from urllib.parse import urljoin, urlparse

import requests

from forge.config import DATA_DIR, SCRAPE_REQUEST_DELAY, SCRAPE_REQUEST_TIMEOUT
from forge.core.utils import content_hash, now_iso
from forge.ingest.chunker import chunk_text
from forge.ingest.pii_scrubber import scrub_pii
from forge.ingest.url_guard import safe_get
from forge.ingest.upserter import ingest_chunks

logger = logging.getLogger(__name__)

_SOURCES_PATH = Path(DATA_DIR) / "sources.json"
# Where sources were kept before; read until the first save under DATA_DIR.
_OLD_SOURCES_PATH = Path(__file__).parent / "sources.json"

# What one discovery reads, however many files a site names.
_MAX_SITEMAPS = 500
_MAX_URLS = 50_000  # kept by each strategy; the most one sitemap file may list
_MAX_ADDRESS = 2048  # a sitemap address is shorter than this
_MAX_ROBOTS_CHARS = 500 * 1024  # RFC 9309 asks crawlers to read at least this

# ---- User-Agent for polite scraping ----
_HEADERS = {
    "User-Agent": "NeuralForge/1.0 (Knowledge Graph Builder)",
}


# ---------------------------------------------------------------------------
# Source management
# ---------------------------------------------------------------------------


def load_sources() -> list[dict]:
    """Load configured blog sources from sources.json.

    Returns
    -------
    list[dict]
        Each dict has at least ``url``, ``name``, and ``creator`` keys.
    """
    path = _SOURCES_PATH if _SOURCES_PATH.exists() else _OLD_SOURCES_PATH
    if not path.exists():
        return []
    try:
        with open(path, "r") as f:
            data = json.load(f)
        if not isinstance(data, list):
            logger.warning("sources.json is not a list, returning empty")
            return []
        return data
    except (json.JSONDecodeError, OSError) as exc:
        logger.warning("Failed to load sources.json: %s", exc)
        return []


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
    _SOURCES_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(_SOURCES_PATH, "w") as f:
        json.dump(sources, f, indent=2)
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

# Track hashes of fully stored articles to skip duplicates
_seen_hashes: set[str] = set()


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
        Maximum number of articles to process per run.

    Returns
    -------
    dict
        Summary with ``source``, ``discovered``, ``extracted``,
        ``ingested``, ``skipped``, ``unfetched`` (the part of ``skipped``
        that could not be fetched or extracted), and ``failed`` (articles
        not fully stored; they are retried on the next run) counts.
    """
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

    for url in article_urls[:max_articles]:
        # Polite delay
        await asyncio.sleep(SCRAPE_REQUEST_DELAY)

        # Extract
        article = await asyncio.to_thread(extract_article, url)
        if article is None:
            skipped += 1
            unfetched += 1
            continue

        # Dedup by content hash
        h = content_hash(article["text"])
        if h in _seen_hashes:
            skipped += 1
            logger.debug("Skipping duplicate article: %s", url)
            continue

        extracted += 1

        # PII scrub
        scrubbed_text, pii_counts = scrub_pii(article["text"])
        if pii_counts:
            logger.info("Scrubbed PII from %s: %s", url, pii_counts)

        # Chunk
        chunks = chunk_text(scrubbed_text)
        if not chunks:
            continue

        # Ingest via batch upserter
        count = await ingest_chunks(
            chunks=chunks,
            creator=creator,
            title=scrub_pii(article.get("title") or "")[0],
            source=url,
            source_type="blog",
        )
        ingested += count
        # Only a fully stored article counts as seen, so failures are retried.
        if count >= len(chunks):
            _seen_hashes.add(h)
        else:
            failed += 1
            logger.warning("Stored %d/%d chunks of %s", count, len(chunks), url)

    summary = {
        "source": name,
        "discovered": discovered,
        "extracted": extracted,
        "ingested": ingested,
        "skipped": skipped,
        "failed": failed,
        "unfetched": unfetched,
    }
    logger.info("Scrape complete for %s: %s", name, summary)
    return summary
