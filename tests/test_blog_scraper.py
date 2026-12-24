"""Comprehensive tests for forge.ingest.blog_scraper -- 25+ tests.

All HTTP requests and trafilatura calls are mocked.
"""
import json
import os
from pathlib import Path
import pytest
from unittest.mock import AsyncMock, MagicMock, patch, mock_open

from forge.ingest.blog_scraper import (
    _discover_sitemap,
    _discover_rss,
    _discover_crawl,
    discover_articles,
    extract_article,
    scrape_blog,
    load_sources,
    add_source,
    _seen_hashes,
)


# ---------------------------------------------------------------------------
# Discovery -- sitemap
# ---------------------------------------------------------------------------


class TestDiscoverSitemap:
    """Tests for _discover_sitemap."""

    @patch("forge.ingest.blog_scraper.requests.get")
    def test_sitemap_basic(self, mock_get):
        """Finds URLs from a basic sitemap.xml."""
        mock_resp = MagicMock()
        mock_resp.ok = True
        mock_resp.text = """<?xml version="1.0"?>
        <urlset>
            <url><loc>https://blog.example.com/post-1</loc></url>
            <url><loc>https://blog.example.com/post-2</loc></url>
        </urlset>"""
        mock_get.return_value = mock_resp

        urls = _discover_sitemap("https://blog.example.com")
        assert len(urls) >= 2
        assert "https://blog.example.com/post-1" in urls

    @patch("forge.ingest.blog_scraper.requests.get")
    def test_sitemap_not_found(self, mock_get):
        """Returns empty list when sitemap is not found."""
        mock_resp = MagicMock()
        mock_resp.ok = False
        mock_get.return_value = mock_resp

        urls = _discover_sitemap("https://blog.example.com")
        assert urls == []

    @patch("forge.ingest.blog_scraper.requests.get")
    def test_sitemap_with_robots_txt(self, mock_get):
        """Discovers sitemap URL from robots.txt."""
        def side_effect(url, **kwargs):
            resp = MagicMock()
            if "robots.txt" in url:
                resp.ok = True
                resp.text = "Sitemap: https://blog.example.com/custom-sitemap.xml"
            elif "custom-sitemap" in url:
                resp.ok = True
                resp.text = "<urlset><url><loc>https://blog.example.com/article-1</loc></url></urlset>"
            else:
                resp.ok = False
            return resp

        mock_get.side_effect = side_effect
        urls = _discover_sitemap("https://blog.example.com")
        assert any("article-1" in u for u in urls)

    @patch("forge.ingest.blog_scraper.requests.get")
    def test_sitemap_request_error(self, mock_get):
        """Returns empty list on request error."""
        import requests
        mock_get.side_effect = requests.RequestException("Connection error")
        urls = _discover_sitemap("https://blog.example.com")
        assert urls == []


_BASE = "https://blog.example.com"


def _site(monkeypatch, pages: dict) -> list:
    """Serve *pages* in place of the network; return the addresses asked for."""
    asked = []

    def get(url, **_kwargs):
        asked.append(url)
        return MagicMock(ok=url in pages, text=pages.get(url, ""))

    monkeypatch.setattr("forge.ingest.blog_scraper.safe_get", get)
    return asked


def test_one_discovery_reads_a_bounded_number_of_sitemaps(monkeypatch, caplog):
    pages = {f"{_BASE}/sitemap.xml": "".join(
        f"<loc>{_BASE}/sitemap-{n}.xml</loc>" for n in range(1000))}
    pages.update({f"{_BASE}/sitemap-{n}.xml": f"<loc>{_BASE}/post-{n}</loc>"
                  for n in range(1000)})
    asked = _site(monkeypatch, pages)

    urls = _discover_sitemap(_BASE)

    assert len(asked) == 1 + 500  # robots.txt, then the sitemaps
    assert f"{_BASE}/post-0" in urls
    assert "limit" in caplog.text


def test_sitemaps_named_in_robots_txt_count_toward_the_same_limit(monkeypatch):
    robots = "".join(f"Sitemap: {_BASE}/s{n}.xml\n" for n in range(1000))
    asked = _site(monkeypatch, {f"{_BASE}/robots.txt": robots})

    _discover_sitemap(_BASE)

    assert len(asked) == 1 + 500


def test_years_of_monthly_sitemaps_are_all_read(monkeypatch):
    pages = {f"{_BASE}/sitemap.xml": "".join(
        f"<loc>{_BASE}/sitemap-{n}.xml</loc>" for n in range(120))}
    pages.update({f"{_BASE}/sitemap-{n}.xml": f"<loc>{_BASE}/post-{n}</loc>"
                  for n in range(120)})
    _site(monkeypatch, pages)

    assert len(_discover_sitemap(_BASE)) == 120


def test_a_sitemap_named_twice_is_read_once(monkeypatch):
    # /sitemap.xml often redirects to the index, and robots.txt names one too.
    index = "".join(f"<loc>{_BASE}/sitemap-{n}.xml</loc>" for n in range(3))
    pages = {f"{_BASE}/robots.txt": f"Sitemap: {_BASE}/sitemap-0.xml\n",
             f"{_BASE}/sitemap.xml": index, f"{_BASE}/sitemap_index.xml": index}
    pages.update({f"{_BASE}/sitemap-{n}.xml": f"<loc>{_BASE}/post-{n}</loc>"
                  for n in range(3)})
    asked = _site(monkeypatch, pages)

    urls = _discover_sitemap(_BASE)

    assert len(asked) == len(set(asked))
    assert urls == [f"{_BASE}/post-{n}" for n in range(3)]


def test_a_sitemap_index_named_twice_is_still_expanded(monkeypatch):
    # First met inside an index, where it is not expanded, then in robots.txt.
    _site(monkeypatch, {
        f"{_BASE}/robots.txt": f"Sitemap: {_BASE}/blog/sitemap.xml\n",
        f"{_BASE}/sitemap.xml": f"<loc>{_BASE}/blog/sitemap.xml</loc>",
        f"{_BASE}/blog/sitemap.xml": f"<loc>{_BASE}/blog/sitemap-1.xml</loc>",
        f"{_BASE}/blog/sitemap-1.xml": f"<loc>{_BASE}/post-1</loc>",
    })

    assert f"{_BASE}/post-1" in _discover_sitemap(_BASE)


def test_an_address_too_long_for_a_sitemap_is_not_kept(monkeypatch):
    # Otherwise the limits on how many addresses are kept do not bound memory.
    longest = f"{_BASE}/".ljust(2047, "a")
    too_long = longest + "a"
    _site(monkeypatch, {
        f"{_BASE}/sitemap.xml": f"<loc>{too_long}</loc><loc>{_BASE}/sitemap-1.xml</loc>",
        f"{_BASE}/sitemap-1.xml": f"<loc>{too_long}</loc><loc>{longest}</loc>",
    })

    assert _discover_sitemap(_BASE) == [longest]


def test_one_discovery_keeps_a_bounded_number_of_addresses(monkeypatch, caplog):
    listed = "".join(f"<loc>{_BASE}/post-{n}</loc>" for n in range(60_000))
    _site(monkeypatch, {f"{_BASE}/sitemap_index.xml": listed})  # the last one read

    assert len(_discover_sitemap(_BASE)) == 50_000
    assert "limit" in caplog.text


def test_a_sitemap_listed_by_an_index_keeps_a_bounded_number_of_addresses(monkeypatch, caplog):
    listed = "".join(f"<loc>{_BASE}/post-{n}</loc>" for n in range(60_000))
    _site(monkeypatch, {
        f"{_BASE}/sitemap_index.xml": f"<loc>{_BASE}/sitemap-1.xml</loc>",
        f"{_BASE}/sitemap-1.xml": listed,
    })

    assert len(_discover_sitemap(_BASE)) == 50_000
    assert "limit" in caplog.text


def test_a_repeated_address_takes_one_place_toward_the_limit(monkeypatch):
    # One file read under two spellings must not use up the room for the next.
    pages = "".join(f"<loc>{_BASE}/page-{n}</loc>" for n in range(30_000))
    _site(monkeypatch, {
        f"{_BASE}/robots.txt": f"Sitemap: {_BASE}/www.xml\nSitemap: {_BASE}/blog.xml\n",
        f"{_BASE}/sitemap.xml": pages,
        f"{_BASE}/www.xml": pages,
        f"{_BASE}/blog.xml": f"<loc>{_BASE}/post-1</loc>",
    })

    urls = _discover_sitemap(_BASE)

    assert f"{_BASE}/post-1" in urls
    assert len(urls) == 30_001


def test_no_more_sitemaps_are_asked_for_once_the_addresses_are_full(monkeypatch, caplog):
    full = "".join(f"<loc>{_BASE}/post-{n}</loc>" for n in range(50_000))
    asked = _site(monkeypatch, {
        f"{_BASE}/robots.txt": f"Sitemap: {_BASE}/later.xml\n",
        f"{_BASE}/sitemap.xml": full,
    })

    _discover_sitemap(_BASE)

    assert asked == [f"{_BASE}/robots.txt", f"{_BASE}/sitemap.xml"]
    assert "limit" in caplog.text


def test_an_index_is_not_read_further_once_the_addresses_are_full(monkeypatch):
    full = "".join(f"<loc>{_BASE}/post-{n}</loc>" for n in range(50_000))
    asked = _site(monkeypatch, {
        f"{_BASE}/sitemap.xml": f"<loc>{_BASE}/sitemap-1.xml</loc><loc>{_BASE}/sitemap-2.xml</loc>",
        f"{_BASE}/sitemap-1.xml": full,
    })

    _discover_sitemap(_BASE)

    assert f"{_BASE}/sitemap-2.xml" not in asked


def test_only_the_first_500_kib_of_robots_txt_is_read(monkeypatch):
    # RFC 9309 asks crawlers to read at least that much.
    padding = "# padding\n" * 60_000
    robots = f"Sitemap: {_BASE}/early.xml\n{padding}Sitemap: {_BASE}/late.xml\n"
    asked = _site(monkeypatch, {f"{_BASE}/robots.txt": robots})

    _discover_sitemap(_BASE)

    assert f"{_BASE}/early.xml" in asked
    assert f"{_BASE}/late.xml" not in asked


# ---------------------------------------------------------------------------
# Discovery -- RSS
# ---------------------------------------------------------------------------


def test_feeds_keep_a_bounded_number_of_addresses(monkeypatch, caplog):
    listed = "".join(f"<link>{_BASE}/post-{n}</link>" for n in range(60_000))
    asked = _site(monkeypatch, {f"{_BASE}/feed": listed})

    assert len(_discover_rss(_BASE)) == 50_000
    assert asked == [f"{_BASE}/feed"]  # the other feeds would add nothing
    assert "limit" in caplog.text


def test_an_atom_feed_keeps_a_bounded_number_of_addresses(monkeypatch):
    listed = "".join(f'<link href="{_BASE}/post-{n}"/>' for n in range(60_000))
    _site(monkeypatch, {f"{_BASE}/feed": listed})

    assert len(_discover_rss(_BASE)) == 50_000


def test_crawling_keeps_a_bounded_number_of_addresses(monkeypatch, caplog):
    links = "".join(f'<a href="/blog/{n}">x</a>' for n in range(60_000))
    _site(monkeypatch, {_BASE: links})

    assert len(_discover_crawl(_BASE)) == 50_000
    assert caplog.text.count("Stopped reading the links") == 1  # and it stops there


def test_feeds_and_links_drop_addresses_too_long_to_be_real(monkeypatch):
    longest = f"{_BASE}/blog/".ljust(2047, "a")
    too_long = longest + "a"
    _site(monkeypatch, {
        f"{_BASE}/feed": f'<link>{too_long}</link><link href="{too_long}"/><link>{longest}</link>',
        _BASE: f'<a href="{too_long}">x</a><a href="{longest}">x</a>',
    })

    assert _discover_rss(_BASE) == [longest]
    assert _discover_crawl(_BASE) == [longest]


class TestDiscoverRss:
    """Tests for _discover_rss."""

    @patch("forge.ingest.blog_scraper.requests.get")
    def test_rss_basic(self, mock_get):
        """Finds URLs from an RSS feed."""
        mock_resp = MagicMock()
        mock_resp.ok = True
        mock_resp.text = """<?xml version="1.0"?>
        <rss>
            <channel>
                <item><link>https://blog.example.com/rss-post-1</link></item>
                <item><link>https://blog.example.com/rss-post-2</link></item>
            </channel>
        </rss>"""
        mock_get.return_value = mock_resp

        urls = _discover_rss("https://blog.example.com")
        assert len(urls) >= 2

    @patch("forge.ingest.blog_scraper.requests.get")
    def test_rss_atom_feed(self, mock_get):
        """Finds URLs from Atom feed href attributes."""
        mock_resp = MagicMock()
        mock_resp.ok = True
        mock_resp.text = '''<feed>
            <entry>
                <link href="https://blog.example.com/atom-1" />
            </entry>
        </feed>'''
        mock_get.return_value = mock_resp

        urls = _discover_rss("https://blog.example.com")
        assert any("atom-1" in u for u in urls)

    @patch("forge.ingest.blog_scraper.requests.get")
    def test_rss_not_found(self, mock_get):
        """Returns empty list when no feeds found."""
        mock_resp = MagicMock()
        mock_resp.ok = False
        mock_get.return_value = mock_resp

        urls = _discover_rss("https://blog.example.com")
        assert urls == []


# ---------------------------------------------------------------------------
# Discovery -- crawl
# ---------------------------------------------------------------------------


class TestDiscoverCrawl:
    """Tests for _discover_crawl."""

    @patch("forge.ingest.blog_scraper.requests.get")
    def test_crawl_finds_blog_links(self, mock_get):
        """Discovers blog links from homepage."""
        mock_resp = MagicMock()
        mock_resp.ok = True
        mock_resp.text = '''<html><body>
            <a href="/blog/first-post">First</a>
            <a href="/blog/second-post">Second</a>
            <a href="/about">About</a>
        </body></html>'''
        mock_get.return_value = mock_resp

        urls = _discover_crawl("https://blog.example.com")
        assert len(urls) == 2
        assert all("/blog/" in u for u in urls)

    @patch("forge.ingest.blog_scraper.requests.get")
    def test_crawl_year_pattern(self, mock_get):
        """Discovers URLs with year patterns."""
        mock_resp = MagicMock()
        mock_resp.ok = True
        mock_resp.text = '''<html><body>
            <a href="/2024/01/great-post">Great Post</a>
            <a href="/contact">Contact</a>
        </body></html>'''
        mock_get.return_value = mock_resp

        urls = _discover_crawl("https://blog.example.com")
        assert len(urls) == 1
        assert "/2024/" in urls[0]

    @patch("forge.ingest.blog_scraper.requests.get")
    def test_crawl_filters_external_links(self, mock_get):
        """External links are excluded."""
        mock_resp = MagicMock()
        mock_resp.ok = True
        mock_resp.text = '''<html><body>
            <a href="https://other.com/blog/post">External</a>
            <a href="/blog/local">Local</a>
        </body></html>'''
        mock_get.return_value = mock_resp

        urls = _discover_crawl("https://blog.example.com")
        assert len(urls) == 1
        assert "blog.example.com" in urls[0]

    @patch("forge.ingest.blog_scraper.requests.get")
    def test_crawl_page_down(self, mock_get):
        """Returns empty list when page is unreachable."""
        mock_resp = MagicMock()
        mock_resp.ok = False
        mock_get.return_value = mock_resp

        urls = _discover_crawl("https://blog.example.com")
        assert urls == []


# ---------------------------------------------------------------------------
# discover_articles (unified)
# ---------------------------------------------------------------------------


class TestDiscoverArticles:
    """Tests for discover_articles."""

    @patch("forge.ingest.blog_scraper._discover_crawl", return_value=["https://a.com/blog/1"])
    @patch("forge.ingest.blog_scraper._discover_rss", return_value=["https://a.com/blog/2"])
    @patch("forge.ingest.blog_scraper._discover_sitemap", return_value=["https://a.com/blog/3"])
    def test_auto_strategy_merges(self, mock_sm, mock_rss, mock_crawl):
        """Auto strategy merges results from all strategies."""
        urls = discover_articles("https://a.com", strategy="auto")
        assert len(urls) == 3

    @patch("forge.ingest.blog_scraper._discover_crawl", return_value=["https://a.com/blog/1"])
    @patch("forge.ingest.blog_scraper._discover_rss", return_value=["https://a.com/blog/1"])
    @patch("forge.ingest.blog_scraper._discover_sitemap", return_value=["https://a.com/blog/1"])
    def test_deduplication(self, mock_sm, mock_rss, mock_crawl):
        """Duplicate URLs are removed."""
        urls = discover_articles("https://a.com", strategy="auto")
        assert len(urls) == 1

    @patch("forge.ingest.blog_scraper._discover_sitemap", return_value=["https://a.com/1"])
    def test_sitemap_strategy(self, mock_sm):
        """Sitemap-only strategy calls sitemap discovery."""
        urls = discover_articles("https://a.com", strategy="sitemap")
        assert len(urls) == 1
        mock_sm.assert_called_once()

    @patch("forge.ingest.blog_scraper._discover_rss", return_value=["https://a.com/1"])
    def test_rss_strategy(self, mock_rss):
        """RSS-only strategy calls RSS discovery."""
        urls = discover_articles("https://a.com", strategy="rss")
        assert len(urls) == 1
        mock_rss.assert_called_once()

    @patch("forge.ingest.blog_scraper._discover_crawl", return_value=["https://a.com/1"])
    def test_crawl_strategy(self, mock_crawl):
        """Crawl-only strategy calls crawl discovery."""
        urls = discover_articles("https://a.com", strategy="crawl")
        assert len(urls) == 1
        mock_crawl.assert_called_once()

    @patch("forge.ingest.blog_scraper._discover_crawl", return_value=[])
    @patch("forge.ingest.blog_scraper._discover_rss", return_value=[])
    @patch("forge.ingest.blog_scraper._discover_sitemap", return_value=[])
    def test_unknown_strategy_falls_back(self, mock_sm, mock_rss, mock_crawl):
        """Unknown strategy falls back to auto."""
        urls = discover_articles("https://a.com", strategy="unknown_stuff")
        assert urls == []
        # All three should have been called (auto fallback)
        mock_sm.assert_called()
        mock_rss.assert_called()
        mock_crawl.assert_called()

    @patch("forge.ingest.blog_scraper._discover_sitemap")
    def test_trailing_slash_stripped(self, mock_sm):
        """Trailing slashes on URLs are normalized."""
        mock_sm.return_value = [
            "https://a.com/blog/1/",
            "https://a.com/blog/1",
        ]
        urls = discover_articles("https://a.com/", strategy="sitemap")
        assert len(urls) == 1


# ---------------------------------------------------------------------------
# extract_article
# ---------------------------------------------------------------------------


class TestExtractArticle:
    """Tests for extract_article."""

    @patch("forge.ingest.blog_scraper.requests.get")
    def test_extract_success(self, mock_get):
        """Successful extraction returns article dict."""
        mock_resp = MagicMock()
        mock_resp.ok = True
        mock_resp.status_code = 200
        mock_resp.text = "<html><head><title>Test Title</title></head><body><p>Article content here.</p></body></html>"
        mock_get.return_value = mock_resp

        with patch("trafilatura.extract", return_value="Article content here."):
            with patch("trafilatura.extract_metadata") as mock_meta:
                mock_meta_obj = MagicMock()
                mock_meta_obj.title = "Test Title"
                mock_meta.return_value = mock_meta_obj

                result = extract_article("https://blog.example.com/post-1")

        assert result is not None
        assert result["text"] == "Article content here."
        assert result["title"] == "Test Title"
        assert result["url"] == "https://blog.example.com/post-1"
        assert "extracted_at" in result

    @patch("forge.ingest.blog_scraper.requests.get")
    def test_extract_http_error(self, mock_get):
        """Returns None on HTTP error."""
        mock_resp = MagicMock()
        mock_resp.ok = False
        mock_resp.status_code = 404
        mock_get.return_value = mock_resp

        result = extract_article("https://blog.example.com/missing")
        assert result is None

    @patch("forge.ingest.blog_scraper.requests.get")
    def test_extract_empty_content(self, mock_get):
        """Returns None when trafilatura extracts no text."""
        mock_resp = MagicMock()
        mock_resp.ok = True
        mock_resp.text = "<html></html>"
        mock_get.return_value = mock_resp

        with patch("trafilatura.extract", return_value=None):
            result = extract_article("https://blog.example.com/empty")

        assert result is None

    @patch("forge.ingest.blog_scraper.requests.get")
    def test_extract_request_exception(self, mock_get):
        """Returns None on request exception."""
        import requests
        mock_get.side_effect = requests.RequestException("timeout")
        result = extract_article("https://blog.example.com/timeout")
        assert result is None


# ---------------------------------------------------------------------------
# scrape_blog (full pipeline)
# ---------------------------------------------------------------------------


class TestScrapeBlog:
    """Tests for scrape_blog."""

    @pytest.fixture(autouse=True)
    def clear_seen_hashes(self):
        """Clear the dedup set before each test."""
        _seen_hashes.clear()
        yield
        _seen_hashes.clear()

    @pytest.mark.asyncio
    @patch("forge.ingest.blog_scraper.ingest_chunks", new_callable=AsyncMock, return_value=3)
    @patch("forge.ingest.blog_scraper.extract_article")
    @patch("forge.ingest.blog_scraper.discover_articles")
    @patch("forge.ingest.blog_scraper.asyncio.sleep", new_callable=AsyncMock)
    async def test_full_pipeline(self, mock_sleep, mock_discover, mock_extract, mock_ingest):
        """Full pipeline discovers, extracts, and ingests."""
        mock_discover.return_value = ["https://a.com/blog/1"]
        mock_extract.return_value = {
            "url": "https://a.com/blog/1",
            "title": "Test Post",
            "text": "Some article content about machine learning. " * 20,
            "extracted_at": "2024-01-01T00:00:00",
        }

        source = {"url": "https://a.com", "name": "Test Blog", "creator": "alice"}
        result = await scrape_blog(source)

        assert result["source"] == "Test Blog"
        assert result["discovered"] == 1
        assert result["extracted"] == 1
        assert result["ingested"] == 3

    @pytest.mark.asyncio
    @patch("forge.ingest.blog_scraper.discover_articles", return_value=[])
    async def test_no_articles_discovered(self, mock_discover):
        """Returns zeros when no articles are discovered."""
        source = {"url": "https://empty.com", "name": "Empty", "creator": "bob"}
        result = await scrape_blog(source)

        assert result["discovered"] == 0
        assert result["extracted"] == 0
        assert result["ingested"] == 0

    @pytest.mark.asyncio
    @patch("forge.ingest.blog_scraper.extract_article", return_value=None)
    @patch("forge.ingest.blog_scraper.discover_articles", return_value=["https://a.com/1"])
    @patch("forge.ingest.blog_scraper.asyncio.sleep", new_callable=AsyncMock)
    async def test_extraction_failure_skipped(self, mock_sleep, mock_discover, mock_extract):
        """Failed extractions are counted as skipped."""
        source = {"url": "https://a.com", "name": "Test", "creator": "alice"}
        result = await scrape_blog(source)

        assert result["skipped"] == 1
        assert result["extracted"] == 0

    @pytest.mark.asyncio
    @patch("forge.ingest.blog_scraper.ingest_chunks", new_callable=AsyncMock, return_value=2)
    @patch("forge.ingest.blog_scraper.extract_article")
    @patch("forge.ingest.blog_scraper.discover_articles")
    @patch("forge.ingest.blog_scraper.asyncio.sleep", new_callable=AsyncMock)
    async def test_pii_scrubbing_applied(self, mock_sleep, mock_discover, mock_extract, mock_ingest):
        """PII is scrubbed before ingestion."""
        mock_discover.return_value = ["https://a.com/1"]
        mock_extract.return_value = {
            "url": "https://a.com/1",
            "title": "PII Post",
            "text": "Contact alice@example.com or call 555-123-4567. " * 20,
            "extracted_at": "2024-01-01",
        }

        source = {"url": "https://a.com", "name": "PII Blog", "creator": "alice"}
        await scrape_blog(source)

        # Check that ingested text has PII redacted
        call_args = mock_ingest.call_args
        chunks = call_args[1]["chunks"] if "chunks" in call_args[1] else call_args[0][0]
        for chunk in chunks:
            assert "alice@example.com" not in chunk
            assert "555-123-4567" not in chunk

    @pytest.mark.asyncio
    @patch("forge.ingest.blog_scraper.ingest_chunks", new_callable=AsyncMock, return_value=2)
    @patch("forge.ingest.blog_scraper.extract_article")
    @patch("forge.ingest.blog_scraper.discover_articles")
    @patch("forge.ingest.blog_scraper.asyncio.sleep", new_callable=AsyncMock)
    async def test_dedup_by_content_hash(self, mock_sleep, mock_discover, mock_extract, mock_ingest):
        """Duplicate content is skipped via content hash."""
        same_text = "Identical article content. " * 20
        mock_discover.return_value = ["https://a.com/1", "https://a.com/2"]
        mock_extract.return_value = {
            "url": "https://a.com/1",
            "title": "Post",
            "text": same_text,
            "extracted_at": "2024-01-01",
        }

        source = {"url": "https://a.com", "name": "Dup Blog", "creator": "alice"}
        result = await scrape_blog(source)

        assert result["extracted"] == 1
        assert result["skipped"] == 1


# ---------------------------------------------------------------------------
# Source management
# ---------------------------------------------------------------------------


class TestSourceManagement:
    """Tests for load_sources and add_source."""

    @patch("forge.ingest.blog_scraper._SOURCES_PATH")
    def test_load_empty_sources(self, mock_path):
        """Empty sources.json returns empty list."""
        mock_path.exists.return_value = True
        with patch("builtins.open", mock_open(read_data="[]")):
            sources = load_sources()
        assert sources == []

    @patch("forge.ingest.blog_scraper._SOURCES_PATH")
    def test_load_missing_file(self, mock_path):
        """Missing file returns empty list."""
        mock_path.exists.return_value = False
        sources = load_sources()
        assert sources == []

    @patch("forge.ingest.blog_scraper._SOURCES_PATH")
    def test_load_invalid_json(self, mock_path):
        """Invalid JSON returns empty list."""
        mock_path.exists.return_value = True
        with patch("builtins.open", mock_open(read_data="not json")):
            sources = load_sources()
        assert sources == []

    @patch("forge.ingest.blog_scraper._SOURCES_PATH")
    def test_load_non_list_json(self, mock_path):
        """Non-list JSON returns empty list."""
        mock_path.exists.return_value = True
        with patch("builtins.open", mock_open(read_data='{"key": "value"}')):
            sources = load_sources()
        assert sources == []

    def test_add_source(self, tmp_path):
        """add_source appends to sources.json."""
        sources_file = tmp_path / "sources.json"
        sources_file.write_text("[]")

        with patch("forge.ingest.blog_scraper._SOURCES_PATH", sources_file):
            entry = add_source(
                url="https://blog.example.com",
                name="Example Blog",
                creator="alice",
            )

        assert entry["url"] == "https://blog.example.com"
        assert entry["name"] == "Example Blog"
        assert entry["creator"] == "alice"
        assert "added_at" in entry

        # Verify it was persisted
        with patch("forge.ingest.blog_scraper._SOURCES_PATH", sources_file):
            loaded = load_sources()
        assert len(loaded) == 1
        assert loaded[0]["url"] == "https://blog.example.com"


def test_sources_are_kept_on_the_data_volume():
    # The package folder is part of the image, so a rebuild discards it.
    from forge import config
    from forge.ingest import blog_scraper

    assert blog_scraper._SOURCES_PATH == Path(config.DATA_DIR) / "sources.json"


def test_sources_saved_in_the_old_place_are_kept(tmp_path, monkeypatch):
    from forge.ingest import blog_scraper

    old = tmp_path / "old.json"
    old.write_text('[{"url": "https://a.example", "name": "A", "creator": "a"}]')
    monkeypatch.setattr(blog_scraper, "_SOURCES_PATH", tmp_path / "data" / "sources.json")
    monkeypatch.setattr(blog_scraper, "_OLD_SOURCES_PATH", old, raising=False)

    add_source(url="https://b.example", name="B", creator="b")

    assert [source["name"] for source in load_sources()] == ["A", "B"]
