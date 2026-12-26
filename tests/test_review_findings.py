"""Gaps found by independent review of the remediation diff."""
import asyncio
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi import HTTPException

from forge.api.routes import dashboard
from forge.api.routes.ingest import BlogScrapeRequest, trigger_blog_scrape
from forge.core.sync import DataSync
from forge.graph.engine import GraphEngine
from forge.graph.store import GraphStore
from forge.ingest.blog_scraper import _seen_hashes
from forge.ingest.document_loader import load_pdf
from forge.ingest.pii_scrubber import scrub_pii
from forge.workers.scrape_worker import run_scrape

_SOURCE = {"url": "https://b.example", "name": "B", "creator": "b"}
_REQUEST = BlogScrapeRequest(**_SOURCE)


async def _scrape_route(urls, article):
    _seen_hashes.clear()
    with patch("forge.ingest.blog_scraper.SCRAPE_REQUEST_DELAY", 0), \
         patch("forge.ingest.blog_scraper.discover_articles", return_value=urls), \
         patch("forge.ingest.blog_scraper.extract_article", return_value=article), \
         patch("forge.ingest.blog_scraper.ingest_chunks", new_callable=AsyncMock, return_value=9):
        return await trigger_blog_scrape(_REQUEST)


class TestBlogThatFetchesNothing:
    @pytest.mark.asyncio
    @pytest.mark.parametrize("urls", [[], ["u1", "u2"]], ids=["none-found", "all-fetches-fail"])
    async def test_is_an_error(self, urls):
        with patch("forge.api.routes.events.publish_event") as publish, \
             pytest.raises(HTTPException) as error:
            await _scrape_route(urls, article=None)
        assert error.value.status_code == 502
        publish.assert_not_called()

    @pytest.mark.asyncio
    async def test_already_stored_articles_are_still_success(self, nothing_stored):
        article = {"title": "t", "text": "words " * 50}
        await _scrape_route(["u1"], article)
        with patch("forge.ingest.blog_scraper.SCRAPE_REQUEST_DELAY", 0), \
             patch("forge.ingest.blog_scraper.discover_articles", return_value=["u1"]), \
             patch("forge.ingest.blog_scraper.compare_stored",
                   AsyncMock(return_value=(set(), set()))), \
             patch("forge.ingest.blog_scraper.extract_article", return_value=article):
            result = await trigger_blog_scrape(_REQUEST)
        _seen_hashes.clear()
        assert result["skipped"] == 1 and result["ingested"] == 0


@pytest.mark.asyncio
async def test_conversation_with_no_parsable_messages_is_rejected():
    from forge.api.routes.ingest import upload_conversation

    upload = SimpleNamespace(filename="c.jsonl", read=AsyncMock(return_value=b'{"type":"summary"}'))
    with patch("forge.api.routes.events.publish_event") as publish, \
         pytest.raises(HTTPException) as error:
        await upload_conversation(file=upload, creator="c", title="", fmt=None)
    assert error.value.status_code == 400
    publish.assert_not_called()


class TestPiiScrubCannotStallTheServer:
    def test_long_dotted_text_is_scanned_in_linear_time(self):
        text = "a." * 100_000
        start = time.perf_counter()
        scrub_pii(text)
        assert time.perf_counter() - start < 1.0

    def test_addresses_are_still_redacted(self):
        text, counts = scrub_pii("mail first.last+tag@sub.example.co.uk today")
        assert text == "mail [REDACTED] today"
        assert counts == {"email": 1}


@pytest.mark.asyncio
async def test_counting_chunks_per_expert_runs_off_the_loop():
    on_loop: list[bool] = []

    def count(name):
        try:
            asyncio.get_running_loop()
            on_loop.append(True)
        except RuntimeError:
            on_loop.append(False)
        return 3

    engine = MagicMock()
    engine.get_all_experts.return_value = [
        SimpleNamespace(id="1", name="A", description=None, created_at="x", metadata={})
    ]
    engine.store.get_edges_for_node.return_value = []
    with patch("forge.api.main.get_graph_engine", return_value=engine), \
         patch("forge.core.qdrant_client.count_chunks_for_expert", count):
        result = await dashboard.list_experts()
    assert on_loop == [False]
    assert result["experts"][0]["chunk_count"] == 3


def test_failed_graph_save_is_retried_on_the_next_ingest(tmp_path):
    engine = GraphEngine(GraphStore(data_dir=str(tmp_path)))
    sync = DataSync(engine)
    with patch("pandas.DataFrame.to_parquet", side_effect=OSError("disk full")), \
         pytest.raises(OSError):
        sync.register_expert("Ada")

    sync.register_expert("Ada")

    assert GraphEngine(GraphStore(data_dir=str(tmp_path))).has_expert("Ada")


@pytest.mark.asyncio
async def test_scheduled_scrape_reports_storage_failures():
    summary = {"discovered": 2, "ingested": 0, "failed": 2}
    with patch("forge.workers.scrape_worker.load_sources", return_value=[_SOURCE]), \
         patch("forge.workers.scrape_worker.scrape_blog", new_callable=AsyncMock, return_value=summary):
        result = await run_scrape()
    assert result["total_failed"] == 2


def test_pdfs_are_never_parsed_concurrently(tmp_path):
    # Parsing is memory hungry, so one reader process at a time.
    pdf = tmp_path / "a.pdf"
    pdf.write_bytes(b"%PDF")
    active, peak, guard = 0, 0, threading.Lock()

    def run_reader(command, **options):
        nonlocal active, peak
        with guard:
            active += 1
            peak = max(peak, active)
        time.sleep(0.05)
        with guard:
            active -= 1
        return subprocess.CompletedProcess(command, 0, stdout=b'\n{"text": ""}')

    with patch("subprocess.run", run_reader):
        with ThreadPoolExecutor(4) as pool:
            list(pool.map(load_pdf, [str(pdf)] * 4))
    assert peak == 1
