"""Slow synchronous work must not run on the server's event loop."""
import asyncio
import io
from unittest.mock import AsyncMock, patch

import pytest
from fastapi import UploadFile

from forge.api.routes.ingest import upload_document
from forge.ingest.blog_scraper import _seen_hashes, scrape_blog
from forge.ingest.upserter import ingest_chunks


def _on_event_loop() -> bool:
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return False
    return True


def _recording(calls: list, result):
    def fake(*args, **kwargs):
        calls.append(_on_event_loop())
        return result

    return fake


@pytest.mark.asyncio
async def test_scrape_fetches_off_the_loop_and_waits_without_blocking():
    _seen_hashes.clear()
    calls: list[bool] = []
    article = {"url": "u", "title": "t", "text": "words " * 50, "extracted_at": "x"}
    ticks = 0

    async def ticker():
        nonlocal ticks
        while True:
            await asyncio.sleep(0.01)
            ticks += 1

    task = asyncio.create_task(ticker())
    with patch("forge.ingest.blog_scraper.SCRAPE_REQUEST_DELAY", 0.2), \
         patch("forge.ingest.blog_scraper.discover_articles", _recording(calls, ["u"])), \
         patch("forge.ingest.blog_scraper.extract_article", _recording(calls, article)), \
         patch("forge.ingest.blog_scraper.ingest_chunks", new_callable=AsyncMock, return_value=9):
        await scrape_blog({"url": "https://b.example", "creator": "b"})
    task.cancel()
    _seen_hashes.clear()

    assert calls == [False, False]
    assert ticks >= 5  # the loop kept running during the 0.2s politeness delay


@pytest.mark.asyncio
async def test_qdrant_upsert_runs_off_the_loop():
    calls: list[bool] = []
    with patch("forge.ingest.upserter.embeddings.get_embeddings_batch",
               new_callable=AsyncMock, return_value=[[0.1]]), \
         patch("forge.ingest.upserter.qdrant_client.upsert_points", _recording(calls, 1)), \
         patch("forge.ingest.upserter._register_expert"):
        await ingest_chunks(["one"], "alice", "T", "s")
    assert calls == [False]


@pytest.mark.asyncio
async def test_document_parsing_runs_off_the_loop():
    calls: list[bool] = []
    loaded = {"text": "some words to store", "title": "T", "metadata": {}}
    with patch("forge.api.routes.ingest.load_document", _recording(calls, loaded)), \
         patch("forge.api.routes.ingest.ingest_chunks", new_callable=AsyncMock, return_value=1):
        await upload_document(
            file=UploadFile(io.BytesIO(b"x"), filename="a.pdf"), creator="c", title=""
        )
    assert calls == [False]
