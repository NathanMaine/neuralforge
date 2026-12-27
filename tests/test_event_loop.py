"""Slow synchronous work must not run on the server's event loop."""
import asyncio
import io
from unittest.mock import AsyncMock, patch

import httpx
import pytest
from fastapi import UploadFile

from forge.api.main import app
from forge.api.routes import proxy
from forge.api.routes.ingest import upload_document
from forge.core.sync import DataSync
from forge.graph.engine import GraphEngine
from forge.graph.store import GraphStore
from forge.ingest.blog_scraper import _seen_hashes, scrape_blog
from forge.ingest.upserter import ingest_chunks
from forge.mcp import tools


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
            file=UploadFile(io.BytesIO(b"x"), filename="a.pdf"), creator="c", title="",
            withdrawn=None, replace=False, restore=False,
        )
    assert calls == [False]


def _qdrant(calls: list):
    """Stand in for Qdrant's HTTP calls, noting which thread each one ran on."""
    def fake(path, **kwargs):
        calls.append(_on_event_loop())
        if path.endswith("/points/count"):
            result = {"count": 1}
        elif path.endswith("/points/search"):
            result = []
        else:
            result = {"status": "green", "points_count": 1}
        return httpx.Response(200, json={"result": result}, request=httpx.Request("GET", "http://q"))

    return patch.multiple("forge.core.qdrant_client", _get=fake, _post=fake)


@pytest.fixture
def engine(tmp_path):
    engine = GraphEngine(GraphStore(data_dir=str(tmp_path / "graph")))
    DataSync(engine).register_expert("Ada")
    embed = AsyncMock(return_value=[0.0])
    with patch("forge.api.main.get_graph_engine", return_value=engine), \
         patch("forge.api.main.get_guardrails_engine", return_value=None), \
         patch("forge.api.main._answers", AsyncMock(return_value=True)), \
         patch("forge.core.embeddings.get_embedding", embed):
        yield engine


@pytest.mark.parametrize("method, url, body", [
    ("GET", "/health", None),
    ("GET", "/api/dashboard", None),
    ("GET", "/api/expert/ada", None),
    ("GET", "/api/search?q=memory+use&layers=3", None),
    ("POST", "/v1/chat/completions", {"messages": [{"role": "user", "content": "memory use"}]}),
])
@pytest.mark.asyncio
async def test_a_request_never_calls_qdrant_on_the_loop(engine, method, url, body):
    calls: list[bool] = []
    answer = {"choices": [{"message": {"role": "assistant", "content": "ok"}}]}
    transport = httpx.ASGITransport(app=app)
    with _qdrant(calls), \
         patch.object(proxy.nim_client, "chat_completion", AsyncMock(return_value=answer)):
        async with httpx.AsyncClient(transport=transport, base_url="http://localhost") as client:
            response = await client.request(method, url, json=body)

    assert response.status_code == 200
    assert calls and not any(calls)


@pytest.mark.parametrize("tool", ["search_experts", "get_context"])
@pytest.mark.asyncio
async def test_an_mcp_tool_never_calls_qdrant_on_the_loop(engine, tool):
    calls: list[bool] = []
    with _qdrant(calls):
        await getattr(tools, tool)("memory use")

    assert calls and not any(calls)
