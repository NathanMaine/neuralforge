"""An ingest that stores nothing must not look like success, and retries must be safe."""
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from forge.ingest.blog_scraper import _seen_hashes, scrape_blog
from forge.ingest.upserter import ingest_chunks

_TEXT = "A sentence about retrieval augmented generation. " * 30


@pytest.fixture
def client():
    with patch("forge.api.main.GraphStore"), \
         patch("forge.api.main.GraphEngine"), \
         patch("forge.api.main.bootstrap_graph", return_value={"skipped": True}), \
         patch("forge.api.main.GuardrailsEngine"), \
         patch("forge.api.main.start_scheduler"), \
         patch("forge.api.main.stop_scheduler"):
        from forge.api.main import app
        with TestClient(app) as c:
            yield c


def _upload(client):
    return client.post(
        "/api/ingest/documents",
        files={"file": ("notes.txt", _TEXT.encode(), "text/plain")},
    )


def _capture(client):
    return client.post(
        "/api/ingest/auto-capture",
        json={"messages": [{"role": "user", "content": _TEXT}]},
    )


def _conversation(client):
    return client.post(
        "/api/ingest/conversations",
        files={"file": ("chat.md", f"## User\n{_TEXT}".encode(), "text/markdown")},
    )


class TestNothingStoredIsAnError:
    @pytest.mark.parametrize("call", [_upload, _capture])
    def test_chunk_routes(self, client, call):
        with patch("forge.api.routes.ingest.ingest_chunks", new_callable=AsyncMock, return_value=0):
            resp = call(client)
        assert resp.status_code == 502
        assert "Nothing was stored" in resp.json()["detail"]

    def test_conversation_route(self, client):
        with patch("forge.ingest.conversation_miner.ingest_chunks", new_callable=AsyncMock, return_value=0):
            resp = _conversation(client)
        assert resp.status_code == 502

    def test_blog_route(self, client):
        summary = {"source": "B", "discovered": 2, "extracted": 2, "ingested": 0, "skipped": 0, "failed": 2}
        with patch("forge.api.routes.ingest.scrape_blog", new_callable=AsyncMock, return_value=summary):
            resp = client.post("/api/ingest/blog", json={"url": "https://b.example", "name": "B", "creator": "b"})
        assert resp.status_code == 502

    def test_no_success_event_is_published(self, client):
        with patch("forge.api.routes.ingest.ingest_chunks", new_callable=AsyncMock, return_value=0), \
             patch("forge.api.routes.events.publish_event") as publish:
            _upload(client)
        publish.assert_not_called()

    def test_partial_store_succeeds_and_reports_the_shortfall(self, client):
        with patch("forge.api.routes.ingest.ingest_chunks", new_callable=AsyncMock, return_value=1):
            resp = _upload(client)
        body = resp.json()
        assert resp.status_code == 200
        assert body["failed"] == body["chunks"] - 1 > 0


@pytest.mark.usefixtures("nothing_stored")
class TestBlogRetry:
    @pytest.fixture(autouse=True)
    def clear_seen_hashes(self):
        _seen_hashes.clear()
        yield
        _seen_hashes.clear()

    @pytest.mark.asyncio
    async def test_article_that_failed_to_store_is_retried(self):
        article = {"url": "https://b.example/blog/1", "title": "T", "text": _TEXT, "extracted_at": "x"}
        source = {"url": "https://b.example", "name": "B", "creator": "b"}
        with patch("forge.ingest.blog_scraper.SCRAPE_REQUEST_DELAY", 0), \
             patch("forge.ingest.blog_scraper.discover_articles", return_value=[article["url"]]), \
             patch("forge.ingest.blog_scraper.extract_article", return_value=article), \
             patch("forge.ingest.blog_scraper.ingest_chunks", new_callable=AsyncMock) as ingest:
            ingest.return_value = 0
            first = await scrape_blog(source)
            ingest.return_value = 99
            second = await scrape_blog(source)

        assert first["failed"] == 1
        assert second["skipped"] == 0
        assert second["ingested"] == 99


class TestReingestIsIdempotent:
    @pytest.mark.asyncio
    async def test_same_content_gets_the_same_point_ids(self):
        with patch("forge.ingest.upserter.embeddings.get_embeddings_batch",
                   new_callable=AsyncMock, return_value=[[0.1], [0.2]]), \
             patch("forge.ingest.upserter.qdrant_client.upsert_points",
                   MagicMock(return_value=2)) as upsert:
            for _ in range(2):
                await ingest_chunks(["one", "two"], "alice", "T", "doc.txt")
            await ingest_chunks(["one", "two"], "bob", "T", "doc.txt")

        ids = [[p["id"] for p in c.args[0]] for c in upsert.call_args_list]
        assert ids[0] == ids[1]
        assert set(ids[0]).isdisjoint(ids[2])
        assert len(set(ids[0])) == 2
