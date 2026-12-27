"""Odd or hostile input must not crash a request, leak data or pass for success."""
import asyncio
import base64
import json
import logging
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from forge import config
from forge.api.middleware.access import AccessMiddleware
from forge.api.routes import ingest
from forge.core import nim_client
from forge.core.errors import BackendUnavailable
from forge.guardrails import actions, rails
from forge.ingest import blog_scraper
from forge.mcp.server import handle_request


def _access_client() -> TestClient:
    app = FastAPI()
    app.add_middleware(AccessMiddleware)
    app.add_api_route("/api/data", lambda: {"ok": True}, methods=["GET", "POST"])
    return TestClient(app, base_url="http://localhost")


@pytest.mark.parametrize("key, method, headers, status", [
    ("k", "GET", {"Authorization": "Basic \u00e9t\u00e9".encode("latin-1")}, 401),
    ("k", "GET", {"Authorization": "Basic " + base64.b64encode(b"\xff\xfe").decode()}, 401),
    ("", "GET", {"Host": "[::1"}, 403),
    ("", "POST", {"Origin": "http://["}, 403),
])
def test_broken_headers_are_refused_not_crashed_on(monkeypatch, key, method, headers, status):
    monkeypatch.setattr(config, "API_KEY", key)
    assert _access_client().request(method, "/api/data", headers=headers).status_code == status


def test_one_broken_link_does_not_abort_blog_discovery():
    page = MagicMock(ok=True, status_code=200, text='<a href="http://[">x</a><a href="/blog/good">y</a>')
    with patch.object(blog_scraper.requests, "get", return_value=page):
        found = blog_scraper._discover_crawl("http://example.com")
    assert found == ["http://example.com/blog/good"]


@pytest.mark.parametrize("answer", [
    "According to Yann LeCun, graphs help.",
    "According to Jos\u00e9 Garc\u00eda, graphs help.",
    "According to Dr. Jane Doe, graphs help.",
    "Dr. Jane Doe argues that graphs help.",
    "John A. Smith suggests graphs help.",
    "Shaun O'Brien notes that graphs help.",
])
def test_known_experts_are_recognised_however_their_names_are_written(answer):
    experts = []
    for name in ("Yann LeCun", "Jos\u00e9 Garc\u00eda", "Jane Doe", "John A. Smith", "Shaun O'Brien"):
        expert = MagicMock()
        expert.name = name
        experts.append(expert)
    graph = MagicMock()
    graph.get_all_experts.return_value = experts
    with patch("forge.api.main.get_graph_engine", return_value=graph):
        assert asyncio.run(actions.find_unknown_experts(answer)) is False


@pytest.mark.parametrize("answer", [
    "According to \u00c9milie Zed, graphs help.",
    "Ada McFake argues that graphs help.",
    "We use Python. Zed Quux claims otherwise.",
])
def test_unknown_experts_are_still_caught(answer):
    graph = MagicMock()
    graph.get_all_experts.return_value = []
    with patch("forge.api.main.get_graph_engine", return_value=graph):
        assert asyncio.run(actions.find_unknown_experts(answer)) is True


def test_personal_data_in_a_filename_is_not_stored():
    app = FastAPI()
    app.include_router(ingest.router)
    store = AsyncMock(return_value=1)
    with patch.object(ingest, "ingest_chunks", store):
        response = TestClient(app).post(
            "/api/ingest/documents",
            files={"file": ("jane.doe@example.com 123-45-6789.txt", b"Some notes.", "text/plain")},
        )
    assert response.status_code == 200
    stored = store.await_args.kwargs["title"] + " " + store.await_args.kwargs["source"]
    assert "jane.doe@example.com" not in stored and "123-45-6789" not in stored


@pytest.mark.asyncio
async def test_a_rail_failure_does_not_log_what_the_model_server_said(caplog):
    engine = rails.GuardrailsEngine.__new__(rails.GuardrailsEngine)
    engine._rails = MagicMock()
    engine._rails.check_async = AsyncMock(side_effect=RuntimeError("bad input: my secret question"))
    with caplog.at_level(logging.ERROR), pytest.raises(BackendUnavailable):
        await engine._check([], MagicMock(value="input"))
    assert "secret question" not in caplog.text and "RuntimeError" in caplog.text


@pytest.mark.parametrize("tool, arguments", [
    ("search_experts", {"query": "x"}),
    ("get_context", {"query": "x"}),
])
@pytest.mark.asyncio
async def test_a_backend_outage_is_an_mcp_error(tool, arguments):
    with patch("forge.core.embeddings.get_embedding", AsyncMock(return_value=None)), \
         patch("forge.api.main.get_graph_engine", return_value=None):
        response = await handle_request({
            "jsonrpc": "2.0", "id": 1, "method": "tools/call",
            "params": {"name": tool, "arguments": arguments},
        })
    assert response["result"]["isError"] is True


def _experts(*names):
    experts = []
    for name in names:
        expert = MagicMock()
        expert.name = name
        experts.append(expert)
    graph = MagicMock()
    graph.get_all_experts.return_value = experts
    return graph


@pytest.mark.parametrize("answer, warned", [
    ("According to Tim Dettmers's guide, quantize.", False),
    ("According to Tim Dettmers\u2019s guide, quantize.", False),
    ("According to NIST 800-171, encrypt.", False),
    ("According to RFC 9110, retry.", False),
    ("According to OWASP, escape output.", False),
    ("According to CUDA documentation, pin memory.", False),
    ("According to NIST Special Publication 800-53, log it.", False),
    ("OWASP Foundation recommends escaping.", False),
    ("According to John Doe's guide, quantize.", True),
    ("According to John SMITH, quantize.", True),
])
@pytest.mark.asyncio
async def test_standards_and_possessives_are_not_unknown_people(answer, warned):
    with patch("forge.api.main.get_graph_engine", return_value=_experts("Tim Dettmers")):
        assert await actions.find_unknown_experts(answer) is warned


def test_auto_capture_stores_no_personal_data_in_title_or_source():
    app = FastAPI()
    app.include_router(ingest.router)
    store = AsyncMock(return_value=1)
    with patch.object(ingest, "ingest_chunks", store):
        response = TestClient(app).post("/api/ingest/auto-capture", json={
            "messages": [{"role": "user", "content": "Some notes."}],
            "title": "Call with a.b@example.org",
            "source": "ticket 123-45-6789",
        })
    assert response.status_code == 200
    stored = store.await_args.kwargs["title"] + " " + store.await_args.kwargs["source"]
    assert "a.b@example.org" not in stored and "123-45-6789" not in stored


@pytest.mark.asyncio
async def test_a_blog_title_is_stored_without_personal_data(nothing_stored):
    store = AsyncMock(return_value=1)
    url = "https://example.com/posts/1700000000"
    article = {"title": "Ask a.b@example.org", "text": "Words. " * 50}
    with patch.object(blog_scraper, "discover_articles", return_value=[url]), \
         patch.object(blog_scraper, "extract_article", return_value=article), \
         patch.object(blog_scraper, "ingest_chunks", store), \
         patch.object(blog_scraper, "_seen_hashes", {}), \
         patch.object(blog_scraper, "SCRAPE_REQUEST_DELAY", 0):
        await blog_scraper.scrape_blog({"url": "https://example.com", "name": "x", "creator": "c"})

    assert "a.b@example.org" not in store.await_args.kwargs["title"]
    assert store.await_args.kwargs["source"] == url  # the address stays usable


@pytest.mark.asyncio
async def test_a_model_server_error_body_is_not_logged(caplog):
    def refuse(request):
        return httpx.Response(400, json={"error": "bad input: my secret question"})

    client = httpx.AsyncClient(transport=httpx.MockTransport(refuse))
    with patch.object(nim_client.httpx, "AsyncClient", return_value=client), \
         caplog.at_level(logging.DEBUG), pytest.raises(nim_client.ModelRefused):
        await nim_client.chat_completion([{"role": "user", "content": "q"}])

    assert "secret question" not in caplog.text and "400" in caplog.text


def test_the_guardrails_library_cannot_log_message_text(caplog):
    with caplog.at_level(logging.DEBUG):
        for name in ("rails.llm.llmrails", "llm.call", "colang.v1_0.runtime.runtime"):
            logging.getLogger(f"nemoguardrails.{name}").error("User message: my secret question")

    assert "secret question" not in caplog.text


@pytest.mark.parametrize("path, body", [
    ("/api/ingest/auto-capture", '{"messages": [], "creator": "\\ud800"}'),
    ("/api/ingest/blog", '{"url": "u", "name": "n", "creator": "c", "max_articles": NaN}'),
])
def test_a_refusal_can_show_what_json_cannot_carry(path, body):
    """The usual reply repeats the bad value, which made it fail with a 500."""
    from forge.api.main import app

    answer = TestClient(app, raise_server_exceptions=False).post(
        path, content=body, headers={"Content-Type": "application/json"})
    assert answer.status_code == 422
    assert answer.json()["detail"][0]["loc"][0] == "body"
    json.loads(answer.text, parse_constant=pytest.fail)
