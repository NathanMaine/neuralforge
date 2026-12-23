"""Odd or hostile input must not crash a request, leak data or pass for success."""
import asyncio
import base64
import logging
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from forge import config
from forge.api.middleware.access import AccessMiddleware
from forge.api.routes import ingest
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
