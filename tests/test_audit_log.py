"""The audit log says what happened to each request, and keeps no personal data."""
import asyncio
import json
import logging
from unittest.mock import AsyncMock, patch

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from forge import config
from forge.api.middleware import audit
from forge.api.routes import proxy
from forge.core import nim_client

BODY = {"messages": [{"role": "user", "content": "How do I wipe a drive?"}]}
TOKEN = b'data: {"choices": [{"delta": {"content": "Hi"}}]}\n\n'
ANSWER = {
    "choices": [{"message": {"role": "assistant", "content": "Purge it."}}],
    "usage": {"prompt_tokens": 900, "completion_tokens": 12},
}


@pytest.fixture
def entries():
    written: list[dict] = []
    with patch.object(audit, "_write_audit", written.append):
        yield written


@pytest.fixture
def client(entries):
    app = FastAPI()
    app.add_middleware(audit.AuditMiddleware)
    app.include_router(proxy.router)

    @app.get("/broken")
    async def broken():
        raise RuntimeError("my secret question")

    hit = {"expert": "NIST", "title": "T", "source": "s", "chunk_index": 0, "score": 0.9,
           "withdrawn": False, "text": "Purge it."}
    with patch("forge.api.main.get_guardrails_engine", return_value=None), \
         patch("forge.api.main.get_graph_engine", return_value=None), \
         patch("forge.core.embeddings.get_embedding", AsyncMock(return_value=[0.1])), \
         patch("forge.core.qdrant_client.search_candidates", return_value=[hit]):
        yield TestClient(app, raise_server_exceptions=False)


def _model(*chunks, **reply):
    real = httpx.AsyncClient
    response = reply or {"content": b"".join(chunks)}
    transport = httpx.MockTransport(lambda request: httpx.Response(200, **response))
    return patch.object(nim_client.httpx, "AsyncClient", lambda **kw: real(transport=transport, **kw))


def test_a_stream_that_breaks_is_not_logged_as_a_success(client, entries):
    with _model(TOKEN):  # no [DONE]
        client.post("/v1/chat/completions", json={**BODY, "stream": True})
    assert [(e["status"], e["error"]) for e in entries] == [(200, "model stream failed")]


def test_a_stream_that_completes_has_no_error(client, entries):
    with _model(TOKEN, b"data: [DONE]\n\n"):
        client.post("/v1/chat/completions", json={**BODY, "stream": True})
    assert [(e["status"], e["error"]) for e in entries] == [(200, None)]


@pytest.mark.asyncio
async def test_a_reader_who_leaves_mid_stream_is_recorded(entries):
    async def app(scope, receive, send):
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"Hi", "more_body": True})

    scope = {"type": "http", "method": "GET", "path": "/x", "query_string": b"", "headers": []}
    await audit.AuditMiddleware(app)(scope, AsyncMock(), AsyncMock())
    assert entries[0]["error"] == "client left"


def test_a_chat_entry_has_what_a_slow_or_poor_answer_needs(client, entries):
    with _model(json=ANSWER):
        client.post("/v1/chat/completions", json=BODY)

    chat = entries[0]["chat"]
    assert chat["model"] == config.NIM_MODEL
    assert (chat["passages"], chat["prompt_tokens"], chat["completion_tokens"]) == (1, 900, 12)
    assert chat["retrieval_ms"] >= 0 and chat["model_ms"] >= 0
    assert "wipe" not in json.dumps(entries)


def test_the_reply_the_entry_and_the_log_share_an_id(client, entries, caplog):
    seen: list[str] = []
    handler = logging.Handler()
    handler.addFilter(audit.add_request_id)
    handler.emit = lambda record: seen.append(record.request_id)
    log = logging.getLogger("forge.api.routes.proxy")
    log.addHandler(handler)
    try:
        with _model(json=ANSWER), caplog.at_level(logging.INFO):
            first = client.post("/v1/chat/completions", json=BODY)
            second = client.post("/v1/chat/completions", json=BODY)
    finally:
        log.removeHandler(handler)

    ids = [reply.headers["X-Request-ID"] for reply in (first, second)]
    assert ids[0] != ids[1]
    assert [entry["request_id"] for entry in entries] == ids
    assert set(seen) == set(ids)


def test_a_crash_is_logged_without_the_text_it_carries(client, entries):
    assert client.get("/broken").status_code == 500
    assert (entries[0]["status"], entries[0]["error"]) == (500, "RuntimeError")


def test_personal_data_in_a_search_is_masked(client, entries):
    client.get("/missing", params={"q": "mail jo.bloggs@example.com about 123-45-6789"})
    assert "bloggs" not in entries[0]["query"] and "6789" not in entries[0]["query"]
    assert "about" in entries[0]["query"]


@pytest.mark.parametrize("headers", [{}, {"X-NeuralForge-Bypass": "true"}], ids=["rag", "bypass"])
@pytest.mark.parametrize("stream", [False, True])
def test_every_chat_entry_names_the_model_its_time_and_its_tokens(client, entries, headers, stream):
    last = {"choices": [], "usage": ANSWER["usage"]}
    reply = [TOKEN, f"data: {json.dumps(last)}\n\ndata: [DONE]\n\n".encode()]
    with _model(*reply) if stream else _model(json=ANSWER):
        client.post("/v1/chat/completions", json={**BODY, "stream": stream}, headers=headers)

    chat = entries[0]["chat"]
    assert (chat["model"], chat["prompt_tokens"], chat["completion_tokens"]) == (config.NIM_MODEL, 900, 12)
    assert chat["model_ms"] >= 0


def test_a_client_that_leaves_before_the_answer_is_recorded(entries):
    async def leave():
        return {"type": "http.disconnect"}

    async def app(scope, receive, send):
        request = proxy.Request(scope, receive)
        await (await proxy._unless_abandoned(request, asyncio.sleep(5)))(scope, receive, send)

    scope = {"type": "http", "method": "POST", "path": "/x", "query_string": b"", "headers": []}
    asyncio.run(audit.AuditMiddleware(app)(scope, leave, AsyncMock()))
    assert (entries[0]["status"], entries[0]["error"]) == (499, "client left")


def test_a_feeds_token_or_password_is_not_logged(client, entries):
    client.delete("/missing", params={
        "creator": "Ada", "source": "https://jo:hunter2@example.com/feed?token=SECRET123"})
    assert "SECRET123" not in entries[0]["query"] and "hunter2" not in entries[0]["query"]
    assert "creator=Ada" in entries[0]["query"] and "example.com/feed" in entries[0]["query"]


@pytest.mark.parametrize("source", ["https://example.com/feed?token=abc+SECRET/x==",
                                    "https://example.com/feed?token=abc%23SECRET",
                                    "https://jo:abc+SECRET@example.com/feed"])
def test_a_token_that_was_not_encoded_is_not_logged(client, entries, source):
    client.delete(f"/missing?source={source}")
    assert "SECRET" not in entries[0]["query"] and "example.com/feed" in entries[0]["query"]


def test_personal_data_in_a_path_is_masked(client, entries):
    client.get("/api/experts/jo.bloggs@example.com")
    assert "bloggs" not in entries[0]["path"] and entries[0]["path"].startswith("/api/experts/")


def test_a_crash_can_be_matched_to_its_entry(client, entries):
    reply = client.get("/broken")
    assert reply.headers["X-Request-ID"] == entries[0]["request_id"]
    assert "secret" not in reply.text


@pytest.mark.asyncio
async def test_a_crash_after_the_reply_began_does_not_start_a_second_one(entries):
    async def app(scope, receive, send):
        await send({"type": "http.response.start", "status": 200, "headers": []})
        raise RuntimeError("late")

    scope = {"type": "http", "method": "GET", "path": "/x", "query_string": b"", "headers": []}
    sent = AsyncMock()
    with pytest.raises(RuntimeError):
        await audit.AuditMiddleware(app)(scope, AsyncMock(), sent)
    assert [call.args[0]["type"] for call in sent.call_args_list] == ["http.response.start"]
