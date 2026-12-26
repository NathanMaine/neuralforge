"""A chat that is abandoned, refused or broken must say so and stop working."""
import asyncio
import json
import socket
import threading
import time
from unittest.mock import AsyncMock, patch

import httpx
import pytest
import uvicorn
from fastapi import FastAPI
from fastapi.testclient import TestClient

from forge import config
from forge.api.middleware import audit
from forge.api.routes import proxy, search
from forge.core import nim_client
from forge.core.errors import BackendUnavailable
from forge.layers.engine import get_context

BODY = {"messages": [{"role": "user", "content": "How do I wipe a drive?"}]}


def _app():
    app = FastAPI()
    app.add_middleware(audit.AuditMiddleware)
    app.include_router(proxy.router)
    app.include_router(search.router)
    return app


@pytest.fixture
def nothing_found():
    with patch("forge.api.main.get_guardrails_engine", return_value=None), \
         patch("forge.api.main.get_graph_engine", return_value=None), \
         patch("forge.core.embeddings.get_embedding", AsyncMock(return_value=[0.1])), \
         patch("forge.core.qdrant_client.search_candidates", return_value=[]):
        yield


@pytest.fixture
def server(nothing_found):
    """The app on a real socket: hanging up cannot be tried any other way."""
    running = uvicorn.Server(uvicorn.Config(_app(), port=0, log_level="error"))
    thread = threading.Thread(target=running.run, daemon=True)
    thread.start()
    while not running.started:
        time.sleep(0.01)
    yield running.servers[0].sockets[0].getsockname()[1]
    running.should_exit = True
    thread.join(5)


def _model(handler):
    real = httpx.AsyncClient
    return patch.object(nim_client.httpx, "AsyncClient",
                        lambda **kw: real(transport=httpx.MockTransport(handler), **kw))


@pytest.mark.parametrize("body, headers", [
    (BODY, ""),
    ({**BODY, "stream": True}, ""),
    (BODY, "X-NeuralForge-Bypass: true\r\n"),
])
def test_the_model_stops_when_the_client_hangs_up(server, body, headers):
    started, stopped = threading.Event(), threading.Event()

    async def slow(request):
        started.set()
        try:
            await asyncio.sleep(10)
        except asyncio.CancelledError:
            stopped.set()
            raise
        return httpx.Response(200, json={})

    payload = json.dumps(body)
    with _model(slow):
        with socket.create_connection(("127.0.0.1", server)) as client:
            client.sendall(
                f"POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n{headers}"
                f"Content-Type: application/json\r\nContent-Length: {len(payload)}\r\n\r\n{payload}"
                .encode())
            assert started.wait(5)
            assert not stopped.is_set()
        assert stopped.wait(3), "the model was still generating 3 s after the client left"


def test_an_answer_still_arrives_while_the_client_waits(server):
    async def model(request):
        await asyncio.sleep(0.2)
        return httpx.Response(200, json={"choices": [{"message": {"content": "Purge it."}}]})

    with _model(model):
        reply = httpx.post(f"http://127.0.0.1:{server}/v1/chat/completions", json=BODY, timeout=5)
    assert reply.json()["choices"][0]["message"]["content"] == "Purge it."


@pytest.mark.parametrize("status", [400, 413, 422])
@pytest.mark.parametrize("stream", [False, True])
def test_a_request_the_model_refuses_is_the_callers_error(nothing_found, stream, status):
    async def refusal():  # arrives after the headers, as it does from a real server
        yield b'{"error": {"message": "maximum context length is 8192 tokens"}}'

    with _model(lambda request: httpx.Response(status, content=refusal())):
        reply = TestClient(_app()).post("/v1/chat/completions", json={**BODY, "stream": stream})

    assert reply.status_code == 400
    assert reply.json()["error"]["code"] == "model_refused"
    assert "maximum context length" in reply.json()["error"]["message"]


@pytest.mark.parametrize("status", [401, 404, 429, 500])
def test_a_model_server_fault_is_not_blamed_on_the_caller(nothing_found, status):
    with _model(lambda request: httpx.Response(status, text="no")):
        assert TestClient(_app()).post("/v1/chat/completions", json=BODY).status_code == 502


@pytest.mark.asyncio
async def test_discovery_treats_a_refusal_as_no_answer():
    with _model(lambda request: httpx.Response(400, json={"message": "too long"})):
        assert await nim_client.classify_json("x") is None


@pytest.mark.asyncio
async def test_the_model_deadline_covers_the_whole_answer(monkeypatch):
    # Each piece arrives in time, so only a limit on the total ends this.
    async def trickle():
        for _ in range(100):
            await asyncio.sleep(0.05)
            yield b" "

    monkeypatch.setattr(config, "NIM_TIMEOUT", 0.3)
    started = time.monotonic()
    with _model(lambda request: httpx.Response(200, content=trickle())):
        assert await nim_client.chat_completion(BODY["messages"]) is None
    assert time.monotonic() - started < 2


@pytest.mark.asyncio
@pytest.mark.parametrize("layer", ["search_fn", "deep_search_fn"])
async def test_a_fault_inside_retrieval_is_reported(layer):
    with pytest.raises(BackendUnavailable, match="retrieval"):
        await get_context(query="q", **{layer: AsyncMock(side_effect=KeyError("bug"))})


def test_the_caller_learns_that_retrieval_broke(nothing_found):
    answer = {"choices": [{"message": {"role": "assistant", "content": "ok"}}]}
    with patch("forge.api.routes.proxy.rank_by_keywords", side_effect=KeyError("bug")), \
         _model(lambda request: httpx.Response(200, json=answer)):
        reply = TestClient(_app()).post("/v1/chat/completions", json=BODY)
    assert reply.status_code == 200
    assert reply.json()["neuralforge_provenance"]["retrieval_error"] == "retrieval unavailable"
