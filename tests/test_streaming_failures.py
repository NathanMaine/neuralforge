"""A streaming chat must never turn a model failure into an empty success."""
import json
from unittest.mock import MagicMock, patch

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from forge.api.routes.proxy import router
from forge.core import nim_client

CHUNK = {"choices": [{"delta": {"content": "Hi"}}]}
BODY = {"messages": [{"role": "user", "content": "Hello"}], "stream": True}
BYPASS = {"X-NeuralForge-Bypass": "true"}


def _app() -> TestClient:
    app = FastAPI()
    app.include_router(router)
    return TestClient(app)


def _nim(handler):
    """Route the NIM client's HTTP through *handler*."""
    real = httpx.AsyncClient

    def factory(**kwargs):
        return real(transport=httpx.MockTransport(handler), **kwargs)

    return patch.object(nim_client.httpx, "AsyncClient", factory)


def _sse(*lines: str) -> httpx.Response:
    return httpx.Response(200, content="".join(f"{line}\n\n" for line in lines).encode())


def _refused(request):
    raise httpx.ConnectError("refused", request=request)


@pytest.mark.parametrize("handler", [
    _refused,
    lambda request: httpx.Response(500, text="boom"),
    lambda request: _sse(),
], ids=["unreachable", "http-500", "empty-body"])
def test_failure_before_first_token_is_502(handler):
    with _nim(handler):
        response = _app().post("/v1/chat/completions", json=BODY, headers=BYPASS)

    assert response.status_code == 502
    assert response.json()["error"]["code"] == "nim_unavailable"


def test_truncated_stream_reports_an_error_and_no_done():
    with _nim(lambda request: _sse(f"data: {json.dumps(CHUNK)}")):
        response = _app().post("/v1/chat/completions", json=BODY, headers=BYPASS)

    assert response.status_code == 200
    assert '"content": "Hi"' in response.text
    assert '"type": "server_error"' in response.text
    assert "[DONE]" not in response.text


def test_complete_stream_ends_with_done_and_keeps_temperature():
    seen = MagicMock()

    def handler(request):
        seen(json.loads(request.content))
        return _sse(f"data: {json.dumps(CHUNK)}", "data: [DONE]")

    with _nim(handler):
        response = _app().post(
            "/v1/chat/completions", json={**BODY, "temperature": 0.1}, headers=BYPASS
        )

    assert response.text.endswith("data: [DONE]\n\n")
    assert seen.call_args.args[0]["temperature"] == 0.1
