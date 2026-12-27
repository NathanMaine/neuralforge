"""A retrieval backend that is down must not look like 'no results'."""
import json
from unittest.mock import AsyncMock, patch

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from forge import config
from forge.api.routes import proxy, search
from forge.core import embeddings, qdrant_client
from forge.mcp import tools

NO_VECTOR = patch.object(embeddings, "get_embedding", AsyncMock(return_value=None))
A_VECTOR = patch.object(embeddings, "get_embedding", AsyncMock(return_value=[0.1, 0.2]))
QDRANT_REFUSED = patch.object(
    qdrant_client.httpx, "post", side_effect=httpx.ConnectError("refused")
)
BODY = {"messages": [{"role": "user", "content": "What do graphs do?"}]}
ANSWER = {"choices": [{"message": {"role": "assistant", "content": "ok"}}]}


@pytest.fixture(autouse=True)
def _no_guardrails():
    """Other tests leave a mock engine behind in the app module."""
    with patch("forge.api.main.get_guardrails_engine", return_value=None):
        yield


def _app(router) -> TestClient:
    app = FastAPI()
    app.include_router(router)
    return TestClient(app)


@pytest.mark.parametrize("outage", [(NO_VECTOR,), (A_VECTOR, QDRANT_REFUSED)],
                         ids=["embeddings", "qdrant"])
def test_search_returns_503(outage):
    for patcher in outage:
        patcher.start()
    try:
        response = _app(search.router).get("/api/search", params={"q": "graphs"})
    finally:
        patch.stopall()

    assert response.status_code == 503
    assert "unavailable" in response.json()["detail"]


def test_missing_collection_is_just_empty():
    missing = httpx.Response(404, request=httpx.Request("POST", "http://qdrant"))
    with patch.object(qdrant_client.httpx, "post", return_value=missing):
        assert qdrant_client.search_vectors([0.1, 0.2]) == []
        assert qdrant_client.read_passages(["document"]) == []


def test_chat_answers_but_says_retrieval_failed():
    sent = AsyncMock(return_value=dict(ANSWER))
    with NO_VECTOR, patch("forge.core.nim_client.chat_completion", sent):
        response = _app(proxy.router).post("/v1/chat/completions", json=BODY)

    assert response.status_code == 200
    provenance = response.json()["neuralforge_provenance"]
    assert provenance["context_injected"] is False
    assert "unavailable" in provenance["retrieval_error"]
    assert sent.call_args.args[0] == BODY["messages"]


def test_streaming_chat_flags_the_failure_in_a_header():
    async def stream(*args, **kwargs):
        yield {"choices": [{"delta": {"content": "ok"}}]}

    with NO_VECTOR, patch("forge.core.nim_client.stream_completion", stream):
        response = _app(proxy.router).post(
            "/v1/chat/completions", json={**BODY, "stream": True}
        )

    assert response.headers["x-neuralforge-retrieval"] == "unavailable"


@pytest.mark.asyncio
async def test_mcp_search_reports_the_outage():
    with A_VECTOR, QDRANT_REFUSED:
        result = json.loads(await tools.search_experts("graphs"))
    assert "unavailable" in result["error"]
    with NO_VECTOR:
        context = json.loads(await tools.get_context("graphs"))
    assert "unavailable" in context["error"]


def test_health_is_degraded_when_qdrant_is_unreachable():
    from forge.api.main import app

    with patch("forge.core.qdrant_client.get_status", return_value="red"):
        body = TestClient(app).get("/health").json()
    assert body["status"] == "degraded"


@pytest.fixture
def servers():
    """Stand-ins for Triton and the model server; put a name in *down* to stop it."""
    down: set[str] = set()

    def respond(request):
        name = {"triton": "embeddings", "nim": "model"}[request.url.host]
        if name in down:
            raise httpx.ConnectError("refused", request=request)
        ready = {"embeddings": "/v2/health/ready", "model": "/v1/models"}[name]
        return httpx.Response(200 if request.url.path == ready else 404)

    real = httpx.AsyncClient
    with patch.object(config, "TRITON_URL", "http://triton"), \
         patch.object(config, "NIM_URL", "http://nim"), \
         patch("forge.core.qdrant_client.get_status", return_value="green"), \
         patch("forge.api.main.httpx.AsyncClient",
               lambda **kw: real(transport=httpx.MockTransport(respond), **kw)):
        yield down


def test_health_covers_every_backend_a_chat_needs(servers):
    from forge.api.main import app

    body = TestClient(app).get("/health").json()
    assert body["status"] == "healthy"
    assert body["services"]["embeddings"] == body["services"]["model"] == "up"


@pytest.mark.parametrize("name", ["embeddings", "model"])
def test_health_is_degraded_when_a_model_server_is_down(servers, name):
    from forge.api.main import app

    servers.add(name)
    body = TestClient(app).get("/health").json()
    assert body["status"] == "degraded"
    assert body["services"][name] == "down"


def test_status_of_a_fresh_install_is_not_red():
    missing = httpx.Response(404, request=httpx.Request("GET", "http://qdrant"))
    with patch.object(qdrant_client.httpx, "get", return_value=missing):
        assert qdrant_client.get_status() == "yellow"
