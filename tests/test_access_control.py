"""Who may call the API, and which URLs the server will fetch for them."""
import asyncio
import base64
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
import yaml
from fastapi import FastAPI
from fastapi.testclient import TestClient

from forge import config
from forge.api.middleware.access import AccessMiddleware
from forge.ingest import blog_scraper

ROOT = Path(__file__).resolve().parent.parent
KEY = "s3cret-key"


def _client(host: str = "localhost") -> TestClient:
    app = FastAPI()
    app.add_middleware(AccessMiddleware)
    for path in ("/", "/health", "/api/data"):
        app.add_api_route(path, lambda: {"ok": True}, methods=["GET", "POST"])
    return TestClient(app, base_url=f"http://{host}")


@pytest.fixture
def no_key(monkeypatch):
    monkeypatch.setattr(config, "API_KEY", "")
    monkeypatch.setattr(config, "ALLOWED_HOSTS", {"localhost", "127.0.0.1", "::1"})


@pytest.fixture
def with_key(monkeypatch):
    monkeypatch.setattr(config, "API_KEY", KEY)


@pytest.mark.parametrize("host", ["localhost:8090", "127.0.0.1:8090", "[::1]:8090"])
def test_localhost_needs_no_key(no_key, host):
    # TestClient cannot take an IPv6 base URL, so the header is set directly.
    assert _client().get("/api/data", headers={"Host": host}).status_code == 200


def test_other_host_names_are_refused_without_a_key(no_key):
    client = _client("rebound.attacker.example")
    assert client.get("/api/data").status_code == 403
    assert client.get("/health").status_code == 200


def test_cross_origin_write_is_refused(no_key):
    client = _client("localhost:8090")
    evil = {"Origin": "https://attacker.example"}
    assert client.post("/api/data", headers=evil).status_code == 403
    assert client.post("/api/data", headers={"Origin": "null"}).status_code == 403
    same = {"Origin": "http://localhost:8090"}
    assert client.post("/api/data", headers=same).status_code == 200


@pytest.mark.parametrize("headers", [
    {"Authorization": f"Bearer {KEY}"},
    {"X-API-Key": KEY},
    {"Authorization": "Basic " + base64.b64encode(f"any:{KEY}".encode()).decode()},
], ids=["bearer", "x-api-key", "browser-basic"])
def test_key_is_accepted_three_ways(with_key, headers):
    assert _client("10.0.0.5").get("/api/data", headers=headers).status_code == 200


@pytest.mark.parametrize("headers", [
    {}, {"X-API-Key": "wrong"}, {"Authorization": "Basic !!!notbase64"},
], ids=["none", "wrong", "garbled"])
def test_missing_or_wrong_key_is_401(with_key, headers):
    response = _client().get("/", headers=headers)
    assert response.status_code == 401
    assert response.headers["www-authenticate"].startswith("Basic")
    assert _client().get("/health").status_code == 200


def test_app_uses_the_middleware():
    from forge.api.main import app

    assert AccessMiddleware in [m.cls for m in app.user_middleware]


def test_refuses_to_start_open_to_the_network_without_a_key(monkeypatch):
    from forge.api.main import app, lifespan

    monkeypatch.setattr(config, "BIND", "0.0.0.0")
    monkeypatch.setattr(config, "API_KEY", "")

    async def start():
        async with lifespan(app):
            pass

    with pytest.raises(RuntimeError, match="NEURALFORGE_API_KEY"):
        asyncio.run(start())


def test_compose_publishes_only_on_localhost_by_default():
    services = yaml.safe_load((ROOT / "docker-compose.yml").read_text())["services"]
    for name, service in services.items():
        for port in service.get("ports", []):
            prefix = "${NEURALFORGE_BIND:-127.0.0.1}:" if name == "neuralforge" else "127.0.0.1:"
            assert port.startswith(prefix), (name, port)
    environment = services["neuralforge"]["environment"]
    assert {"NEURALFORGE_BIND", "NEURALFORGE_API_KEY"} <= set(environment)


@pytest.mark.parametrize("url", [
    "http://127.0.0.1:6333/collections", "http://localhost/admin", "http://10.0.0.1/",
    "http://169.254.169.254/latest/meta-data/", "http://[::1]/", "http://[::ffff:127.0.0.1]/",
    "file:///etc/passwd",
])
def test_internal_urls_are_never_fetched(url):
    with patch.object(blog_scraper.requests, "get") as get:
        assert blog_scraper.extract_article(url) is None
    get.assert_not_called()


def test_redirect_to_an_internal_address_is_not_followed():
    redirect = MagicMock(ok=True, status_code=302, headers={"location": "http://127.0.0.1/x"})
    with patch.object(blog_scraper.requests, "get", return_value=redirect) as get:
        assert blog_scraper.extract_article("http://93.184.216.34/post") is None
    assert get.call_count == 1
    assert get.call_args.kwargs["allow_redirects"] is False


@pytest.mark.parametrize("path, body", [
    ("/api/ingest/blog", {"url": "http://127.0.0.1:6333", "name": "n", "creator": "x"}),
    ("/api/ingest/sources", {"url": "http://192.168.1.1", "name": "n", "creator": "x"}),
])
def test_routes_reject_internal_urls(path, body):
    from forge.api.routes.ingest import router

    app = FastAPI()
    app.include_router(router)
    with patch.object(blog_scraper, "add_source") as add:
        response = TestClient(app).post(path, json=body)

    assert response.status_code == 400
    add.assert_not_called()
