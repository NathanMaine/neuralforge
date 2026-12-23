"""Who may call the API, and which URLs the server will fetch for them."""
import asyncio
import base64
import socket
from pathlib import Path
from unittest.mock import MagicMock, patch

import httpx
import pytest
import requests
import yaml
from fastapi import FastAPI
from fastapi.testclient import TestClient

from forge import config
from forge.api.middleware.access import AccessMiddleware
from forge.ingest import blog_scraper, url_guard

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
    "http://2130706433/", "http://127.1/", "http://0x7f000001/", "http://0/",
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


@pytest.mark.parametrize("url", [
    # What urllib reads as the host is not what requests connects to.
    "http://127.0.0.1:6333\\@1.1.1.1/../../collections",
    "http://169.254.169.254\\@1.1.1.1/latest/meta-data/",
    "http://%31%32%37.0.0.1:6333/collections",
    "http://%6cocalhost/admin",
    "http://user:pw@127.0.0.1/",
    "http://1.1.1.1 @127.0.0.1/",
    "http:\\\\127.0.0.1/",
    "http://[",
])
def test_urls_that_hide_their_real_host_are_never_fetched(url):
    with patch.object(url_guard.requests, "get") as get:
        with pytest.raises(url_guard.BlockedURL):
            url_guard.safe_get(url)
    get.assert_not_called()


def _public(host):
    return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 0))]


@pytest.mark.parametrize("url, host, sent", [
    ("http://\u00df.example/", "xn--zca.example", "http://xn--zca.example/"),
    ("http://Example.COM/a post", "example.com", "http://example.com/a%20post"),
])
def test_the_name_checked_is_the_name_fetched(url, host, sent):
    with patch.object(url_guard, "_resolve", side_effect=_public) as resolve, \
         patch.object(url_guard.requests, "get", return_value=MagicMock(status_code=200)) as get:
        url_guard.safe_get(url)

    assert resolve.call_args.args[0] == host
    assert get.call_args.args[0] == sent


def test_a_name_that_does_not_resolve_is_not_fetched():
    with patch.object(url_guard, "_resolve", side_effect=socket.gaierror()), \
         patch.object(url_guard.requests, "get") as get:
        with pytest.raises(url_guard.BlockedURL):
            url_guard.safe_get("http://no-such-host.example/")
    get.assert_not_called()


def _redirecting_transport(location: str, seen: list):
    """An adapter send that answers the first request with a redirect to *location*."""
    def send(_adapter, request, **_kwargs):
        seen.append(request.url)
        response = requests.Response()
        response.status_code = 302 if len(seen) == 1 else 200
        response.headers["location"] = location
        response.url, response.request = request.url, request
        response._content, response._content_consumed = b"", True
        return response
    return send


@pytest.mark.parametrize("location", ["http://[", "/caf\udcff", "/\xe9"])
def test_an_unusable_redirect_is_refused_not_crashed_on(location):
    with patch.object(url_guard, "_resolve", side_effect=_public), \
         patch.object(requests.adapters.HTTPAdapter, "send", _redirecting_transport(location, [])):
        with pytest.raises(url_guard.BlockedURL):
            url_guard.safe_get("http://example.com/")


def test_a_redirect_with_non_ascii_characters_is_followed_as_sent():
    seen: list = []
    # http.client hands header bytes over as latin-1; sites send UTF-8.
    location = "/caf\u00e9".encode("utf-8").decode("latin-1")
    with patch.object(url_guard, "_resolve", side_effect=_public), \
         patch.object(requests.adapters.HTTPAdapter, "send", _redirecting_transport(location, seen)):
        url_guard.safe_get("http://example.com/")

    assert seen == ["http://example.com/", "http://example.com/caf%C3%A9"]


async def _get_from(address: str) -> int:
    """Status of a request from *address* that claims to be for localhost."""
    app = FastAPI()
    app.add_middleware(AccessMiddleware)
    app.add_api_route("/api/data", lambda: {"ok": True})
    transport = httpx.ASGITransport(app=app, client=(address, 50000))
    async with httpx.AsyncClient(transport=transport, base_url="http://localhost") as client:
        return (await client.get("/api/data")).status_code


@pytest.mark.parametrize("address, status", [
    ("127.0.0.1", 200), ("::1", 200), ("::ffff:127.0.0.1", 200),
    ("192.168.1.50", 403), ("203.0.113.9", 403), ("172.17.0.1", 403),
])
@pytest.mark.asyncio
async def test_a_forged_host_name_does_not_open_the_api(no_key, monkeypatch, address, status):
    # "uvicorn --host 0.0.0.0" or "docker run -p 8090:8090" with no key set.
    monkeypatch.setattr(config, "BIND_DECLARED", False)
    assert await _get_from(address) == status


@pytest.mark.asyncio
async def test_a_declared_publish_address_covers_the_docker_gateway(no_key, monkeypatch):
    # Compose publishes on 127.0.0.1, and requests then arrive from the bridge.
    monkeypatch.setattr(config, "BIND_DECLARED", True)
    assert await _get_from("172.18.0.1") == 200


@pytest.mark.asyncio
async def test_a_key_works_from_anywhere(with_key, monkeypatch):
    monkeypatch.setattr(config, "BIND_DECLARED", False)
    app = FastAPI()
    app.add_middleware(AccessMiddleware)
    app.add_api_route("/api/data", lambda: {"ok": True})
    transport = httpx.ASGITransport(app=app, client=("192.168.1.50", 50000))
    async with httpx.AsyncClient(transport=transport, base_url="http://forge.lan") as client:
        response = await client.get("/api/data", headers={"X-API-Key": KEY})
    assert response.status_code == 200
