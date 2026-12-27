import ipaddress
import os
import socket
from unittest.mock import MagicMock, patch

import pytest

# Starlette's TestClient sends "Host: testserver".
os.environ.setdefault("NEURALFORGE_ALLOWED_HOSTS", "localhost,127.0.0.1,::1,testserver")


def _is_address(host: str) -> bool:
    try:
        ipaddress.ip_address(host)
        return True
    except ValueError:
        pass
    try:
        socket.inet_aton(host)  # decimal, hex and short forms
        return True
    except OSError:
        return False


@pytest.fixture(scope="session")
def _log_folder(tmp_path_factory):
    return tmp_path_factory.mktemp("logs")


@pytest.fixture(autouse=True)
def _audit_log_outside_the_repository(monkeypatch, _log_folder):
    """Requests made by tests must not land in a real audit log."""
    from forge.api.middleware import audit

    monkeypatch.setattr(audit, "_AUDIT_FILE", str(_log_folder / "audit.jsonl"))


@pytest.fixture(autouse=True)
def _no_real_data(monkeypatch, tmp_path):
    """A test that forgets a mock must not reach a database or data folder in use."""
    from forge.cleanup import record
    from forge.core import qdrant_client
    from forge.ingest import blog_scraper

    monkeypatch.setattr(qdrant_client, "QDRANT_URL", "http://127.0.0.1:9")
    monkeypatch.setattr(blog_scraper, "_PROGRESS_PATH", tmp_path / "scrape_progress.json")
    monkeypatch.setattr(record, "FOLDER", tmp_path / "cleanup")


@pytest.fixture
def nothing_stored(monkeypatch):
    """A database with no earlier version of anything."""
    from forge.core import qdrant_client

    monkeypatch.setattr(qdrant_client, "stored_ids", lambda creator, source, source_type=None: set())


@pytest.fixture(autouse=True)
def _no_real_dns(monkeypatch):
    """Tests mock HTTP, so the URL guard must not need a network to resolve names."""
    from forge.ingest import url_guard

    real = url_guard._resolve

    def resolve(host):
        if host == "localhost" or _is_address(host):
            return real(host)
        return real("93.184.216.34")

    monkeypatch.setattr(url_guard, "_resolve", resolve)


@pytest.fixture
def database():
    """An empty library that can be filled, searched and changed in place."""
    from tests.memory_qdrant import MemoryQdrant, vector

    store = MemoryQdrant()

    async def embed_all(texts):
        return [vector(text) for text in texts]

    async def embed(text):
        return vector(text)

    with patch("forge.core.qdrant_client._post", side_effect=store.post), \
         patch("forge.core.qdrant_client._put", side_effect=store.put), \
         patch("forge.core.embeddings.get_embeddings_batch", side_effect=embed_all), \
         patch("forge.core.embeddings.get_embedding", side_effect=embed), \
         patch("forge.ingest.upserter._register_expert"):
        yield store


@pytest.fixture
def api(database):
    """The whole API on top of that library, without graph, guardrails or scheduled jobs."""
    from fastapi.testclient import TestClient

    engine = MagicMock()
    engine.expert_authority.return_value = []
    engine.find_contradictions.return_value = []
    guardrails = MagicMock(enabled=False)
    with patch("forge.api.main.GraphStore"), \
         patch("forge.api.main.GraphEngine", return_value=engine), \
         patch("forge.api.main.bootstrap_graph", return_value={"skipped": True}), \
         patch("forge.api.main.GuardrailsEngine", return_value=guardrails), \
         patch("forge.api.main.start_scheduler"), \
         patch("forge.api.main.stop_scheduler"):
        import forge.api.main as main

        with TestClient(main.app) as client:
            yield client
