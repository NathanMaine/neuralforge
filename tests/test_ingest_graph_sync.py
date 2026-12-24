"""Ingested creators must become experts in the knowledge graph."""
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from forge.graph.engine import GraphEngine
from forge.graph.store import GraphStore

_TEXT = b"A sentence about retrieval augmented generation. " * 30


@pytest.fixture
def client(tmp_path, monkeypatch):
    """The real app and real graph store; only network services are faked."""
    monkeypatch.setenv("GRAPH_DATA_DIR", str(tmp_path))

    async def embed(texts):
        return [[0.1, 0.2] for _ in texts]

    with patch("forge.api.main.start_scheduler"), \
         patch("forge.api.main.stop_scheduler"), \
         patch("forge.api.middleware.audit._write_audit"), \
         patch("forge.core.qdrant_client.get_all_expert_names", return_value=[]), \
         patch("forge.core.qdrant_client.count_chunks_for_expert", return_value=1), \
         patch("forge.core.embeddings.get_embeddings_batch", side_effect=embed), \
         patch("forge.core.qdrant_client.upsert_points", side_effect=len):
        from forge.api.main import app
        with TestClient(app) as c:
            yield c


def _upload(client, creator):
    resp = client.post(
        "/api/ingest/documents",
        files={"file": ("notes.txt", _TEXT, "text/plain")},
        data={"creator": creator},
    )
    assert resp.status_code == 200, resp.text


def _expert_names(client):
    return [e["name"] for e in client.get("/api/experts").json()["experts"]]


class TestIngestUpdatesGraph:
    def test_uploaded_creator_is_listed_as_an_expert(self, client):
        _upload(client, "Ada Lovelace")
        assert _expert_names(client) == ["Ada Lovelace"]

    def test_expert_is_persisted_immediately(self, client, tmp_path):
        _upload(client, "Ada Lovelace")
        reloaded = GraphEngine(GraphStore(data_dir=str(tmp_path)))
        assert reloaded.has_expert("Ada Lovelace")

    def test_repeat_ingest_does_not_duplicate_the_expert(self, client):
        _upload(client, "Ada Lovelace")
        _upload(client, "Ada Lovelace")
        assert _expert_names(client) == ["Ada Lovelace"]

    def test_creator_named_like_a_seeded_concept(self, client):
        # Bootstrap seeds a concept called "robotics".
        _upload(client, "robotics")
        _upload(client, "robotics")
        assert _expert_names(client) == ["robotics"]

    def test_failed_ingest_adds_no_expert(self, client):
        with patch("forge.core.qdrant_client.upsert_points", return_value=0):
            resp = client.post(
                "/api/ingest/documents",
                files={"file": ("notes.txt", _TEXT, "text/plain")},
                data={"creator": "Nobody"},
            )
        assert resp.status_code == 502
        assert _expert_names(client) == []

    def test_conversation_ingest_updates_graph_too(self, client):
        resp = client.post(
            "/api/ingest/conversations",
            files={"file": ("chat.md", b"## User\n" + _TEXT, "text/markdown")},
            data={"creator": "Grace Hopper"},
        )
        assert resp.status_code == 200
        assert _expert_names(client) == ["Grace Hopper"]
