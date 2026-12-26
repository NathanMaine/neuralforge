"""Each example script runs against the real application routes."""
import importlib.util
import sys
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest
from fastapi.testclient import TestClient

from forge.graph.engine import GraphEngine
from forge.graph.models import EdgeType, NodeType
from forge.graph.store import GraphStore

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"
NAMES = sorted(p.stem for p in EXAMPLES.glob("*.py"))


@pytest.fixture
def app_client(tmp_path, nothing_stored):
    from forge.api.main import app

    engine = GraphEngine(GraphStore(data_dir=str(tmp_path / "graph")))
    ada = engine.add_node(name="Ada Lovelace", node_type=NodeType.expert)
    bo = engine.add_node(name="Bo Diddley", node_type=NodeType.expert)
    engine.add_edge(source_id=ada.id, target_id=bo.id, edge_type=EdgeType.contradicts)
    with patch("forge.api.main.graph_engine", engine), \
         patch("forge.api.main.guardrails_engine", None), \
         patch("forge.core.embeddings.get_embedding", AsyncMock(return_value=[0.1])), \
         patch("forge.core.qdrant_client.search_vectors", return_value=[
             {"score": 0.9, "expert": "Ada Lovelace", "title": "Notes", "text": "graphs"}]), \
         patch("forge.core.nim_client.chat_completion", AsyncMock(return_value={
             "choices": [{"message": {"content": "Because graphs."}}]})), \
         patch("forge.api.routes.ingest.ingest_chunks", AsyncMock(return_value=1)), \
         patch("forge.api.routes.ingest.scrape_blog", AsyncMock(return_value={
             "discovered": 1, "extracted": 1, "ingested": 2, "failed": 0, "duplicates": 0})), \
         patch("forge.api.routes.ingest._require_public_url", AsyncMock()):
        yield TestClient(app, base_url="http://localhost:8090")


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, EXAMPLES / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _run(name: str, args: list[str], client: TestClient, monkeypatch):
    module = _load(name)
    statuses: list[int] = []

    def send(method):
        def call(url, timeout=None, **kwargs):
            response = client.request(method, url, **kwargs)
            statuses.append(response.status_code)
            return response
        return call

    monkeypatch.setattr(httpx, "get", send("GET"))
    monkeypatch.setattr(httpx, "post", send("POST"))
    monkeypatch.setattr(sys, "argv", [name, *args])
    module.main()
    return statuses


def test_only_examples_with_a_working_route_remain():
    assert NAMES == [
        "expert_communities", "find_contradictions", "influence_ranking",
        "ingest_blog", "ingest_documents", "query_experts",
    ]


@pytest.mark.parametrize("name, args, expect", [
    ("expert_communities", [], "Ada Lovelace"),
    ("find_contradictions", [], "Ada Lovelace --[contradicts]--> Bo Diddley"),
    ("influence_ranking", ["--topic", "graphs", "--global-rank"], "Ada Lovelace"),
    ("ingest_blog", ["--url", "https://example.com", "--expert", "Ada"], "2 chunks"),
    ("query_experts", ["--query", "why graphs?"], "Because graphs."),
    ("query_experts", ["--query", "why graphs?", "--expert", "Ada Lovelace"], "Notes"),
])
def test_example_runs(name, args, expect, app_client, monkeypatch, capsys):
    statuses = _run(name, args, app_client, monkeypatch)

    assert statuses and all(s == 200 for s in statuses)
    assert expect in capsys.readouterr().out


def test_ingest_documents_uploads_a_folder(app_client, monkeypatch, tmp_path, capsys):
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "a.txt").write_text("Graphs connect experts.")

    statuses = _run("ingest_documents", ["--folder", str(tmp_path / "docs"), "--expert", "Ada"],
                    app_client, monkeypatch)

    assert statuses == [200]
    assert "1 uploaded, 0 failed" in capsys.readouterr().out


@pytest.mark.parametrize("name", NAMES)
def test_example_sends_the_api_key(name, monkeypatch):
    monkeypatch.setenv("NEURALFORGE_API_KEY", "k3y")
    spec = importlib.util.spec_from_file_location(name, EXAMPLES / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    assert module.HEADERS == {"X-API-Key": "k3y"}


def test_a_folder_that_fails_to_upload_exits_with_an_error(tmp_path, monkeypatch):
    (tmp_path / "notes.txt").write_text("notes")
    script = _load("ingest_documents")
    refused = httpx.HTTPStatusError("no", request=MagicMock(), response=MagicMock(status_code=502))
    monkeypatch.setattr(script, "upload", MagicMock(side_effect=refused))
    monkeypatch.setattr(sys, "argv", ["x", "--folder", str(tmp_path), "--expert", "Ada"])
    with pytest.raises(SystemExit) as stop:
        script.main()
    assert stop.value.code == 1
