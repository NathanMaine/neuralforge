"""A write that is refused must leave nothing behind, in memory or on disk."""
import json
from unittest.mock import patch

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from forge.graph.engine import GraphEngine
from forge.graph.store import GraphStore
from forge.mcp.server import INVALID_PARAMS, INVALID_REQUEST, handle_batch, handle_request


@pytest.fixture
def engine(tmp_path):
    engine = GraphEngine(GraphStore(data_dir=str(tmp_path)))
    with patch("forge.mcp.tools._get_engine", return_value=engine):
        yield engine


async def _call(tool, /, **arguments):
    return await handle_request({
        "jsonrpc": "2.0", "id": 1, "method": "tools/call",
        "params": {"name": tool, "arguments": arguments},
    })


async def _added(tool, /, **fields):
    reply = await _call(tool, **fields)
    return next(iter(json.loads(reply["result"]["content"][0]["text"]).values()))


def _reopened(engine):
    return GraphEngine(GraphStore(data_dir=engine.store.data_dir))


@pytest.mark.parametrize("bad", [
    {"name": "Drew", "description": {"role": "engineer"}},
    {"name": 800171},
    {"name": None},
])
@pytest.mark.asyncio
async def test_a_badly_typed_node_is_refused_and_the_graph_still_loads(engine, bad):
    refused = await _call("add_node", node_type="expert", **bad)
    assert refused["error"]["code"] == INVALID_PARAMS

    await _added("add_node", name="Ada", node_type="expert")
    assert [node.name for node in _reopened(engine).get_all_experts()] == ["Ada"]


@pytest.mark.parametrize("fields", [
    {"weight": "heavy"}, {"weight": float("inf")}, {"confidence": float("nan")},
])
@pytest.mark.asyncio
async def test_a_badly_valued_edge_is_refused_and_the_graph_still_saves(engine, fields):
    ids = [(await _added("add_node", name=n, node_type="expert"))["id"] for n in ("Ada", "Bo")]
    ends = {"source_id": ids[0], "target_id": ids[1], "edge_type": "agrees_with"}

    refused = await _call("add_edge", **ends, **fields)
    assert "error" in refused or refused["result"]["isError"]

    edge = await _added("add_edge", **ends, weight=0.5)
    refused = await _call("update_edge", edge_id=edge["id"], **fields)
    assert "error" in refused or refused["result"]["isError"]

    kept = _reopened(engine).store.get_edge(edge["id"])
    assert (kept.weight, kept.confidence) == (0.5, 1.0)
    assert _reopened(engine).edge_count() == 1


@pytest.mark.parametrize("fields", [{"name": 7}, {"name": "x", "description": ["y"]}])
def test_the_store_itself_keeps_no_part_of_a_refused_node(engine, fields):
    with pytest.raises(ValueError):
        engine.store.add_node(node_type="expert", **fields)
    assert engine.node_count() == 0


@pytest.mark.asyncio
async def test_numbers_written_as_text_are_stored_as_numbers(engine):
    ids = [(await _added("add_node", name=n, node_type="expert"))["id"] for n in ("Ada", "Bo")]
    edge = await _added("add_edge", source_id=ids[0], target_id=ids[1],
                        edge_type="agrees_with", weight="0.8")
    assert edge["weight"] == 0.8
    assert _reopened(engine).store.get_edge(edge["id"]).weight == 0.8


@pytest.mark.asyncio
async def test_a_fault_inside_a_tool_is_not_blamed_on_the_caller(engine):
    with patch.object(engine, "get_all_experts", side_effect=TypeError("a bug")):
        reply = await _call("list_experts")
    assert reply["result"]["isError"] is True


@pytest.mark.asyncio
async def test_a_batch_entry_that_is_not_a_request_is_answered():
    replies = await handle_batch([1, {"id": 2, "method": "tools/list"}])
    assert replies[0]["error"]["code"] == INVALID_REQUEST
    assert "tools" in replies[1]["result"]


@pytest.mark.parametrize("query", ["C++", "(", "[a", "*"])
def test_node_search_takes_the_text_literally(engine, query):
    engine.store.add_node(name=f"Using {query} safely", node_type="concept")
    engine.store.add_node(name="Other", node_type="concept")
    assert [n.name for n in engine.store.search_nodes(query)] == [f"Using {query} safely"]


@pytest.fixture
def client(engine):
    from forge.api.main import app

    with patch("forge.api.main.graph_engine", engine):
        yield TestClient(app, raise_server_exceptions=False)


def _post(client, path, **body):
    """Post what Python's own JSON writer produces: it lets NaN through, and so do clients."""
    return client.post(path, content=json.dumps(body), headers={"content-type": "application/json"})


UNSTORABLE = [{"score": float("nan")}, {"score": float("inf")}, {"note": "\ud800"}]


@pytest.mark.parametrize("metadata", UNSTORABLE)
def test_metadata_that_cannot_be_sent_back_is_refused(client, engine, metadata):
    assert _post(client, "/api/graph/nodes", name="Ada", node_type="expert",
                 metadata=metadata).status_code == 422
    assert _reopened(engine).node_count() == engine.node_count() == 0


@pytest.mark.parametrize("metadata", UNSTORABLE)
def test_a_refused_update_changes_nothing(client, engine, metadata):
    ids = [engine.add_node(name=name, node_type="expert").id for name in ("Ada", "Bo")]
    edge = engine.add_edge(source_id=ids[0], target_id=ids[1], edge_type="agrees_with", weight=0.5)
    engine.store.save()

    for path, change in ((f"nodes/{ids[0]}", {"description": "new"}), (f"edges/{edge.id}", {"weight": 0.9})):
        reply = client.patch(f"/api/graph/{path}", content=json.dumps({**change, "metadata": metadata}),
                             headers={"content-type": "application/json"})
        assert reply.status_code == 422
    assert engine.store.get_node(ids[0]).description is None
    assert engine.store.get_edge(edge.id).weight == 0.5


@pytest.mark.parametrize("field", ["name", "description"])
def test_text_that_cannot_be_saved_is_refused(client, engine, field):
    # pandas 2, which the image has, keeps such text in memory; pandas 3 refuses it by itself.
    with pd.option_context("future.infer_string", False):
        assert _post(client, "/api/graph/nodes",
                     **{"name": "Ada", "node_type": "expert", field: "cut \ud83d"}).status_code == 422
    assert _reopened(engine).node_count() == engine.node_count() == 0


def test_a_refused_description_does_not_stop_later_saves(client, engine):
    node = engine.add_node(name="Ada", node_type="expert").id
    engine.store.save()

    reply = client.patch(f"/api/graph/nodes/{node}", content=json.dumps({"description": "cut \ud83d"}),
                         headers={"content-type": "application/json"})
    assert reply.status_code == 422
    assert _post(client, "/api/graph/nodes", name="Bo", node_type="expert").status_code == 201
    assert _reopened(engine).node_count() == 2


def test_an_edge_weight_that_is_not_a_number_is_the_callers_error(client, engine):
    ids = [engine.add_node(name=name, node_type="expert").id for name in ("Ada", "Bo")]
    reply = _post(client, "/api/graph/edges", source_id=ids[0], target_id=ids[1],
                  edge_type="agrees_with", weight=float("nan"))
    assert reply.status_code == 422
    assert engine.edge_count() == 0


def test_a_graph_that_already_holds_bad_numbers_can_be_read_and_repaired(engine):
    # Earlier versions stored these and then could not list, change or delete them.
    ids = [engine.add_node(name=name, node_type="expert").id for name in ("Ada", "Bo")]
    edges = [engine.add_edge(source_id=ids[0], target_id=ids[1], edge_type="contradicts").id
             for _ in range(2)]
    engine.store.edges_df["weight"] = [float("nan"), 0.4]
    engine.store.edges_df["confidence"] = [float("inf"), 0.6]
    engine.store.nodes_df["metadata"] = ['{"score": NaN}', '{"note": "cut \\ud83d", "ok": "\\ud83d\\ude00"}']
    engine.store.save()

    from forge.api.main import app
    reopened = _reopened(engine)
    with patch("forge.api.main.graph_engine", reopened):
        client = TestClient(app, raise_server_exceptions=False)
        nodes = client.get("/api/graph/nodes").json()["nodes"]
        assert [n["metadata"] for n in nodes] == [{"score": None}, {"note": "cut ?", "ok": "\U0001f600"}]
        assert client.get("/api/graph/contradictions").status_code == 200
        kept = [reopened.store.get_edge(edge) for edge in edges]
        assert [(e.weight, e.confidence) for e in kept] == [(1.0, 1.0), (0.4, 0.6)]
        assert client.patch(f"/api/graph/edges/{edges[0]}", json={"weight": 0.7}).status_code == 200
        assert client.delete(f"/api/graph/edges/{edges[0]}").status_code == 204
