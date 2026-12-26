"""Requests that follow the OpenAI and MCP protocols are honoured, or the gap is stated."""
import json
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest
from fastapi.testclient import TestClient

from forge.core import nim_client
from forge.graph.engine import GraphEngine
from forge.graph.models import EdgeType, NodeType
from forge.graph.store import GraphStore
from forge.mcp.server import INVALID_PARAMS, INVALID_REQUEST

_REPLY = {"choices": [{"message": {"role": "assistant", "content": "Yes."}}]}


@pytest.fixture
def engine(tmp_path):
    engine = GraphEngine(GraphStore(data_dir=str(tmp_path / "graph")))
    nodes = [engine.add_node(name=f"N{n}", node_type=NodeType.concept) for n in range(3)]
    for a, b in zip(nodes, nodes[1:]):
        engine.add_edge(source_id=a.id, target_id=b.id, edge_type=EdgeType.related_to)
    return engine


@pytest.fixture
def client(engine):
    from forge.api.main import app

    with patch("forge.api.main.graph_engine", engine), \
         patch("forge.api.main.guardrails_engine", None), \
         patch("forge.core.embeddings.get_embedding", AsyncMock(return_value=[0.1])), \
         patch("forge.core.qdrant_client.search_vectors", return_value=[]):
        yield TestClient(app)


@pytest.fixture
def model():
    """The model server; collects the bodies it is sent."""
    sent = []

    def answer(request):
        sent.append(json.loads(request.content))
        if sent[-1]["stream"]:
            chunk = json.dumps({"choices": [{"delta": {"content": "Yes."}}]})
            return httpx.Response(200, text=f"data: {chunk}\n\ndata: [DONE]\n\n")
        return httpx.Response(200, json=_REPLY)

    real = httpx.AsyncClient
    with patch.object(nim_client.httpx, "AsyncClient",
                      lambda **_: real(transport=httpx.MockTransport(answer))):
        yield sent


def _chat(client, headers=None, **options):
    return client.post("/v1/chat/completions", headers=headers, json={
        "messages": [{"role": "user", "content": "Is it on?"}], **options})


SAMPLING = {"top_p": 0.2, "stop": ["\n\n"], "seed": 7, "presence_penalty": 0.5,
            "frequency_penalty": 0.1, "response_format": {"type": "json_object"}}


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("headers", [None, {"X-NeuralForge-Bypass": "true"}], ids=["rag", "bypass"])
class TestChatOptions:
    def test_sampling_options_reach_the_model(self, client, model, stream, headers):
        answer = _chat(client, headers, stream=stream, temperature=0, max_tokens=50, **SAMPLING)

        assert answer.status_code == 200
        assert {k: model[0].get(k) for k in SAMPLING} == SAMPLING
        assert (model[0]["temperature"], model[0]["max_tokens"]) == (0, 50)
        assert "X-NeuralForge-Ignored" not in answer.headers

    def test_the_newer_name_for_the_token_limit_is_understood(self, client, model, stream, headers):
        _chat(client, headers, stream=stream, max_completion_tokens=77)

        assert model[0]["max_tokens"] == 77 and "max_completion_tokens" not in model[0]

    def test_options_left_empty_use_the_defaults(self, client, model, stream, headers):
        _chat(client, headers, stream=stream, max_tokens=None, temperature=None, top_p=None, stop=None)

        assert (model[0]["max_tokens"], model[0]["temperature"]) == (1000, 0.7)
        assert "top_p" not in model[0] and "stop" not in model[0]

    def test_an_option_that_changes_the_answer_and_is_dropped_is_named(self, client, model, stream, headers):
        answer = _chat(client, headers, stream=stream, tools=[{"type": "function"}], n=3, user="ada")

        assert answer.headers["X-NeuralForge-Ignored"] == "n, tools"
        assert "tools" not in model[0] and "n" not in model[0]


def test_the_newer_token_limit_wins_over_the_older(client, model):
    _chat(client, max_tokens=5, max_completion_tokens=77)
    assert model[0]["max_tokens"] == 77


def test_options_that_steer_tools_or_reasoning_are_named_when_dropped(client, model):
    answer = _chat(client, tool_choice="required", reasoning_effort="high", top_k=5)
    assert answer.headers["X-NeuralForge-Ignored"] == "reasoning_effort, tool_choice, top_k"


def test_a_client_that_asks_a_stream_for_its_token_counts_gets_them(client, model):
    options = {"stream_options": {"include_usage": True}}
    answer = _chat(client, stream=True, **options)
    assert model[0]["stream_options"] == options["stream_options"]
    assert "X-NeuralForge-Ignored" not in answer.headers

    _chat(client, **options)  # only valid with a stream
    assert "stream_options" not in model[1]


@pytest.mark.parametrize("bad", ['"temperature": NaN', '"top_p": 1e999', '"stop": "\\ud800"'])
def test_what_cannot_be_sent_on_is_the_callers_error(client, model, bad):
    answer = client.post("/v1/chat/completions", headers={"content-type": "application/json"},
                         content='{"messages": [{"role": "user", "content": "Hi"}], %s}' % bad)
    assert (answer.status_code, model) == (400, [])


def test_asking_for_one_answer_is_not_reported(client, model):
    assert "X-NeuralForge-Ignored" not in _chat(client, n=1, tools=[], logprobs=False).headers


def _mcp(client, method, **request):
    return client.post("/mcp", json={"jsonrpc": "2.0", "method": method, **request})


class TestMcp:
    def test_ping_is_answered(self, client):
        assert _mcp(client, "ping", id=1).json() == {"jsonrpc": "2.0", "id": 1, "result": {}}

    @pytest.mark.parametrize("method", ["notifications/initialized", "notifications/cancelled"])
    def test_a_notification_gets_no_reply(self, client, method):
        answer = _mcp(client, method)
        assert (answer.status_code, answer.content) == (202, b"")

    def test_a_batch_answers_only_what_was_asked(self, client):
        answer = client.post("/mcp", json=[
            {"jsonrpc": "2.0", "method": "notifications/initialized"},
            {"jsonrpc": "2.0", "id": 5, "method": "ping"}])
        assert [r["id"] for r in answer.json()] == [5]
        only = client.post("/mcp", json=[{"jsonrpc": "2.0", "method": "notifications/initialized"}])
        assert (only.status_code, only.content) == (202, b"")

    def test_a_tool_call_without_an_id_still_runs(self, client, engine):
        answer = _mcp(client, "tools/call", params={
            "name": "add_node", "arguments": {"name": "Quiet", "node_type": "concept"}})
        assert answer.status_code == 202
        assert engine.node_count() == 4

    @pytest.mark.parametrize("tool, arguments", [
        ("traverse_graph", {"node_id": "x", "depth": 0}),
        ("traverse_graph", {"node_id": "x", "depth": 11}),
        ("search_experts", {"query": "x", "limit": 101}),
        ("search_experts", {"query": "x", "limit": 0}),
        ("query_graph", {"query": "x", "limit": 1001}),
        ("get_context", {"query": "x", "max_tokens": 32001}),
        ("get_context", {"query": "x", "max_tokens": 99}),
    ])
    def test_tools_have_the_limits_the_api_has(self, client, tool, arguments):
        answer = _mcp(client, "tools/call", id=1, params={"name": tool, "arguments": arguments}).json()
        assert answer["error"]["code"] == INVALID_PARAMS
        (wrong,) = set(arguments) - {"query", "node_id"}
        assert wrong in answer["error"]["message"]

    def test_the_limits_are_in_the_tool_list(self, client):
        tools = {t["name"]: t["inputSchema"]["properties"]
                 for t in _mcp(client, "tools/list", id=1).json()["result"]["tools"]}
        limits = {(tool, name): (tools[tool][name]["minimum"], tools[tool][name]["maximum"])
                  for tool, name in [("traverse_graph", "depth"), ("search_experts", "limit"),
                                     ("query_graph", "limit"), ("get_context", "max_tokens")]}
        assert limits == {("traverse_graph", "depth"): (1, 10), ("search_experts", "limit"): (1, 100),
                          ("query_graph", "limit"): (1, 1000), ("get_context", "max_tokens"): (100, 32000)}

    @pytest.mark.parametrize("method", ["initialize", "tools/list", "ping"])
    def test_null_params_mean_none_were_given(self, client, method):
        answer = _mcp(client, method, id=7, params=None).json()
        assert "result" in answer and answer["id"] == 7

    def test_a_tool_that_needs_no_arguments_can_be_given_null(self, client):
        answer = _mcp(client, "tools/call", id=7, params={"name": "stats", "arguments": None}).json()
        assert "result" in answer and not answer["result"].get("isError")

    def test_a_refused_request_can_be_matched_to_its_reply(self, client):
        answer = _mcp(client, "tools/list", id=7, params=[1]).json()
        assert (answer["error"]["code"], answer["id"]) == (INVALID_REQUEST, 7)

    @pytest.mark.parametrize("arguments", [None, ["x"], "x"])
    def test_arguments_that_are_not_an_object_are_the_callers_error(self, client, arguments):
        answer = _mcp(client, "tools/call", id=7,
                      params={"name": "search_experts", "arguments": arguments}).json()
        assert (answer["error"]["code"], answer["id"]) == (INVALID_PARAMS, 7)
