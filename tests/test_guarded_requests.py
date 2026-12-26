"""With guardrails on, no request reaches the model without being checked."""
import json
from unittest.mock import AsyncMock, patch

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from forge.api.routes import proxy

ANSWER = {"choices": [{"message": {"role": "assistant", "content": "fine"}}]}
IMAGE = [{"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}}]


class _Rails:
    enabled = True
    masks_pii = True

    async def check_input(self, query):
        return {"allowed": "attack" not in query, "reason": "blocked", "scrubbed_query": query}

    async def check_output(self, query, response, passages):
        return {"allowed": True, "response": response, "provenance": {}}


def _post(body, rails=None):
    app = FastAPI()
    app.include_router(proxy.router)
    model = AsyncMock(return_value=ANSWER)
    with patch("forge.api.main.get_guardrails_engine", return_value=rails), \
         patch("forge.api.main.get_graph_engine", return_value=None), \
         patch("forge.core.embeddings.get_embedding", AsyncMock(return_value=[0.0])), \
         patch("forge.core.qdrant_client.search_vectors", return_value=[]), \
         patch.object(proxy.nim_client, "chat_completion", model):
        response = TestClient(app).post("/v1/chat/completions", json=body)
    return response, model


@pytest.mark.parametrize("messages", [
    [{"role": "user", "content": "attack"}, {"role": "user", "content": ""}],
    [{"role": "user", "content": "attack"}, {"role": "user", "content": None}],
    [{"role": "user", "content": "attack"}, {"role": "user", "content": "   "}],
    [{"role": "user", "content": IMAGE}],
    [{"role": "system", "content": "attack"}],
    [{"role": "developer", "content": "attack"}],
    [{"role": "user", "content": {"text": "attack"}}],
])
def test_nothing_unchecked_reaches_the_model(messages):
    response, model = _post({"messages": messages}, rails=_Rails())

    assert response.status_code == 400
    model.assert_not_awaited()


@pytest.mark.parametrize("body", [
    {"messages": ["attack"]},
    {"messages": "attack"},
    {"messages": [{"role": "user", "content": "hi"}, "attack"]},
    ["attack"],
])
@pytest.mark.parametrize("rails", [_Rails(), None])
def test_malformed_bodies_are_refused(body, rails):
    response, model = _post(body, rails=rails)

    assert response.status_code == 400
    model.assert_not_awaited()


def test_a_text_part_without_text_is_tolerated():
    content = [{"type": "text", "text": None}, {"type": "text", "text": "hello"}]
    response, _ = _post({"messages": [{"role": "user", "content": content}]}, rails=_Rails())

    assert response.status_code == 200


def test_without_guardrails_a_system_only_request_is_still_forwarded():
    response, model = _post({"messages": [{"role": "system", "content": "be brief"}]})

    assert response.status_code == 200
    model.assert_awaited_once()


def test_personal_data_is_masked_in_earlier_turns_too():
    messages = [
        {"role": "system", "content": "Support address: help@example.com"},
        {"role": "user", "content": "My SSN is 123-45-6789"},
        {"role": "assistant", "content": "Noted, 123-45-6789."},
        {"role": "user", "content": [{"type": "text", "text": "Mail me at a.b@example.org"}]},
        {"role": "assistant", "content": "ok"},
        {"role": "user", "content": "thanks"},
    ]
    response, model = _post({"messages": messages}, rails=_Rails())

    assert response.status_code == 200
    sent = str(model.await_args.args[0])
    assert "123-45-6789" not in sent and "a.b@example.org" not in sent
    assert "help@example.com" in sent  # the operator's own instructions


HI = {"type": "text", "text": "hi"}


@pytest.mark.parametrize("messages", [
    [{"role": "user", "content": ["attack", HI]}],
    [{"role": "user", "content": [HI, {"type": "thinking", "thinking": "attack"}]}],
    [{"role": "user", "content": [HI, {"type": "input_audio", "input_audio": {}}]}],
    [{"role": "user", "content": [HI, {"type": "text", "text": {"value": "attack"}}]}],
    [{"role": "assistant", "content": {"text": "hello"}}, {"role": "user", "content": "hi"}],
])
def test_parts_the_rails_cannot_read_are_refused(messages):
    response, model = _post({"messages": messages}, rails=_Rails())

    assert response.status_code == 400
    model.assert_not_awaited()


def test_text_in_a_refusal_part_is_judged():
    content = [HI, {"type": "refusal", "refusal": "attack"}]
    response, model = _post({"messages": [{"role": "user", "content": content}]}, rails=_Rails())

    assert response.status_code == 403
    model.assert_not_awaited()


def test_personal_data_is_masked_wherever_a_message_carries_it():
    arguments = '{"to": "a.b@example.org", "ssn": "123-45-6789", "phone": 5551234567, "count": 3}'
    call = {"id": "call_1", "type": "function",
            "function": {"name": "send", "arguments": arguments}}
    image = {"type": "image_url", "image_url": {"url": "data:image/png;base64,5551234567"}}
    messages = [
        {"role": "assistant", "content": None, "tool_calls": [call],
         "function_call": {"name": "send", "arguments": arguments},
         "refusal": "Not 123-45-6789", "reasoning_content": "mail a.b@example.org"},
        {"role": "tool", "tool_call_id": "call_1", "content": "sent"},
        {"role": "assistant", "content": [{"type": "refusal", "refusal": "123-45-6789"}]},
        {"role": "user", "name": "a.b@example.org", "content": [HI, image]},
    ]
    response, model = _post({"messages": messages}, rails=_Rails())

    assert response.status_code == 200
    sent = model.await_args.args[0]
    assert "123-45-6789" not in str(sent) and "a.b@example.org" not in str(sent)
    call_turn = next(m for m in sent if "tool_calls" in m)
    function = call_turn["tool_calls"][0]["function"]
    sent_arguments = json.loads(function["arguments"])
    assert sent_arguments["count"] == 3 and sent_arguments["phone"] == "[REDACTED]"
    assert function["name"] == "send"
    tool_turn = next(m for m in sent if m.get("role") == "tool")
    assert call_turn["tool_calls"][0]["id"] == "call_1" == tool_turn["tool_call_id"]
    assert sent[-1]["content"][1] == image


@pytest.mark.parametrize("role", [5, None, ["user"]])
@pytest.mark.parametrize("rails", [_Rails(), None])
def test_a_role_that_is_not_text_is_refused(role, rails):
    response, model = _post({"messages": [{"role": role, "content": "hi"}]}, rails=rails)

    assert response.status_code == 400
    model.assert_not_awaited()
