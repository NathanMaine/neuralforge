"""With guardrails on, no request reaches the model without being checked."""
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

    async def check_output(self, query, response):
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
