"""OpenAI-compatible proxy with auto-RAG + guardrails + provenance.

POST /v1/chat/completions -- auto-injects retrieved context, applies
guardrails, adds provenance, and routes to NIM.

GET /v1/models -- lists available models.

Supports X-NeuralForge-Bypass header to skip RAG injection.
Supports streaming and non-streaming responses.
"""
import asyncio
import json
import logging
import time
from typing import Any, Optional

from fastapi import APIRouter, Header, Request
from fastapi.responses import JSONResponse, StreamingResponse

from forge import config
from forge.api.routes.search import rank_by_keywords
from forge.core import nim_client
from forge.core.errors import BackendUnavailable
from forge.config import NIM_MODEL
from forge.guardrails import actions

router = APIRouter(tags=["proxy"])
logger = logging.getLogger(__name__)

# Bypass header name
_BYPASS_HEADER = "x-neuralforge-bypass"


@router.get("/v1/models")
async def list_models():
    """List available models (OpenAI-compatible)."""
    return {
        "object": "list",
        "data": [
            {
                "id": NIM_MODEL,
                "object": "model",
                "created": 1700000000,
                "owned_by": "neuralforge",
                "permission": [],
            },
        ],
    }


@router.post("/v1/chat/completions")
async def chat_completions(
    request: Request,
    x_neuralforge_bypass: Optional[str] = Header(None, alias="x-neuralforge-bypass"),
):
    """OpenAI-compatible chat completion with auto-RAG + guardrails.

    When X-NeuralForge-Bypass is set to any truthy value, the request
    is forwarded directly to NIM without context injection or guardrails.
    """
    try:
        body = await request.json()
    except Exception:
        return JSONResponse(
            status_code=400,
            content={"error": {"message": "Invalid JSON body", "type": "invalid_request_error"}},
        )

    if not isinstance(body, dict):
        return _invalid_request("The request body must be a JSON object")
    messages = body.get("messages", [])
    if not messages:
        return _invalid_request("messages is required")
    if not isinstance(messages, list) or not all(
        isinstance(m, dict) and isinstance(m.get("role", ""), str) for m in messages
    ):
        return _invalid_request("messages must be a list of objects with a text role")

    stream = body.get("stream", False)
    max_tokens = body.get("max_tokens", 1000)
    temperature = body.get("temperature", 0.7)

    # Check bypass
    bypass = x_neuralforge_bypass and x_neuralforge_bypass.lower() in ("true", "1", "yes")

    # --- Audit log ---
    _log_proxy_request(messages, stream=stream, bypass=bypass)

    if bypass:
        # Direct passthrough to NIM
        if stream:
            return await _stream_response(messages, max_tokens, temperature)
        result = await nim_client.chat_completion(
            messages, max_tokens=max_tokens, temperature=temperature
        )
        if result is None:
            return _nim_error_response()
        return JSONResponse(content=result)

    # --- Auto-RAG pipeline ---
    from forge.api.main import get_guardrails_engine
    guardrails = get_guardrails_engine()
    rails = guardrails if guardrails and guardrails.enabled else None

    if rails and not all(_readable(m.get("content")) for m in messages):
        return _invalid_request(
            "With guardrails on, message content must be text, refusal or image_url parts"
        )

    user_query = _last_user_text(messages)
    if not user_query:
        if rails:
            # The input rails judge this text; without it they would not run.
            return _invalid_request(
                "With guardrails on, the last user message must contain text"
            )
        if stream:
            return await _stream_response(messages, max_tokens, temperature)
        result = await nim_client.chat_completion(
            messages, max_tokens=max_tokens, temperature=temperature
        )
        if result is None:
            return _nim_error_response()
        return JSONResponse(content=result)

    # --- Input guardrails ---
    if rails and rails.masks_pii:
        # Clients resend the history, so mask more than the latest message.
        messages = actions.mask_history(messages)
        user_query = _last_user_text(messages)

    input_check: dict[str, Any] = {"allowed": True, "reason": None, "scrubbed_query": user_query}
    if rails:
        try:
            input_check = await rails.check_input(user_query)
        except BackendUnavailable as exc:
            return _guardrails_error_response(exc)
        if not input_check["allowed"]:
            return _blocked_response(input_check.get("reason", "Input blocked by guardrails"))

    effective_query = input_check["scrubbed_query"]
    if effective_query != user_query:
        messages = _replace_last_user(messages, effective_query)

    # --- Retrieve context ---
    context_text = ""
    experts_referenced = []
    retrieval_error = None
    try:
        from forge.api.main import get_graph_engine
        from forge.core import embeddings, qdrant_client
        from forge.layers.engine import get_context

        engine = get_graph_engine()

        async def _search_fn(q, limit=10, expert=None):
            vec = await embeddings.get_embedding(q)
            if vec is None:
                raise BackendUnavailable("embedding service")
            hits = await asyncio.to_thread(
                qdrant_client.search_vectors, vec,
                limit=limit * config.SEARCH_CANDIDATE_MULTIPLIER, expert=expert
            )
            # Retrieval filter: weak matches would only mislead the model.
            close = [h for h in hits if h.get("score", 0.0) >= config.RETRIEVAL_MIN_SCORE]
            # Ranked as the search page ranks, so chat finds what search finds.
            return rank_by_keywords(close, q)[:limit]

        ctx = await get_context(
            query=effective_query,
            max_tokens=2000,
            graph_engine=engine,
            search_fn=_search_fn,
        )
        context_text = ctx.as_text()
        experts_referenced = ctx.experts_referenced
    except BackendUnavailable as exc:
        retrieval_error = str(exc)
        logger.error("Answering without context: %s", exc)
    except Exception as exc:
        retrieval_error = "context retrieval unavailable"
        logger.warning("Context retrieval failed (non-fatal): %s", exc)

    # --- Inject context into messages ---
    augmented_messages = list(messages)
    if context_text:
        # Insert context as a system message before the user messages
        context_msg = {
            "role": "system",
            "content": context_text,
        }
        # Insert after existing system messages
        insert_idx = 0
        for i, msg in enumerate(augmented_messages):
            if msg.get("role") == "system":
                insert_idx = i + 1
            else:
                break
        augmented_messages.insert(insert_idx, context_msg)

    # --- Generate ---
    # An output rail needs the whole answer, so guarded streams are buffered.
    if stream and not rails:
        response = await _stream_response(augmented_messages, max_tokens, temperature)
        if retrieval_error:
            response.headers["X-NeuralForge-Retrieval"] = "unavailable"
        return response

    result = await nim_client.chat_completion(
        augmented_messages, max_tokens=max_tokens, temperature=temperature
    )
    if result is None:
        return _nim_error_response()

    # --- Output guardrails ---
    response_text = ""
    try:
        response_text = result["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError):
        pass

    if rails and response_text:
        try:
            output_check = await rails.check_output(effective_query, response_text)
        except BackendUnavailable as exc:
            return _guardrails_error_response(exc)
        if not output_check["allowed"]:
            return _blocked_response("Output blocked by guardrails")
        # Use the potentially modified response
        if output_check.get("response") != response_text:
            result["choices"][0]["message"]["content"] = output_check["response"]

    # --- Add provenance metadata ---
    if experts_referenced or retrieval_error:
        provenance = {
            "experts_referenced": experts_referenced,
            "context_injected": bool(context_text),
            "guardrails_applied": guardrails.enabled if guardrails else False,
        }
        if retrieval_error:
            provenance["retrieval_error"] = retrieval_error
        # Add as a custom field in the response
        result["neuralforge_provenance"] = provenance

    if stream:
        response = _buffered_stream(result)
        if retrieval_error:
            response.headers["X-NeuralForge-Retrieval"] = "unavailable"
        return response
    return JSONResponse(content=result)


# -----------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------

async def _stream_response(messages: list[dict], max_tokens: int, temperature: float):
    """Stream SSE chunks from NIM.

    The first chunk is awaited before the response starts, so a backend that
    fails outright still produces a real error status.
    """
    stream = nim_client.stream_completion(
        messages, max_tokens=max_tokens, temperature=temperature
    )
    try:
        first = await anext(stream)
    except StopAsyncIteration:
        return _nim_error_response()
    except Exception as exc:
        logger.error("Streaming failed before the first chunk: %s", exc)
        return _nim_error_response()

    async def _generate():
        try:
            yield f"data: {json.dumps(first)}\n\n"
            async for chunk in stream:
                yield f"data: {json.dumps(chunk)}\n\n"
            yield "data: [DONE]\n\n"
        except Exception as exc:
            logger.error("Streaming error: %s", exc)
            error_chunk = {
                "error": {"message": "NIM stream failed", "type": "server_error"},
            }
            yield f"data: {json.dumps(error_chunk)}\n\n"

    return StreamingResponse(
        _generate(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "Connection": "keep-alive"},
    )


def _buffered_stream(result: dict) -> StreamingResponse:
    """Send an already checked completion in the streaming format."""
    choices = [
        {
            "index": choice.get("index", 0),
            "delta": choice.get("message", {}),
            "finish_reason": choice.get("finish_reason"),
        }
        for choice in result.get("choices", [])
    ]
    chunk = {**result, "object": "chat.completion.chunk", "choices": choices}
    return StreamingResponse(
        iter([f"data: {json.dumps(chunk)}\n\n", "data: [DONE]\n\n"]),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache"},
    )


# Keys of a content part that hold text the model reads.
_TEXT_KEYS = ("text", "refusal")
_PART_TYPES = (*_TEXT_KEYS, "image_url")


def _readable(content) -> bool:
    """False if the model could be sent text that the rails do not see."""
    if content is None or isinstance(content, str):
        return True
    return isinstance(content, list) and all(
        isinstance(part, dict)
        and part.get("type") in _PART_TYPES
        and all(isinstance(part.get(key), (str, type(None))) for key in _TEXT_KEYS)
        for part in content
    )


def _text_of(content) -> str:
    """Plain text of a message's content, including the list-of-parts form."""
    if isinstance(content, list):
        content = " ".join(
            part[key] for part in content if isinstance(part, dict)
            for key in _TEXT_KEYS if isinstance(part.get(key), str)
        )
    return content.strip() if isinstance(content, str) else ""


def _last_user_text(messages: list[dict]) -> str:
    """Text of the last user message, or "" if there is none."""
    for msg in reversed(messages):
        if msg.get("role") == "user":
            return _text_of(msg.get("content"))
    return ""


def _invalid_request(message: str):
    return JSONResponse(
        status_code=400,
        content={"error": {"message": message, "type": "invalid_request_error"}},
    )


def _replace_last_user(messages: list[dict], text: str) -> list[dict]:
    """Copy *messages* with the last user message's content set to *text*."""
    updated = list(messages)
    for i in range(len(updated) - 1, -1, -1):
        if updated[i].get("role") == "user":
            updated[i] = {**updated[i], "content": text}
            break
    return updated


def _guardrails_error_response(exc: Exception):
    """Return 503 when the rails cannot run; never skip them."""
    return JSONResponse(
        status_code=503,
        content={"error": {"message": str(exc), "type": "server_error",
                           "code": "guardrails_unavailable"}},
    )


def _nim_error_response():
    """Return a 502 error when NIM is unreachable."""
    return JSONResponse(
        status_code=502,
        content={
            "error": {
                "message": "NIM backend unreachable or returned an error",
                "type": "server_error",
                "code": "nim_unavailable",
            }
        },
    )


def _blocked_response(reason: str):
    """Return a 403 response when guardrails block the request."""
    return JSONResponse(
        status_code=403,
        content={
            "error": {
                "message": reason,
                "type": "guardrails_blocked",
            }
        },
    )


def _log_proxy_request(messages: list[dict], stream: bool, bypass: bool) -> None:
    """Log proxy requests for audit."""
    msg_count = len(messages)
    roles = [m.get("role", "?") for m in messages]
    logger.info(
        "Proxy request: %d messages (%s), stream=%s, bypass=%s",
        msg_count,
        ", ".join(roles),
        stream,
        bypass,
    )
