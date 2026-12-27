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
from fastapi.responses import JSONResponse, Response, StreamingResponse

from forge import config
from forge.api.middleware.audit import note, note_chat
from forge.api.routes.search import rank_by_keywords
from forge.core import nim_client
from forge.core.errors import BackendUnavailable
from forge.config import NIM_MODEL
from forge.guardrails import actions
from forge.layers.engine import AFTER_PASSAGES, LayeredContext
from forge.layers.ranker import prefer_current

router = APIRouter(tags=["proxy"])
logger = logging.getLogger(__name__)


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
    try:
        json.dumps(body, allow_nan=False, ensure_ascii=False).encode()
    except ValueError:
        return _invalid_request("The request holds a number or character that JSON cannot carry")
    messages = body.get("messages", [])
    if not messages:
        return _invalid_request("messages is required")
    if not isinstance(messages, list) or not all(
        isinstance(m, dict) and isinstance(m.get("role", ""), str) for m in messages
    ):
        return _invalid_request("messages must be a list of objects with a text role")

    stream = body.get("stream", False)
    options = _model_options(body)
    ignored = [name for name in _UNSUPPORTED
               if body.get(name) and not (name == "n" and body["n"] == 1)]

    # Check bypass
    bypass = (x_neuralforge_bypass or "").lower() in ("true", "1", "yes")

    # --- Audit log ---
    _log_proxy_request(messages, stream=stream, bypass=bypass)

    try:
        response = await _unless_abandoned(
            request, _complete(messages, stream, options, bypass)
        )
    except nim_client.ModelRefused as exc:
        response = _model_refused_response(exc)
    if ignored:
        response.headers["X-NeuralForge-Ignored"] = ", ".join(ignored)
    return response


# Passed on to the model as they are.
_PASSED_ON = ("top_p", "stop", "seed", "presence_penalty", "frequency_penalty", "response_format",
              "stream_options")
# Common options that change the answer and are not supported, so the reply names them.
_UNSUPPORTED = ("function_call", "functions", "logit_bias", "logprobs", "min_p", "n",
                "reasoning_effort", "repetition_penalty", "tool_choice", "tools", "top_k",
                "verbosity")


def _model_options(body: dict) -> dict[str, Any]:
    """The options for the model. Clients send null for the ones a person left empty."""
    given = {name: value for name, value in body.items() if value is not None}
    return {
        "max_tokens": given.get("max_completion_tokens", given.get("max_tokens", 1000)),
        "temperature": given.get("temperature", 0.7),
        **{name: given[name] for name in _PASSED_ON if name in given},
    }


async def _ask_model(messages: list[dict], options: dict[str, Any]) -> dict | None:
    """The model's whole answer, or None if the server fails. Notes what it took."""
    options = {name: value for name, value in options.items() if name != "stream_options"}
    started = time.monotonic()
    result = await nim_client.chat_completion(messages, **options)
    _note_model(started, (result or {}).get("usage"))
    return result


def _note_model(started: float, usage: dict | None) -> None:
    note_chat(
        model=config.NIM_MODEL, model_ms=_since(started),
        **{key: (usage or {}).get(key) for key in ("prompt_tokens", "completion_tokens")},
    )


def _wants_json(options: dict[str, Any]) -> bool:
    wanted = options.get("response_format")
    return isinstance(wanted, dict) and wanted.get("type", "text") != "text"


async def _unless_abandoned(request: Request, work) -> Response:
    """Await *work*, or stop it as soon as the client hangs up.

    A model otherwise keeps generating an answer that nobody will read.
    """
    task = asyncio.ensure_future(work)
    hung_up = asyncio.ensure_future(_disconnect(request))
    try:
        await asyncio.wait({task, hung_up}, return_when=asyncio.FIRST_COMPLETED)
        if task.done():
            return task.result()
        note(error="client left")
        return Response(status_code=499)  # nobody reads this but the audit log
    finally:
        hung_up.cancel()
        if not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)


async def _disconnect(request: Request) -> None:
    while (await request.receive())["type"] != "http.disconnect":
        pass


async def chat_context(query: str) -> LayeredContext:
    """The passages and rules that the model is given with *query*.

    Raises
    ------
    BackendUnavailable
        If the passages cannot be looked up.
    """
    from forge.api.main import get_graph_engine
    from forge.core import embeddings, qdrant_client
    from forge.layers.engine import get_context

    async def _search_fn(q, limit=10, expert=None):
        vec = await embeddings.get_embedding(q)
        if vec is None:
            raise BackendUnavailable("embedding service")
        hits = await asyncio.to_thread(
            qdrant_client.search_candidates, vec,
            limit * config.SEARCH_CANDIDATE_MULTIPLIER, expert, q
        )
        # Retrieval filter: weak matches would only mislead the model.
        close = [h for h in hits
                 if "named" in h or h.get("score", 0.0) >= config.RETRIEVAL_MIN_SCORE]
        # Ranked as the search page ranks, so chat finds what search finds.
        return prefer_current(rank_by_keywords(close, q), limit)

    return await get_context(
        query=query,
        max_tokens=config.CHAT_CONTEXT_TOKENS,
        passages=config.CHAT_PASSAGES,
        graph_engine=get_graph_engine(),
        search_fn=_search_fn,
    )


async def _complete(
    messages: list[dict], stream: bool, options: dict[str, Any], bypass: bool
) -> Response:
    """Answer a checked request: input rails, retrieval, model, output rails."""
    if bypass:
        # Direct passthrough to NIM
        if stream:
            return await _stream_response(messages, options)
        result = await _ask_model(messages, options)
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
            return await _stream_response(messages, options)
        result = await _ask_model(messages, options)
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
    started = time.monotonic()
    rules = evidence = ""
    experts_referenced = []
    passages: list[dict] = []
    retrieval_error = None
    try:
        ctx = await chat_context(effective_query)
        rules, evidence = ctx.layer_0, ctx.evidence()
        experts_referenced = ctx.experts_referenced
        passages = ctx.passages
    except BackendUnavailable as exc:
        retrieval_error = str(exc)
        logger.error("Answering without context: %s", exc)
    except Exception as exc:
        retrieval_error = "context retrieval unavailable"
        logger.warning("Context retrieval failed (non-fatal): %s", exc)

    note_chat(
        retrieval_ms=_since(started), passages=len(passages), retrieval_error=retrieval_error
    )

    # --- Inject context into messages ---
    # Documents are untrusted: only our rules get the system role.
    augmented_messages = list(messages)
    if evidence:
        augmented_messages = _prepend_to_last_user(messages, f"{evidence}\n\n{AFTER_PASSAGES}")
    if rules:
        # Insert after existing system messages
        insert_idx = 0
        for i, msg in enumerate(augmented_messages):
            if msg.get("role") == "system":
                insert_idx = i + 1
            else:
                break
        augmented_messages.insert(insert_idx, {"role": "system", "content": rules})

    # --- Generate ---
    # An output rail needs the whole answer, so guarded streams are buffered.
    if stream and not rails:
        response = await _stream_response(augmented_messages, options)
        if retrieval_error:
            response.headers["X-NeuralForge-Retrieval"] = "unavailable"
        return response

    result = await _ask_model(augmented_messages, options)
    if result is None:
        return _nim_error_response()

    # --- Output guardrails ---
    response_text = caution = ""
    try:
        response_text = result["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError):
        pass

    if rails and response_text:
        try:
            output_check = await rails.check_output(effective_query, response_text, evidence)
        except BackendUnavailable as exc:
            return _guardrails_error_response(exc)
        if not output_check["allowed"]:
            return _blocked_response("Output blocked by guardrails")
        # Use the potentially modified response
        checked = output_check["response"]
        if _wants_json(options) and checked.startswith(response_text):
            caution = checked[len(response_text):].strip()  # added text would break the JSON
        elif checked != response_text:
            result["choices"][0]["message"]["content"] = checked

    # --- Add provenance metadata ---
    if experts_referenced or retrieval_error or caution:
        provenance = {
            "experts_referenced": experts_referenced,
            "context_injected": bool(evidence),
            "passages": passages,
            "guardrails_applied": guardrails.enabled if guardrails else False,
        }
        if retrieval_error:
            provenance["retrieval_error"] = retrieval_error
        if caution:
            provenance["caution"] = caution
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

def _since(started: float) -> int:
    """Milliseconds since *started*, a ``time.monotonic()`` reading."""
    return round((time.monotonic() - started) * 1000)


async def _stream_response(messages: list[dict], options: dict[str, Any]):
    """Stream SSE chunks from NIM.

    The first chunk is awaited before the response starts, so a backend that
    fails outright still produces a real error status.
    """
    started, usage = time.monotonic(), None
    stream = nim_client.stream_completion(messages, **options)
    try:
        first = await anext(stream)
    except StopAsyncIteration:
        return _nim_error_response()
    except nim_client.ModelRefused:
        raise
    except Exception as exc:
        logger.error("Streaming failed before the first chunk: %s", exc)
        return _nim_error_response()

    async def _generate():
        nonlocal usage
        try:
            yield f"data: {json.dumps(first)}\n\n"
            async for chunk in stream:
                usage = chunk.get("usage") or usage  # sent last, if the client asked
                yield f"data: {json.dumps(chunk)}\n\n"
            yield "data: [DONE]\n\n"
        except Exception as exc:
            logger.error("Streaming error: %s", exc)
            note(error="model stream failed")
            error_chunk = {
                "error": {"message": "NIM stream failed", "type": "server_error"},
            }
            yield f"data: {json.dumps(error_chunk)}\n\n"
        finally:
            _note_model(started, usage)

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


def _prepend_to_last_user(messages: list[dict], text: str) -> list[dict]:
    """Copy *messages* with *text* ahead of the last user message's own content."""
    updated = list(messages)
    for i in range(len(updated) - 1, -1, -1):
        if updated[i].get("role") == "user":
            content = updated[i].get("content")
            joined: Any = (
                [{"type": "text", "text": text}, *content] if isinstance(content, list)
                else f"{text}\n\n{content}"
            )
            updated[i] = {**updated[i], "content": joined}
            break
    return updated


def _guardrails_error_response(exc: Exception):
    """Return 503 when the rails cannot run; never skip them."""
    return JSONResponse(
        status_code=503,
        content={"error": {"message": str(exc), "type": "server_error",
                           "code": "guardrails_unavailable"}},
    )


def _model_refused_response(exc: Exception):
    """Pass on what the model server says is wrong with the request."""
    return JSONResponse(
        status_code=400,
        content={"error": {"message": f"The model refused the request: {exc}",
                           "type": "invalid_request_error", "code": "model_refused"}},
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
