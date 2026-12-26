"""MCP server -- JSON-RPC 2.0 handler with TOOL_DISPATCH.

Implements the Model Context Protocol for NeuralForge, providing
17+ tools for search, graph queries, context retrieval, and ingestion.
"""
import json
import logging
from typing import Any

from pydantic import ValidationError, validate_call

from forge import __version__
from forge.mcp.tools import TOOL_DISPATCH, TOOL_DEFINITIONS

logger = logging.getLogger(__name__)


# Standard JSON-RPC 2.0 error codes
PARSE_ERROR = -32700
INVALID_REQUEST = -32600
METHOD_NOT_FOUND = -32601
INVALID_PARAMS = -32602
INTERNAL_ERROR = -32603


def _error_response(
    req_id: Any, code: int, message: str, data: Any = None
) -> dict:
    """Build a JSON-RPC 2.0 error response."""
    resp: dict = {
        "jsonrpc": "2.0",
        "error": {"code": code, "message": message},
        "id": req_id,
    }
    if data is not None:
        resp["error"]["data"] = data
    return resp


def _success_response(req_id: Any, result: Any) -> dict:
    """Build a JSON-RPC 2.0 success response."""
    return {
        "jsonrpc": "2.0",
        "result": result,
        "id": req_id,
    }


def _reports_error(result) -> bool:
    """Tools report failures as a JSON object with an ``error`` key."""
    try:
        parsed = json.loads(result)
    except (TypeError, ValueError):
        return False
    return isinstance(parsed, dict) and "error" in parsed


def _reason(exc: ValidationError) -> str:
    """Which arguments are wrong and why, without repeating their values."""
    return "; ".join(
        f"{'.'.join(map(str, error['loc']))}: {error['msg']}" for error in exc.errors()
    )


async def handle_request(request: dict) -> dict | None:
    """Handle a single JSON-RPC 2.0 request.

    Supports methods:
    - ``initialize`` / ``ping`` -- MCP handshake and keep-alive
    - ``tools/list`` -- list available tools
    - ``tools/call`` -- invoke a tool by name

    Parameters
    ----------
    request:
        Parsed JSON-RPC 2.0 request dict.

    Returns
    -------
    dict or None
        JSON-RPC 2.0 response dict. None for a notification, which is a
        request without an ``id``: it is carried out but not answered.
    """
    response = await _answer(request)
    if isinstance(request, dict) and "method" in request and "id" not in request:
        return None
    return response


async def _answer(request: dict) -> dict:
    if not isinstance(request, dict):
        return _error_response(None, INVALID_REQUEST, "Not a JSON-RPC request object")

    req_id = request.get("id")
    method = request.get("method")
    params = request.get("params")
    if params is None:  # some clients send null for "none"
        params = {}
    if not isinstance(params, dict):
        return _error_response(req_id, INVALID_REQUEST, "'params' must be an object")

    if not method:
        return _error_response(req_id, INVALID_REQUEST, "Missing 'method'")

    try:
        if method == "initialize":
            return _success_response(req_id, {
                "protocolVersion": "2024-11-05",
                "capabilities": {
                    "tools": {"listChanged": False},
                },
                "serverInfo": {
                    "name": "neuralforge-mcp",
                    "version": __version__,
                },
            })

        elif method == "ping":
            return _success_response(req_id, {})

        elif method == "notifications/initialized":
            # Only answered when a client gives it an id, against the protocol.
            return _success_response(req_id, {"acknowledged": True})

        elif method == "tools/list":
            return _success_response(req_id, {
                "tools": TOOL_DEFINITIONS,
            })

        elif method == "tools/call":
            tool_name = params.get("name")
            tool_args = params.get("arguments")
            if tool_args is None:
                tool_args = {}

            if not tool_name:
                return _error_response(req_id, INVALID_PARAMS, "Missing tool 'name'")

            if tool_name not in TOOL_DISPATCH:
                return _error_response(
                    req_id,
                    METHOD_NOT_FOUND,
                    f"Unknown tool: {tool_name}",
                    {"available_tools": list(TOOL_DISPATCH.keys())},
                )

            if not isinstance(tool_args, dict):
                return _error_response(req_id, INVALID_PARAMS, "'arguments' must be an object")

            # An agent may send any types, so they are checked against the tool's own.
            tool: Any = TOOL_DISPATCH[tool_name]
            try:
                result = await validate_call(tool)(**tool_args)
                return _success_response(req_id, {
                    "content": [{"type": "text", "text": str(result)}],
                    "isError": _reports_error(result),
                })
            except Exception as exc:
                # Pydantic titles the error with what was being checked.
                if isinstance(exc, ValidationError) and exc.title == tool.__name__:
                    return _error_response(
                        req_id, INVALID_PARAMS,
                        f"Invalid arguments for tool '{tool_name}': {_reason(exc)}",
                    )
                logger.exception("Tool '%s' failed: %s", tool_name, exc)
                return _success_response(req_id, {
                    "content": [{"type": "text", "text": f"Error: {exc}"}],
                    "isError": True,
                })

        else:
            return _error_response(req_id, METHOD_NOT_FOUND, f"Unknown method: {method}")

    except Exception as exc:
        logger.exception("Internal error handling request: %s", exc)
        return _error_response(req_id, INTERNAL_ERROR, str(exc))


async def handle_batch(requests: list[dict]) -> list[dict]:
    """Handle a batch of JSON-RPC 2.0 requests.

    Parameters
    ----------
    requests:
        List of JSON-RPC 2.0 request dicts.

    Returns
    -------
    list[dict]
        List of JSON-RPC 2.0 response dicts, without the notifications.
    """
    responses = [await handle_request(req) for req in requests]
    return [response for response in responses if response is not None]
