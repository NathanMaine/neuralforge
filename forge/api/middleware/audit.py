"""Request audit log -- one JSON line per request in data/logs/audit.jsonl."""
import json
import logging
import os
import re
import time
from contextvars import ContextVar
from datetime import datetime, timezone
from urllib.parse import unquote_plus
from uuid import uuid4

from starlette.datastructures import MutableHeaders
from starlette.responses import PlainTextResponse

from forge.config import LOG_DIR
from forge.core.utils import redact_url_secrets
from forge.ingest.pii_scrubber import scrub_pii

logger = logging.getLogger(__name__)

_AUDIT_FILE = os.path.join(LOG_DIR, "audit.jsonl")

# The entry of the request being served. Tasks it starts share the same dict.
_current: ContextVar[dict | None] = ContextVar("audit_entry", default=None)


def note(**facts) -> None:
    """Add to the current request's entry. Never pass message or passage text."""
    entry = _current.get()
    if entry is not None:
        entry.update(facts)


def note_chat(**facts) -> None:
    """Add to the ``chat`` part of the current request's entry."""
    entry = _current.get()
    if entry is not None:
        entry.setdefault("chat", {}).update(facts)


def add_request_id(record: logging.LogRecord) -> bool:
    """Logging filter: give each record the id of the request it belongs to."""
    record.request_id = (_current.get() or {}).get("request_id", "-")
    return True


class AuditMiddleware:
    """Pure ASGI middleware, so an entry is written when the reply has ended.

    A streamed reply sends its status first and can still fail or be abandoned.
    """

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        start = time.monotonic()
        client = scope.get("client")
        query = unquote_plus(scope["query_string"].decode("latin-1"))
        if "://" in query:  # a source to remove, which can be a private feed
            # Its token may hold a "+" or "#" that was not encoded: neither may end the match.
            query = redact_url_secrets(re.sub(r"[\s#]", "+", query))
        entry: dict = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "request_id": uuid4().hex[:12],
            "method": scope["method"],
            "path": scrub_pii(scope["path"])[0],
            "query": scrub_pii(query)[0] if query else None,
            "status": 500,
            "elapsed_ms": 0.0,
            "client": client[0] if client else None,
            "error": None,
        }
        started = ended = False

        async def _send(message):
            nonlocal started, ended
            if message["type"] == "http.response.start":
                started = True
                entry["status"] = message["status"]
                MutableHeaders(scope=message)["X-Request-ID"] = entry["request_id"]
            await send(message)
            if message["type"] == "http.response.body":
                ended = not message.get("more_body", False)

        _current.set(entry)
        try:
            await self.app(scope, receive, _send)
            if not ended:
                entry["error"] = entry["error"] or "client left"
        except BaseException as exc:
            # The type only: a message can quote what the request carried.
            entry["error"] = type(exc).__name__
            if isinstance(exc, Exception) and not started:
                # Sent from here because the server's own error reply has no id.
                await PlainTextResponse("Internal Server Error", 500)(scope, receive, _send)
            raise
        finally:
            entry["elapsed_ms"] = round((time.monotonic() - start) * 1000, 2)
            _write_audit(entry)


def _write_audit(entry: dict) -> None:
    """Append an audit entry to the JSONL log file."""
    try:
        os.makedirs(os.path.dirname(_AUDIT_FILE), exist_ok=True)
        with open(_AUDIT_FILE, "a") as f:
            f.write(json.dumps(entry) + "\n")
    except Exception as exc:
        logger.warning("Failed to write audit log: %s", exc)
