"""Decide who may call the API.

With ``NEURALFORGE_API_KEY`` set, every request except ``/health`` needs the
key.  Without it, only requests addressed to an allowed host name are served,
which keeps a rebound DNS name from reaching a localhost install.  The host
name is whatever the client says, so unless ``NEURALFORGE_BIND`` declares where
the port is published, the client must also be on this machine.  In all cases
a browser may not write from another origin.
"""
import base64
import hmac
import ipaddress
from urllib.parse import urlsplit

from starlette.datastructures import Headers
from starlette.responses import JSONResponse

from forge import config

_OPEN_PATHS = {"/health"}
_READ_METHODS = {"GET", "HEAD", "OPTIONS"}


def _presented_key(headers: Headers) -> str:
    """Return the key from ``X-API-Key``, a bearer token or a Basic password."""
    if "x-api-key" in headers:
        return headers["x-api-key"]
    scheme, _, value = headers.get("authorization", "").partition(" ")
    if scheme.lower() == "bearer":
        return value.strip()
    if scheme.lower() == "basic":
        # Lets a browser prompt for the key; the user name is ignored.
        try:
            return base64.b64decode(value, validate=True).decode().partition(":")[2]
        except ValueError:  # bad base64 or not UTF-8
            return ""
    return ""


def _split(url: str):
    """``urlsplit`` that returns *None* for a value it cannot parse."""
    try:
        return urlsplit(url)
    except ValueError:
        return None


def _is_remote(client) -> bool:
    """True if the connection comes from another network address."""
    try:
        address = ipaddress.ip_address(client[0])
    except (TypeError, ValueError):
        return False  # a Unix socket or an in-process client
    address = getattr(address, "ipv4_mapped", None) or address
    return not address.is_loopback


class AccessMiddleware:
    """Pure ASGI middleware, so streaming responses are not buffered."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] == "http" and scope["path"] not in _OPEN_PATHS:
            refusal = self._refusal(scope)
            if refusal is not None:
                await refusal(scope, receive, send)
                return
        await self.app(scope, receive, send)

    def _refusal(self, scope) -> JSONResponse | None:
        headers = Headers(scope=scope)
        host = headers.get("host", "")

        origin = headers.get("origin")
        if origin and scope["method"] not in _READ_METHODS and getattr(_split(origin), "netloc", None) != host:
            return JSONResponse({"detail": "Cross-origin request refused"}, status_code=403)

        if config.API_KEY:
            presented = _presented_key(headers).encode()
            if not hmac.compare_digest(presented, config.API_KEY.encode()):
                return JSONResponse(
                    {"detail": "A valid API key is required"},
                    status_code=401,
                    headers={"WWW-Authenticate": 'Basic realm="NeuralForge"'},
                )
        elif getattr(_split(f"//{host}"), "hostname", None) not in config.ALLOWED_HOSTS or (
            not config.BIND_DECLARED and _is_remote(scope.get("client"))
        ):
            return JSONResponse(
                {"detail": "Set NEURALFORGE_API_KEY to serve other machines or host names"},
                status_code=403,
            )
        return None
