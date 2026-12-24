"""Fetch only public web addresses on behalf of API callers."""
import ipaddress
import logging
import re
import socket
from urllib.parse import urljoin, urlsplit

import requests
from requests.utils import requote_uri
from urllib3.response import HTTPResponse
from urllib3.util import parse_url

from forge import config

logger = logging.getLogger(__name__)

_BLOCK = 64 * 1024
_MAX_REDIRECTS = 5
_REDIRECTS = (301, 302, 303, 307, 308)
_AUTHORITY = re.compile(r"^\s*https?://([^/?#]*)", re.IGNORECASE)
# Characters that URL parsers disagree about, so the host they see can differ.
_AMBIGUOUS = re.compile(r"[\\%@\s\x00-\x1f\x7f]")


class BlockedURL(requests.RequestException):
    """The URL is not a public http(s) address."""


class ResponseTooLarge(requests.RequestException):
    """The reply is larger than MAX_FETCH_MB once unpacked."""


class UnreadableEncoding(requests.RequestException):
    """The reply is packed in a way that cannot be unpacked within the limit."""


def _shown(url: str) -> str:
    """A URL for a message, encoded so that the log filter sees where it ends."""
    return repr(requote_uri(url))


def _resolve(host: str) -> list:
    return socket.getaddrinfo(host, None, proto=socket.IPPROTO_TCP)


def check_url(url: str) -> str:
    """Return *url* exactly as it will be requested, if that is a public address.

    Raises :class:`BlockedURL` for anything else, including a URL with
    credentials or an unusual host, and a name that does not resolve.  A
    resolver that changes its answer between this check and the request
    (DNS rebinding) is not covered.
    """
    authority = _AUTHORITY.match(url)
    if not authority or _AMBIGUOUS.search(authority.group(1)):
        raise BlockedURL(f"Only plain http and https URLs can be fetched: {_shown(url)}")
    try:
        # Check what requests will send, not the text we were given.
        prepared = requests.Request("GET", url.strip()).prepare().url or ""
        host = urlsplit(prepared).hostname
        connects_to = (parse_url(prepared).host or "").strip("[]").lower()
        if not host or host != connects_to or "%" in host:
            raise BlockedURL(f"Cannot tell which host this URL names: {_shown(url)}")
        infos = _resolve(host)
    except (ValueError, OSError, requests.RequestException) as exc:
        if isinstance(exc, BlockedURL):
            raise
        raise BlockedURL(f"Cannot resolve or parse this URL: {_shown(url)}") from exc
    for info in infos:
        address = ipaddress.ip_address(str(info[4][0]).split("%")[0])
        address = getattr(address, "ipv4_mapped", None) or address
        if not address.is_global or address.is_multicast:
            raise BlockedURL(f"Refusing to fetch a non-public address: {_shown(url)}")
    return prepared


def _can_be_counted(response: requests.Response) -> bool:
    """Whether unpacking the body gives back data as it goes, to count."""
    encoding = response.headers.get("content-encoding", "").lower()
    if encoding in ("gzip", "x-gzip"):
        return True
    # urllib3 also unpacks other names, alone or in a list, and those can keep
    # all they are sent and give back nothing.  Unknown names are read as sent.
    named = {name.strip() for name in encoding.split(",")}
    return named.isdisjoint(HTTPResponse.CONTENT_DECODERS)


def _read_within_limit(response: requests.Response, **_kwargs) -> requests.Response:
    """Response hook: read the body, giving up once it passes MAX_FETCH_MB.

    It runs before requests reads anything itself.  The body of a redirect is
    never wanted, so none of it is read.
    """
    if response.is_redirect:
        response.close()
        response._content = b""
        response._content_consumed = True  # type: ignore[attr-defined]
        return response
    if not _can_be_counted(response):
        response.close()
        reason = f"Content-Encoding {response.headers['content-encoding']!r} is not unpacked"
        logger.warning("Not reading %s: %s", _shown(response.url), reason)
        raise UnreadableEncoding(f"{reason}: {_shown(response.url)}")
    body = bytearray()
    for block in response.iter_content(_BLOCK):
        body += block
        if len(body) > config.MAX_FETCH_MB * 1024 * 1024:
            response.close()
            logger.warning("Not reading %s: larger than MAX_FETCH_MB (%d)",
                           _shown(response.url), config.MAX_FETCH_MB)
            raise ResponseTooLarge(f"Larger than MAX_FETCH_MB: {_shown(response.url)}")
    response._content = bytes(body)
    return response


def safe_get(url: str, **kwargs) -> requests.Response:
    """``requests.get`` that checks every address and limits every reply."""
    # gzip is the one compression that is unpacked, so ask for nothing else.
    kwargs["headers"] = {**(kwargs.get("headers") or {}), "Accept-Encoding": "gzip"}
    for _ in range(_MAX_REDIRECTS + 1):
        url = check_url(url)
        try:
            response = requests.get(url, allow_redirects=False,
                                    hooks={"response": _read_within_limit}, **kwargs)
        except ValueError as exc:  # requests parses the redirect target itself
            raise BlockedURL(f"Unusable response from {_shown(url)}") from exc
        if response.status_code not in _REDIRECTS:
            return response
        location = response.headers.get("location")
        if not location:
            return response
        try:
            # Header bytes arrive decoded as latin-1, and sites send UTF-8.
            url = urljoin(url, location.encode("latin-1").decode("utf-8"))
        except ValueError as exc:
            raise BlockedURL(f"Unusable redirect target: {location!r}") from exc
    raise BlockedURL(f"Too many redirects: {_shown(url)}")
