"""Fetch only public web addresses on behalf of API callers."""
import ipaddress
import re
import socket
from urllib.parse import urljoin, urlsplit

import requests
from requests.utils import requote_uri
from urllib3.util import parse_url

_MAX_REDIRECTS = 5
_REDIRECTS = (301, 302, 303, 307, 308)
_AUTHORITY = re.compile(r"^\s*https?://([^/?#]*)", re.IGNORECASE)
# Characters that URL parsers disagree about, so the host they see can differ.
_AMBIGUOUS = re.compile(r"[\\%@\s\x00-\x1f\x7f]")


class BlockedURL(requests.RequestException):
    """The URL is not a public http(s) address."""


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


def safe_get(url: str, **kwargs) -> requests.Response:
    """``requests.get`` that checks the URL and every redirect target."""
    for _ in range(_MAX_REDIRECTS + 1):
        url = check_url(url)
        try:
            response = requests.get(url, allow_redirects=False, **kwargs)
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
