"""Fetch only public web addresses on behalf of API callers."""
import ipaddress
import socket
from urllib.parse import urljoin, urlsplit

import requests

_MAX_REDIRECTS = 5
_REDIRECTS = (301, 302, 303, 307, 308)


class BlockedURL(requests.RequestException):
    """The URL is not a public http(s) address."""


def check_url(url: str) -> None:
    """Raise :class:`BlockedURL` unless *url* is http(s) on a public address.

    A name that does not resolve is let through: the request itself then fails.
    A resolver that changes its answer between this check and the request
    (DNS rebinding) is not covered.
    """
    parts = urlsplit(url)
    if parts.scheme not in ("http", "https") or not parts.hostname:
        raise BlockedURL(f"Only http and https URLs can be fetched: {url}")
    try:
        infos = socket.getaddrinfo(parts.hostname, None, proto=socket.IPPROTO_TCP)
    except (socket.gaierror, UnicodeError):
        return
    for info in infos:
        address = ipaddress.ip_address(str(info[4][0]).split("%")[0])
        address = getattr(address, "ipv4_mapped", None) or address
        if not address.is_global or address.is_multicast:
            raise BlockedURL(f"Refusing to fetch a non-public address: {url}")


def safe_get(url: str, **kwargs) -> requests.Response:
    """``requests.get`` that checks the URL and every redirect target."""
    for _ in range(_MAX_REDIRECTS + 1):
        check_url(url)
        response = requests.get(url, allow_redirects=False, **kwargs)
        if response.status_code not in _REDIRECTS:
            return response
        location = response.headers.get("location")
        if not location:
            return response
        url = urljoin(url, location)
    raise BlockedURL(f"Too many redirects: {url}")
