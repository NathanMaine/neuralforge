"""A fetched page, feed or sitemap cannot grow past MAX_FETCH_MB, however it is sent."""
import asyncio
import gzip
import io
import logging
import tracemalloc
from unittest.mock import MagicMock, patch

import pytest
import requests
from urllib3.response import HTTPResponse

from forge import config
from forge.ingest import url_guard

_MB = 1024 * 1024
_PACKED = gzip.compress(bytes(100 * _MB), compresslevel=9)  # about 100 KB
_GZIP = {"content-encoding": "gzip"}
# A zlib header and nothing but empty blocks: it unpacks to nothing at all.
_EMPTY_BLOCKS = b"\x78\x9c" + b"\x00\x00\x00\xff\xff" * 100_000


class _Watched(io.BytesIO):
    """A body that counts how much of it was taken off the wire."""

    taken = 0

    def read(self, *args):
        block = super().read(*args)
        self.taken += len(block)
        return block

    def read1(self, *args):
        block = super().read1(*args)
        self.taken += len(block)
        return block


def _replies(*replies):
    """An adapter send that answers each request with the next (status, headers, body)."""
    waiting = list(replies)

    def send(adapter, request, **_kwargs):
        status, headers, body = waiting.pop(0)
        stream = body if isinstance(body, io.BytesIO) else io.BytesIO(body)
        raw = HTTPResponse(body=stream, headers=headers, status=status,
                           preload_content=False)
        return adapter.build_response(request, raw)

    return send


@pytest.fixture(autouse=True)
def one_megabyte_limit(monkeypatch):
    monkeypatch.setattr(config, "MAX_FETCH_MB", 1, raising=False)
    monkeypatch.setattr(url_guard, "_resolve",
                        lambda host: [(2, 1, 6, "", ("93.184.216.34", 0))])


def _fetch(*replies, **kwargs):
    with patch.object(requests.adapters.HTTPAdapter, "send", _replies(*replies)):
        return url_guard.safe_get("http://example.com/", **kwargs)


def _peak_while_refused(*replies) -> int:
    tracemalloc.start()
    try:
        with pytest.raises(url_guard.ResponseTooLarge):
            _fetch(*replies)
        return tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()


def test_a_page_at_the_limit_is_read_whole():
    page = b"a" * _MB

    response = _fetch((200, {}, page))

    assert response.content == page
    assert len(response.text) == _MB


def test_a_compressed_page_within_the_limit_is_unpacked():
    response = _fetch((200, _GZIP, gzip.compress(b"<p>hello</p>")))

    assert response.text == "<p>hello</p>"


def test_a_page_over_the_limit_is_refused():
    with pytest.raises(url_guard.ResponseTooLarge) as refused:
        _fetch((200, {}, b"a" * (_MB + 1)))

    # The scraper already skips anything it cannot request.
    assert isinstance(refused.value, requests.RequestException)


def test_a_small_compressed_reply_cannot_unpack_past_the_limit():
    assert _peak_while_refused((200, _GZIP, _PACKED)) < 8 * _MB


@pytest.mark.parametrize("encoding, body", [
    ("gzip", _PACKED),
    ("gzip", b"labelled gzip, sent plain"),
    ("deflate", _EMPTY_BLOCKS),
], ids=["bomb", "broken", "deflate"])
def test_a_redirect_is_followed_without_reading_its_body(encoding, body):
    # requests would read it, and nothing here ever wants it.
    unwanted = _Watched(body)
    redirect = (302, {"location": "/next", "content-encoding": encoding}, unwanted)

    assert _fetch(redirect, (200, {}, b"ok")).content == b"ok"
    assert unwanted.taken == 0


@pytest.mark.parametrize("encoding", ["deflate", "br", "deflate, gzip", "gzip, gzip"])
def test_a_reply_that_could_hoard_memory_is_refused_unread(encoding, caplog):
    # These can keep everything sent and give back nothing to count.
    if encoding not in HTTPResponse.CONTENT_DECODERS and "," not in encoding:
        pytest.skip("urllib3 does not unpack this here, so it is read as sent")
    body = _Watched(_EMPTY_BLOCKS)

    with caplog.at_level(logging.WARNING, logger="forge.ingest.url_guard"):
        with pytest.raises(requests.RequestException, match="Content-Encoding"):
            _fetch((200, {"content-encoding": encoding}, body))

    assert body.taken == 0
    assert "Content-Encoding" in caplog.text


@pytest.mark.parametrize("encoding, body", [
    ("x-gzip", gzip.compress(b"hello")),
    ("GZIP", gzip.compress(b"hello")),
    ("identity", b"hello"),
    ("none", b"hello"),
    ("utf-8", b"hello"),
    ("identity, identity", b"hello"),
    ("none, none", b"hello"),
])
def test_other_replies_are_still_read(encoding, body):
    assert _fetch((200, {"content-encoding": encoding}, body)).content == b"hello"


def test_only_gzip_is_asked_for():
    sent = _fetch((200, {}, b"ok"), headers={"User-Agent": "test"}).request.headers

    assert sent["Accept-Encoding"] == "gzip"
    assert sent["User-Agent"] == "test"


def test_a_refused_page_is_logged(caplog):
    # Sitemap and feed failures are otherwise skipped without a word.
    with caplog.at_level(logging.WARNING, logger="forge.ingest.url_guard"):
        with pytest.raises(url_guard.ResponseTooLarge):
            _fetch((200, {}, b"a" * (_MB + 1)))

    assert "MAX_FETCH_MB" in caplog.text
    assert "http://example.com/" in caplog.text


def test_refuses_to_start_with_an_unusable_fetch_limit(monkeypatch):
    from forge.api.main import app, lifespan

    monkeypatch.setattr(config, "MAX_FETCH_MB", 0, raising=False)
    # Nothing past the settings check may run.
    monkeypatch.setattr("forge.api.main.GraphStore", MagicMock(side_effect=AssertionError))

    async def start():
        async with lifespan(app):
            pass

    with pytest.raises(RuntimeError, match="MAX_FETCH_MB"):
        asyncio.run(start())
