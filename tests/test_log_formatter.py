"""What the application's own log handler writes for hostile input."""
import logging
import sys
import time

import pytest

from forge.api.main import _SafeFormatter
from forge.ingest.url_guard import BlockedURL, check_url


def _written(message: str, exc_info=None, args=None) -> str:
    record = logging.LogRecord(
        "forge.test", logging.WARNING, __file__, 1, message, args, exc_info)
    return _SafeFormatter("%(message)s").format(record)


@pytest.mark.parametrize("message", [
    "x:" + "http://" * 20_000,
    "https://" + "a" * 200_000,
    "?" * 200_000,
    "://" * 60_000,
])
def test_a_long_message_is_cleaned_quickly(message):
    started = time.perf_counter()
    _written(message)

    assert time.perf_counter() - started < 1


@pytest.mark.parametrize("message", [
    "Max retries exceeded with url: /p/post-1?token=sk-SECRET (Caused by x)",
    "Refusing HTTPS://feeds.example.com/rss?token=sk-SECRET",
    "Refusing https://reader:sk-SECRET@feeds.example.com/rss",
])
def test_secrets_in_urls_are_not_written(message):
    assert "SECRET" not in _written(message)


def test_the_rest_of_a_url_is_still_readable():
    assert _written("Fetched https://feeds.example.com/rss?key=1#top now") == (
        "Fetched https://feeds.example.com/rss?<redacted>#top now")
    assert _written("Why? Because it is.") == "Why? Because it is."


@pytest.mark.parametrize("character", [
    "\n", "\r", "\x0b", "\x0c", "\x1b", "\x85", "\u2028", "\u2029",
])
def test_control_characters_cannot_break_or_erase_a_line(character):
    written = _written(f"Stored title{character}forged")

    assert character not in written
    assert len(written.splitlines()) == 1


def test_an_exception_message_cannot_start_a_line_of_its_own():
    try:
        raise ValueError("bad\nWARNING forge.guardrails.actions: forged\x1b[2K")
    except ValueError:
        written = _written("failed", sys.exc_info())

    assert "\x1b" not in written
    assert not [line for line in written.splitlines()[1:] if not line.startswith("    ")]


@pytest.mark.parametrize("url", [
    "https://feeds.example.com/rss?name=My Feed&key=sk-SECRET",
    "HTTP://feeds.example.com/rss?name=a\tb&key=sk-SECRET",
    " https://feeds.example.com/rss?name=a\xa0b&key=sk-SECRET",
])
def test_a_spaced_query_does_not_leak_from_a_logged_url(url):
    written = _written("Added source: %s (%s)", args=("My feed", url))

    assert "SECRET" not in written
    assert "feeds.example.com/rss?<redacted>" in written


def test_the_words_after_a_logged_url_are_kept():
    written = _written("Stored %d chunks of %s today",
                       args=(2, "https://feeds.example.com/a?b=1"))

    assert written == "Stored 2 chunks of https://feeds.example.com/a?<redacted> today"


def test_a_refused_url_with_a_spaced_query_does_not_leak():
    with pytest.raises(BlockedURL) as refused:
        check_url("http://127.0.0.1/rss?name=My Feed&key=sk-SECRET")

    assert "SECRET" not in _written("Request failed: %s", args=(refused.value,))
