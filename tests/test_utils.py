"""Comprehensive tests for forge.core.utils — 25+ tests."""
import json
import os
import re
import time
from datetime import datetime
from unittest.mock import patch

import pytest

from forge.core.utils import content_hash, moment, now_iso, slugify, write_json


class TestSlugify:
    """Tests for the slugify function."""

    def test_basic_text(self):
        assert slugify("Hello World") == "hello-world"

    def test_uppercase(self):
        assert slugify("ALL CAPS TEXT") == "all-caps-text"

    def test_special_characters(self):
        assert slugify("Hello! @World #2024") == "hello-world-2024"

    def test_multiple_spaces(self):
        assert slugify("hello   world") == "hello-world"

    def test_leading_trailing_spaces(self):
        assert slugify("  hello world  ") == "hello-world"

    def test_consecutive_hyphens(self):
        assert slugify("hello---world") == "hello-world"

    def test_underscores_to_hyphens(self):
        assert slugify("hello_world_test") == "hello-world-test"

    def test_empty_string(self):
        assert slugify("") == ""

    def test_only_special_chars(self):
        assert slugify("!@#$%^&*()") == ""

    def test_mixed_unicode_and_ascii(self):
        result = slugify("cafe & restaurant")
        assert result == "cafe-restaurant"

    def test_numbers_preserved(self):
        assert slugify("version 2.0 release") == "version-20-release"

    def test_leading_hyphens_stripped(self):
        assert slugify("---hello") == "hello"

    def test_trailing_hyphens_stripped(self):
        assert slugify("hello---") == "hello"

    def test_tabs_converted(self):
        assert slugify("hello\tworld") == "hello-world"


class TestContentHash:
    """Tests for the content_hash function."""

    def test_returns_string(self):
        assert isinstance(content_hash("test"), str)

    def test_returns_32_char_hex(self):
        result = content_hash("test")
        assert len(result) == 32
        assert all(c in "0123456789abcdef" for c in result)

    def test_deterministic(self):
        assert content_hash("hello") == content_hash("hello")

    def test_different_inputs_different_hashes(self):
        assert content_hash("hello") != content_hash("world")

    def test_empty_string(self):
        result = content_hash("")
        assert len(result) == 32

    def test_known_md5(self):
        # MD5 of "test" is well-known
        assert content_hash("test") == "098f6bcd4621d373cade4e832627b4f6"


class TestNowIso:
    """Tests for the now_iso function."""

    def test_returns_string(self):
        assert isinstance(now_iso(), str)

    def test_parseable_iso_format(self):
        result = now_iso()
        # Should not raise
        parsed = datetime.fromisoformat(result)
        assert isinstance(parsed, datetime)

    def test_contains_date_components(self):
        result = now_iso()
        # Should contain year, month, day separated by hyphens
        assert re.match(r"\d{4}-\d{2}-\d{2}", result)

    def test_contains_time_component(self):
        result = now_iso()
        assert "T" in result

    def test_it_says_how_far_from_utc_it_is(self):
        assert datetime.fromisoformat(now_iso()).utcoffset() is not None


@pytest.fixture
def new_york(monkeypatch):
    """The clocks there go back one hour on 1 November 2026 at 2:00."""
    monkeypatch.setenv("TZ", "America/New_York")
    time.tzset()
    yield
    monkeypatch.undo()
    time.tzset()


class TestMoment:
    def test_later_is_later_also_when_the_clocks_go_back(self, new_york):
        before, after = "2026-11-01T01:50:00-04:00", "2026-11-01T01:10:00-05:00"
        assert after < before  # as text
        assert moment(before) < moment(after)

    def test_a_time_without_an_offset_is_server_time(self, new_york):
        assert moment("2026-07-01T12:00:00") == moment("2026-07-01T16:00:00+00:00")

    @pytest.mark.parametrize("unreadable", [
        None, "", "last month", 5, "0001-01-01T00:00:00", "0001-01-01T00:00:00+14:00", "9999-12-31T23:59:59-12:00"])
    def test_what_cannot_be_read_is_long_ago(self, unreadable):
        assert moment(unreadable) < moment("1970-01-02T00:00:00")


class TestWriteJson:
    def test_the_folder_is_saved_after_the_file_has_its_name(self, tmp_path):
        """Or else a power cut could bring back the file from before."""
        path, saved, fsync = tmp_path / "a.json", [], os.fsync

        def save(file):
            saved.append((os.fstat(file).st_ino, path.exists()))
            fsync(file)
        with patch("os.fsync", side_effect=save):
            write_json(path, {"a": 1})
        assert saved[-1] == (tmp_path.stat().st_ino, True)

    def test_nothing_stays_open(self, tmp_path):
        before = os.listdir("/dev/fd")
        write_json(tmp_path / "a.json", {"a": 1})
        assert os.listdir("/dev/fd") == before

    def test_a_system_that_cannot_save_a_folder_is_no_problem(self, tmp_path):
        with patch("os.open", side_effect=PermissionError):
            write_json(tmp_path / "a.json", {"a": 1})
        assert json.loads((tmp_path / "a.json").read_text()) == {"a": 1}
