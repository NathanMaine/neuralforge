"""Comprehensive tests for forge.config — 40+ tests covering all config values."""
import asyncio
import importlib
import os
from unittest.mock import MagicMock

import pytest


def _reload_config(monkeypatch=None, env_overrides=None):
    """Reload the config module with optional env overrides."""
    if env_overrides:
        for key, value in env_overrides.items():
            monkeypatch.setenv(key, value)
    import forge.config as cfg
    importlib.reload(cfg)
    return cfg


class TestNIMDefaults:
    """Tests for NIM configuration defaults."""

    def test_nim_url_default(self):
        cfg = _reload_config()
        assert cfg.NIM_URL == "http://nim-llm:8000"

    def test_nim_model_default(self):
        cfg = _reload_config()
        assert cfg.NIM_MODEL == "meta/llama-3.1-8b-instruct"

    def test_nim_url_env_override(self, monkeypatch):
        cfg = _reload_config(monkeypatch, {"NIM_URL": "http://custom:9000"})
        assert cfg.NIM_URL == "http://custom:9000"

    def test_nim_model_env_override(self, monkeypatch):
        cfg = _reload_config(monkeypatch, {"NIM_MODEL": "nvidia/nemotron-70b"})
        assert cfg.NIM_MODEL == "nvidia/nemotron-70b"


class TestChatTemplateSettings:
    def test_empty_by_default(self, monkeypatch):
        monkeypatch.delenv("NIM_CHAT_TEMPLATE_KWARGS", raising=False)
        assert _reload_config().NIM_CHAT_TEMPLATE_KWARGS == {}

    def test_a_json_object_is_read(self, monkeypatch):
        cfg = _reload_config(
            monkeypatch, {"NIM_CHAT_TEMPLATE_KWARGS": '{"enable_thinking": false}'})
        assert cfg.NIM_CHAT_TEMPLATE_KWARGS == {"enable_thinking": False}
        monkeypatch.delenv("NIM_CHAT_TEMPLATE_KWARGS")
        _reload_config()

    @pytest.mark.parametrize("value", ["enable_thinking=false", "[1]", "{'a': 1}"])
    def test_anything_else_stops_startup(self, monkeypatch, value):
        monkeypatch.setenv("NIM_CHAT_TEMPLATE_KWARGS", value)
        with pytest.raises(RuntimeError, match="NIM_CHAT_TEMPLATE_KWARGS"):
            _reload_config()
        monkeypatch.delenv("NIM_CHAT_TEMPLATE_KWARGS")
        _reload_config()


def _start_with_model(monkeypatch, name):
    """Run startup with this NIM_MODEL, stopping it before it touches anything."""
    from forge.api import main

    monkeypatch.setattr(main.config, "NIM_MODEL", name)
    monkeypatch.setattr(main.config, "BIND", "127.0.0.1")
    monkeypatch.setattr(main, "GraphStore",
                        MagicMock(side_effect=AssertionError("startup went ahead")))

    async def start():
        async with main.lifespan(main.app):
            pass

    asyncio.run(start())


@pytest.mark.parametrize("image", [
    "nvcr.io/nim/meta/llama-3.1-8b-instruct:latest",
    "registry.corp.example:5000/nim/meta/llama-3.1-8b-instruct:latest",
])
def test_startup_refuses_a_container_image_as_the_model_name(monkeypatch, image):
    # NIM_MODEL used to hold the image, so an older .env still has one there.
    with pytest.raises(RuntimeError, match="NIM_IMAGE"):
        _start_with_model(monkeypatch, image)


@pytest.mark.parametrize("name", [
    "meta/llama-3.1-8b-instruct",
    "llama3.1:8b-instruct-q4_K_M",
    "hf.co/bartowski/Meta-Llama-3.1-8B-Instruct-GGUF:Q4_K_M",
])
def test_startup_accepts_model_names(monkeypatch, name):
    with pytest.raises(AssertionError, match="startup went ahead"):
        _start_with_model(monkeypatch, name)


class TestTritonDefaults:
    """Tests for Triton Inference Server configuration."""

    def test_triton_url_default(self):
        cfg = _reload_config()
        assert cfg.TRITON_URL == "http://triton-embed:8000"

    def test_embed_model_default(self):
        cfg = _reload_config()
        assert cfg.EMBED_MODEL == "embedding"

    def test_embed_cache_ttl_default(self):
        cfg = _reload_config()
        assert cfg.EMBED_CACHE_TTL == 300

    def test_embed_cache_ttl_is_int(self):
        cfg = _reload_config()
        assert isinstance(cfg.EMBED_CACHE_TTL, int)

    def test_embed_cache_max_default(self):
        cfg = _reload_config()
        assert cfg.EMBED_CACHE_MAX == 500

    def test_embed_batch_size_default(self):
        cfg = _reload_config()
        assert cfg.EMBED_BATCH_SIZE == 32

    def test_triton_url_env_override(self, monkeypatch):
        cfg = _reload_config(monkeypatch, {"TRITON_URL": "http://gpu-node:8000"})
        assert cfg.TRITON_URL == "http://gpu-node:8000"

    def test_embed_cache_ttl_env_override(self, monkeypatch):
        cfg = _reload_config(monkeypatch, {"EMBED_CACHE_TTL": "600"})
        assert cfg.EMBED_CACHE_TTL == 600

    def test_embed_batch_size_env_override(self, monkeypatch):
        cfg = _reload_config(monkeypatch, {"EMBED_BATCH_SIZE": "64"})
        assert cfg.EMBED_BATCH_SIZE == 64


class TestQdrantDefaults:
    """Tests for Qdrant vector database configuration."""

    def test_qdrant_url_default(self):
        cfg = _reload_config()
        assert cfg.QDRANT_URL == "http://qdrant:6333"

    def test_qdrant_collection_default(self):
        cfg = _reload_config()
        assert cfg.QDRANT_COLLECTION == "neuralforge"

    def test_qdrant_url_env_override(self, monkeypatch):
        cfg = _reload_config(monkeypatch, {"QDRANT_URL": "http://localhost:6333"})
        assert cfg.QDRANT_URL == "http://localhost:6333"

    def test_qdrant_collection_env_override(self, monkeypatch):
        cfg = _reload_config(monkeypatch, {"QDRANT_COLLECTION": "test_collection"})
        assert cfg.QDRANT_COLLECTION == "test_collection"


class TestGraphDefaults:
    """Tests for cuGraph configuration."""

    def test_graph_data_dir_default(self):
        cfg = _reload_config()
        assert cfg.GRAPH_DATA_DIR == "data/graph"

class TestGuardrailsDefaults:
    """Tests for NeMo Guardrails configuration."""

    def test_guardrails_config_dir_default(self):
        cfg = _reload_config()
        assert cfg.GUARDRAILS_CONFIG_DIR == "forge/guardrails/config"

    def test_guardrails_enabled_default_true(self):
        cfg = _reload_config()
        assert cfg.GUARDRAILS_ENABLED is True

    def test_guardrails_enabled_false(self, monkeypatch):
        cfg = _reload_config(monkeypatch, {"GUARDRAILS_ENABLED": "false"})
        assert cfg.GUARDRAILS_ENABLED is False

    def test_guardrails_enabled_case_insensitive(self, monkeypatch):
        cfg = _reload_config(monkeypatch, {"GUARDRAILS_ENABLED": "FALSE"})
        assert cfg.GUARDRAILS_ENABLED is False

    def test_guardrails_enabled_true_explicit(self, monkeypatch):
        cfg = _reload_config(monkeypatch, {"GUARDRAILS_ENABLED": "True"})
        assert cfg.GUARDRAILS_ENABLED is True


class TestDataAndServerDefaults:
    """Tests for data directories and server configuration."""

    def test_data_dir_default(self):
        cfg = _reload_config()
        assert cfg.DATA_DIR == "data"

    def test_log_dir_default(self):
        cfg = _reload_config()
        assert cfg.LOG_DIR == "data/logs"


class TestSearchConstants:
    """Tests for search-related constants."""

    def test_search_default_limit(self):
        cfg = _reload_config()
        assert cfg.SEARCH_DEFAULT_LIMIT == 10

    def test_search_candidate_multiplier(self):
        cfg = _reload_config()
        assert cfg.SEARCH_CANDIDATE_MULTIPLIER == 3

    def test_bm25_max_keywords(self):
        cfg = _reload_config()
        assert cfg.BM25_MAX_KEYWORDS == 256

    def test_bm25_min_keyword_len(self):
        cfg = _reload_config()
        assert cfg.BM25_MIN_KEYWORD_LEN == 3


class TestIngestionAndDiscovery:
    """Tests for ingestion and discovery configuration."""

    def test_scrape_request_delay_default(self):
        cfg = _reload_config()
        assert cfg.SCRAPE_REQUEST_DELAY == 1.5

    def test_scrape_request_delay_is_float(self):
        cfg = _reload_config()
        assert isinstance(cfg.SCRAPE_REQUEST_DELAY, float)

    def test_scrape_request_timeout_default(self):
        cfg = _reload_config()
        assert cfg.SCRAPE_REQUEST_TIMEOUT == 15

    def test_discovery_interval_hours_default(self):
        cfg = _reload_config()
        assert cfg.DISCOVERY_INTERVAL_HOURS == 6

    def test_discovery_pairs_per_run_default(self):
        cfg = _reload_config()
        assert cfg.DISCOVERY_PAIRS_PER_RUN == 20

    def test_discovery_confidence_floor_default(self):
        cfg = _reload_config()
        assert cfg.DISCOVERY_CONFIDENCE_FLOOR == 0.6

    def test_discovery_confidence_floor_is_float(self):
        cfg = _reload_config()
        assert isinstance(cfg.DISCOVERY_CONFIDENCE_FLOOR, float)

    def test_scrape_request_delay_env_override(self, monkeypatch):
        cfg = _reload_config(monkeypatch, {"SCRAPE_REQUEST_DELAY": "3.0"})
        assert cfg.SCRAPE_REQUEST_DELAY == 3.0

    def test_discovery_interval_env_override(self, monkeypatch):
        cfg = _reload_config(monkeypatch, {"DISCOVERY_INTERVAL_HOURS": "12"})
        assert cfg.DISCOVERY_INTERVAL_HOURS == 12

    def test_discovery_confidence_floor_env_override(self, monkeypatch):
        cfg = _reload_config(monkeypatch, {"DISCOVERY_CONFIDENCE_FLOOR": "0.8"})
        assert cfg.DISCOVERY_CONFIDENCE_FLOOR == 0.8


class TestChatContextBudget:
    def test_default(self, monkeypatch):
        monkeypatch.delenv("CHAT_CONTEXT_TOKENS", raising=False)
        assert _reload_config().CHAT_CONTEXT_TOKENS == 4000

    @pytest.mark.parametrize("value, expected", [("1500", 1500), (" 200 ", 200), ("", 4000)])
    def test_read_from_the_environment(self, monkeypatch, value, expected):
        cfg = _reload_config(monkeypatch, {"CHAT_CONTEXT_TOKENS": value})
        assert cfg.CHAT_CONTEXT_TOKENS == expected
        monkeypatch.delenv("CHAT_CONTEXT_TOKENS")
        _reload_config()

    # Too small a budget would send the model no passage and say nothing.
    @pytest.mark.parametrize("value", ["0", "-5", "199", "4k", "4000.0"])
    def test_anything_else_stops_startup(self, monkeypatch, value):
        monkeypatch.setenv("CHAT_CONTEXT_TOKENS", value)
        with pytest.raises(RuntimeError, match="CHAT_CONTEXT_TOKENS"):
            _reload_config()
        monkeypatch.delenv("CHAT_CONTEXT_TOKENS")
        _reload_config()


class TestCleanUp:
    @pytest.fixture(autouse=True)
    def _put_back(self, monkeypatch):
        names = ("CLEANUP_DAY", "CLEANUP_AUTO", "CLEANUP_WAIT_DAYS", "CLEANUP_TRUSTED",
                 "CLEANUP_QUESTIONS", "CLEANUP_MODEL_CHECKS")
        for name in names:
            monkeypatch.delenv(name, raising=False)
        yield
        for name in names:
            monkeypatch.delenv(name, raising=False)
        _reload_config()

    def test_by_default_nothing_runs_by_itself_and_nobody_is_trusted(self):
        cfg = _reload_config()
        assert (cfg.CLEANUP_AUTO, cfg.CLEANUP_TRUSTED, cfg.CLEANUP_MODEL_CHECKS) == (set(), set(), 200)

    @pytest.mark.parametrize("value, steps", [
        ("", set()), ("mark", {"mark"}), ("mark,hide", {"mark", "hide"}), (" hide , mark ", {"mark", "hide"})])
    def test_marking_and_hiding_can_run_by_themselves(self, monkeypatch, value, steps):
        assert _reload_config(monkeypatch, {"CLEANUP_AUTO": value}).CLEANUP_AUTO == steps

    @pytest.mark.parametrize("value", ["mark,hide,remove", "remove"])
    def test_removing_always_waits_for_a_person(self, monkeypatch, value):
        with pytest.raises(RuntimeError, match="only removed after a person approves"):
            _reload_config(monkeypatch, {"CLEANUP_AUTO": value})

    @pytest.mark.parametrize("value", ["hide", "true", "Mark", "mark hide", "mark,delete"])
    def test_any_other_step_stops_startup(self, monkeypatch, value):
        with pytest.raises(RuntimeError, match="CLEANUP_AUTO must be"):
            _reload_config(monkeypatch, {"CLEANUP_AUTO": value})

    @pytest.mark.parametrize("value, publishers", [
        ("NIST, Department of Defense", {"NIST", "Department of Defense"}), (" NIST , ", {"NIST"})])
    def test_publishers_have_commas_between_them(self, monkeypatch, value, publishers):
        assert _reload_config(monkeypatch, {"CLEANUP_TRUSTED": value}).CLEANUP_TRUSTED == publishers

    def test_the_model_can_be_left_out(self, monkeypatch):
        assert _reload_config(monkeypatch, {"CLEANUP_MODEL_CHECKS": "0"}).CLEANUP_MODEL_CHECKS == 0

    def test_by_default_it_runs_on_sunday_and_waits_30_days(self):
        cfg = _reload_config()
        assert (cfg.CLEANUP_DAY, cfg.CLEANUP_WAIT_DAYS, cfg.CLEANUP_QUESTIONS) == ("sun", 30, [])

    @pytest.mark.parametrize("value, day", [
        ("", "sun"), (" OFF ", "off"), *((day, day) for day in ("mon", "tue", "wed", "thu", "fri", "sat", "sun"))])
    def test_it_can_run_on_another_day_or_never(self, monkeypatch, value, day):
        assert _reload_config(monkeypatch, {"CLEANUP_DAY": value}).CLEANUP_DAY == day

    @pytest.mark.parametrize("value", ["sunday", "0", "mon,tue", "*"])
    def test_any_other_day_stops_startup(self, monkeypatch, value):
        with pytest.raises(RuntimeError, match="CLEANUP_DAY must be mon, tue, .* sun or off"):
            _reload_config(monkeypatch, {"CLEANUP_DAY": value})

    @pytest.mark.parametrize("value", ["0", "-1", "a month"])
    def test_a_document_is_hidden_for_at_least_a_day(self, monkeypatch, value):
        with pytest.raises(RuntimeError, match="CLEANUP_WAIT_DAYS must be a whole number of at least 1"):
            _reload_config(monkeypatch, {"CLEANUP_WAIT_DAYS": value})

    def test_question_sets_have_commas_between_them(self, monkeypatch):
        cfg = _reload_config(monkeypatch, {"CLEANUP_QUESTIONS": "eval/b.jsonl, data/a.jsonl, f, e, d, c,"})
        assert cfg.CLEANUP_QUESTIONS == ["c", "d", "data/a.jsonl", "e", "eval/b.jsonl", "f"]
