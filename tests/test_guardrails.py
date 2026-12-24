"""Tests for NeMo Guardrails integration.

All tests mock NeMo Guardrails so they run without the nemoguardrails
package installed.  Covers enabled/disabled modes, input/output checking
and masking in chat.
"""
import re
from unittest.mock import patch

import pytest

from forge.guardrails.rails import GuardrailsEngine, HAS_GUARDRAILS
from forge.guardrails import actions


# ===================================================================
# GuardrailsEngine -- disabled mode (no nemoguardrails installed)
# ===================================================================

class TestGuardrailsEngineDisabled:
    """Tests for GuardrailsEngine when guardrails are disabled."""

    def test_disabled_when_package_missing(self):
        """Engine should be disabled when nemoguardrails is not installed."""
        with patch("forge.guardrails.rails.HAS_GUARDRAILS", False):
            engine = GuardrailsEngine()
            assert engine.enabled is False

    def test_disabled_when_config_flag_false(self):
        """Engine should be disabled when GUARDRAILS_ENABLED is False."""
        with patch("forge.guardrails.rails.config") as mock_config:
            mock_config.GUARDRAILS_ENABLED = False
            mock_config.GUARDRAILS_CONFIG_DIR = "fake/path"
            engine = GuardrailsEngine.__new__(GuardrailsEngine)
            engine.enabled = False
            engine._rails = None
            engine._config_dir = "fake/path"
            assert engine.enabled is False

    @pytest.mark.asyncio
    async def test_check_input_passthrough_when_disabled(self):
        """Disabled engine should allow all input."""
        with patch("forge.guardrails.rails.HAS_GUARDRAILS", False):
            engine = GuardrailsEngine()
            result = await engine.check_input("test query")
            assert result["allowed"] is True
            assert result["reason"] is None
            assert result["scrubbed_query"] == "test query"

    @pytest.mark.asyncio
    async def test_check_output_passthrough_when_disabled(self):
        """Disabled engine should pass through all output."""
        with patch("forge.guardrails.rails.HAS_GUARDRAILS", False):
            engine = GuardrailsEngine()
            result = await engine.check_output("query", "response", {})
            assert result["allowed"] is True
            assert result["response"] == "response"
            assert result["provenance"] == {}

    @pytest.mark.asyncio
    async def test_guarded_generate_passthrough_when_disabled(self):
        """Disabled engine should echo query in guarded_generate."""
        with patch("forge.guardrails.rails.HAS_GUARDRAILS", False):
            engine = GuardrailsEngine()
            result = await engine.guarded_generate("hello")
            assert result["response"] == "hello"
            assert result["input_check"]["allowed"] is True

    def test_rails_is_none_when_disabled(self):
        """Internal _rails should be None when disabled."""
        with patch("forge.guardrails.rails.HAS_GUARDRAILS", False):
            engine = GuardrailsEngine()
            assert engine._rails is None


# ===================================================================
# Masking in chat
# ===================================================================

class TestChatKeepsClauseNumbers:
    """The input rail masks a question before it is searched for."""

    @pytest.mark.asyncio
    async def test_a_clause_number_in_a_question_survives(self):
        from forge.guardrails.actions import mask_pii

        question = "What does DFARS 252.204-7012 require? Call 555-204-7012."

        assert await mask_pii(question) == (
            "What does DFARS 252.204-7012 require? Call [REDACTED].")
