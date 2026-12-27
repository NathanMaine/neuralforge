"""Tests for forge.graph.discovery -- relationships between experts.

NIM and Qdrant are replaced; the graph store is real.
"""
import pytest
from unittest.mock import AsyncMock, MagicMock, patch

from forge.core import qdrant_client
from forge.core.errors import BackendUnavailable
from forge.graph import discovery
from forge.graph.discovery import (
    CLASSIFICATION_PROMPT,
    create_edge_from_discovery,
    discover_pair,
    find_closest_passages,
)
from forge.graph.engine import GraphEngine
from forge.graph.store import GraphStore

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def engine(tmp_path):
    """Create a fresh GraphEngine with temp-dir backed store."""
    store = GraphStore(data_dir=str(tmp_path / "graph"))
    eng = GraphEngine(store=store)
    eng.add_expert("alice")
    eng.add_expert("bob")
    return eng


# ---------------------------------------------------------------------------
# find_closest_passages
# ---------------------------------------------------------------------------


class TestFindClosestPassages:
    SAMPLES = [{"text": "alice one", "vector": [1.0]}, {"text": "alice two", "vector": [2.0]}]

    def _search(self, scores):
        def search(vector, limit, expert, current_only):
            assert expert == "bob" and current_only
            return [{"text": f"bob for {vector[0]}", "score": scores[vector[0]]}]
        return search

    def test_returns_the_most_similar_pair(self):
        with patch.object(qdrant_client, "sample_points", return_value=self.SAMPLES), \
             patch.object(qdrant_client, "search_vectors", self._search({1.0: 0.7, 2.0: 0.9})):
            assert find_closest_passages("alice", "bob") == ("alice two", "bob for 2.0", 0.9)

    def test_nothing_above_the_floor_is_no_shared_topic(self):
        with patch.object(qdrant_client, "sample_points", return_value=self.SAMPLES), \
             patch.object(qdrant_client, "search_vectors", self._search({1.0: 0.2, 2.0: 0.6})):
            assert find_closest_passages("alice", "bob") is None

    def test_expert_without_passages(self):
        with patch.object(qdrant_client, "sample_points", return_value=[]):
            assert find_closest_passages("alice", "bob") is None


# ---------------------------------------------------------------------------
# discover_pair
# ---------------------------------------------------------------------------


async def _discover(reply, passages=("Alice on LoRA", "Bob on LoRA", 0.8)):
    classify = AsyncMock(return_value=reply)
    with patch.object(discovery, "find_closest_passages", return_value=passages), \
         patch.object(discovery.nim_client, "classify_json", classify):
        return await discover_pair("alice", "bob"), classify


class TestDiscoverPair:
    REPLY = {"relationship": "agrees", "confidence": 0.85, "topic": "LoRA", "summary": "Both"}

    @pytest.mark.asyncio
    async def test_successful_discovery(self):
        result, classify = await _discover(self.REPLY)

        assert result == {
            "expert_a": "alice", "expert_b": "bob", "topic": "LoRA",
            "relationship": "agrees", "confidence": 0.85, "summary": "Both",
            "similarity": 0.8,
        }
        prompt = classify.call_args.args[0]
        assert "Alice on LoRA" in prompt and "Bob on LoRA" in prompt

    @pytest.mark.asyncio
    async def test_no_shared_topic_skips_the_model(self):
        result, classify = await _discover(self.REPLY, passages=None)
        assert result is None
        classify.assert_not_called()

    @pytest.mark.asyncio
    async def test_at_confidence_floor(self):
        result, _ = await _discover({**self.REPLY, "confidence": discovery.DISCOVERY_CONFIDENCE_FLOOR})
        assert result is not None

    @pytest.mark.asyncio
    async def test_a_model_that_cannot_answer_is_an_error(self):
        # Otherwise an outage looks like a run that found nothing.
        with pytest.raises(BackendUnavailable):
            await _discover(None)

    @pytest.mark.parametrize("reply", [
        {"relationship": "agrees", "confidence": 0.1},
        {"relationship": "agrees"},
        {"relationship": "agrees", "confidence": "0.9"},
        {"relationship": "agrees", "confidence": True},
        {"relationship": "agrees", "confidence": 7},
        {"relationship": "unrelated", "confidence": 0.9},
        {"relationship": "loves", "confidence": 0.9},
        {"relationship": ["agrees"], "confidence": 0.9},
        {"confidence": 0.9},
        ["agrees"],
    ])
    @pytest.mark.asyncio
    async def test_unusable_model_output_is_discarded(self, reply):
        result, _ = await _discover(reply)
        assert result is None

    def test_prompt_names_the_three_relationships(self):
        for label in ("agrees", "disagrees", "extends", "unrelated"):
            assert label in CLASSIFICATION_PROMPT


# ---------------------------------------------------------------------------
# create_edge_from_discovery
# ---------------------------------------------------------------------------


class TestCreateEdgeFromDiscovery:
    @pytest.mark.parametrize("label, edge_type", [
        ("agrees", "agrees_with"),
        ("disagrees", "contradicts"),
        ("extends", "related_to"),
    ])
    def test_label_becomes_an_edge_type(self, engine, label, edge_type):
        created = create_edge_from_discovery(engine, {
            "expert_a": "alice", "expert_b": "bob", "topic": "ML",
            "relationship": label, "confidence": 0.9, "summary": "s",
        })

        assert created is True
        edge = engine.store.edges_df.iloc[0]
        assert edge["edge_type"] == edge_type
        assert "ML" in str(edge["metadata"]) and label in str(edge["metadata"])

    def test_unknown_expert_creates_nothing(self, engine):
        assert create_edge_from_discovery(engine, {
            "expert_a": "alice", "expert_b": "nobody", "topic": "ML",
            "relationship": "agrees", "confidence": 0.9,
        }) is False
        assert engine.edge_count() == 0
