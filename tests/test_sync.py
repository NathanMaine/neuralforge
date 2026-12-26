"""Comprehensive tests for forge.core.sync — DataSync consistency layer.

All Qdrant and embedding calls are mocked so no live services are needed.
"""
import pytest
from unittest.mock import patch

from forge.core.sync import DataSync
from forge.graph.engine import GraphEngine
from forge.graph.store import GraphStore


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def engine(tmp_path):
    """Create a fresh GraphEngine with a temp-dir backed store."""
    store = GraphStore(data_dir=str(tmp_path / "graph"))
    return GraphEngine(store=store)


@pytest.fixture
def sync(engine):
    """Create a DataSync wired to the test engine."""
    return DataSync(graph_engine=engine)


# ---------------------------------------------------------------------------
# ingest_and_sync
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# check_consistency
# ---------------------------------------------------------------------------


class TestCheckConsistency:
    """Tests for DataSync.check_consistency."""

    @patch("forge.core.sync.qdrant_client.get_all_expert_names")
    def test_fully_consistent(self, mock_names, sync, engine):
        """Both stores have the same creators -- consistent=True."""
        mock_names.return_value = ["alice", "bob"]
        engine.add_expert("alice")
        engine.add_expert("bob")

        result = sync.check_consistency()
        assert result["consistent"] is True
        assert result["qdrant_only"] == []
        assert result["graph_only"] == []

    @patch("forge.core.sync.qdrant_client.get_all_expert_names")
    def test_qdrant_only(self, mock_names, sync, engine):
        """Creator in Qdrant but not graph."""
        mock_names.return_value = ["alice", "bob"]
        engine.add_expert("alice")

        result = sync.check_consistency()
        assert result["consistent"] is False
        assert result["qdrant_only"] == ["bob"]
        assert result["graph_only"] == []

    @patch("forge.core.sync.qdrant_client.get_all_expert_names")
    def test_graph_only(self, mock_names, sync, engine):
        """Expert in graph but not Qdrant."""
        mock_names.return_value = ["alice"]
        engine.add_expert("alice")
        engine.add_expert("charlie")

        result = sync.check_consistency()
        assert result["consistent"] is False
        assert result["qdrant_only"] == []
        assert result["graph_only"] == ["charlie"]

    @patch("forge.core.sync.qdrant_client.get_all_expert_names")
    def test_both_empty(self, mock_names, sync):
        """Both stores empty -- consistent."""
        mock_names.return_value = []

        result = sync.check_consistency()
        assert result["consistent"] is True


# ---------------------------------------------------------------------------
# repair
# ---------------------------------------------------------------------------


class TestRepair:
    """Tests for DataSync.repair."""

    @patch("forge.core.sync.qdrant_client.get_all_expert_names")
    def test_repairs_missing_graph_nodes(self, mock_names, sync, engine):
        """Creates graph nodes for Qdrant-only creators."""
        mock_names.return_value = ["alice", "bob"]
        engine.add_expert("alice")

        result = sync.repair()
        assert result["repaired"] == 1
        assert "bob" in result["names"]
        assert engine.has_expert("bob")

    @patch("forge.core.sync.qdrant_client.get_all_expert_names")
    def test_nothing_to_repair(self, mock_names, sync, engine):
        """No repair needed when consistent."""
        mock_names.return_value = ["alice"]
        engine.add_expert("alice")

        result = sync.repair()
        assert result["repaired"] == 0
        assert result["names"] == []

    @patch("forge.core.sync.qdrant_client.get_all_expert_names")
    def test_repair_multiple(self, mock_names, sync, engine):
        """Repairs multiple missing nodes."""
        mock_names.return_value = ["alice", "bob", "charlie"]

        result = sync.repair()
        assert result["repaired"] == 3
        assert sorted(result["names"]) == ["alice", "bob", "charlie"]
