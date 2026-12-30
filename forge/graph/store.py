"""Parquet-backed persistence for the NeuralForge knowledge graph.

Uses pandas (NOT cuDF) so the store works on any platform without a GPU.
Nodes and edges are stored as DataFrames and persisted to Parquet files.
"""
import json
import logging
import os
from datetime import datetime
from typing import Optional

import numpy as np
import pandas as pd  # type: ignore[import-untyped]

from forge.graph.models import (
    Edge,
    EdgeSource,
    EdgeType,
    GraphStats,
    Node,
    NodeType,
)

logger = logging.getLogger(__name__)

# Column schemas for the DataFrames
_NODE_COLUMNS = ["id", "name", "node_type", "description", "metadata", "created_at"]
_EDGE_COLUMNS = [
    "id",
    "source_id",
    "target_id",
    "edge_type",
    "weight",
    "confidence",
    "source",
    "evidence",
    "metadata",
    "valid_from",
    "valid_to",
    "created_at",
]


class GraphStore:
    """Parquet-backed store for graph nodes and edges.

    Args:
        data_dir: Directory for ``nodes.parquet`` and ``edges.parquet``.
                  Defaults to ``data/graph``.
    """

    def __init__(self, data_dir: Optional[str] = None):
        self.data_dir = data_dir or os.environ.get("GRAPH_DATA_DIR", "data/graph")
        os.makedirs(self.data_dir, exist_ok=True)

        self._nodes_path = os.path.join(self.data_dir, "nodes.parquet")
        self._edges_path = os.path.join(self.data_dir, "edges.parquet")

        self.nodes_df = self._load_or_create(self._nodes_path, _NODE_COLUMNS)
        self.edges_df = self._load_or_create(self._edges_path, _EDGE_COLUMNS)
        self._repair_numbers()
        # Counts changes, so that an engine knows its graph is out of date.
        self.revision = 0
        # Set while a node exists only in memory; cleared by a successful save.
        self.unsaved = False

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _load_or_create(path: str, columns: list[str]) -> pd.DataFrame:
        """Load a Parquet file if it exists, otherwise return an empty DataFrame."""
        if os.path.exists(path):
            return pd.read_parquet(path)
        return pd.DataFrame(columns=columns)

    def _repair_numbers(self) -> None:
        """Give edges stored with NaN or infinite numbers the default instead.

        Earlier versions kept them, and an edge holding one cannot be read,
        changed or deleted.
        """
        for column in ("weight", "confidence"):
            if column in self.edges_df and not self.edges_df.empty:
                numbers = self.edges_df[column].astype(float)
                bad = ~np.isfinite(numbers)
                if bad.any():
                    logger.warning("Set %s to 1.0 on %d edges that had no number", column, bad.sum())
                    self.edges_df[column] = numbers.mask(bad, 1.0)

    @staticmethod
    def _serialize_json(value) -> str:
        """Serialize a value to a JSON string for storage.

        Raises ValueError for what no JSON reply could carry: NaN, infinity and
        broken characters.
        """
        if isinstance(value, str):
            return value
        json.dumps(value, ensure_ascii=False).encode()
        return json.dumps(value, allow_nan=False)

    @staticmethod
    def check_text(*values: Optional[str]) -> None:
        """Raise ValueError for text with broken characters.

        One such value in a row would make every later save fail.
        """
        for value in values:
            if value is not None:
                value.encode()

    @staticmethod
    def _deserialize_json(value: str):
        """Deserialize a JSON string back to a Python object.

        Earlier versions stored NaN, read as None, and broken characters, read as "?".
        """
        if not isinstance(value, str):
            return value
        try:
            loaded = json.loads(value, parse_constant=lambda name: None)
            if "\\ud" in value.lower():
                whole = json.dumps(loaded, ensure_ascii=False).encode(errors="replace")
                loaded = json.loads(whole)
            return loaded
        except (json.JSONDecodeError, TypeError):
            return value

    @staticmethod
    def _nan_to_none(value):
        """Convert pandas NaN to Python None."""
        if pd.isna(value):
            return None
        return value

    def _row_to_node(self, row: pd.Series) -> Node:
        """Convert a DataFrame row to a Node model."""
        return Node(
            id=row["id"],
            name=row["name"],
            node_type=NodeType(row["node_type"]),
            description=self._nan_to_none(row.get("description")),
            metadata=self._deserialize_json(row.get("metadata", "{}")),
            created_at=row["created_at"],
        )

    def _row_to_edge(self, row: pd.Series) -> Edge:
        """Convert a DataFrame row to an Edge model."""
        return Edge(
            id=row["id"],
            source_id=row["source_id"],
            target_id=row["target_id"],
            edge_type=EdgeType(row["edge_type"]),
            weight=float(row.get("weight", 1.0)),
            confidence=float(row.get("confidence", 1.0)),
            source=EdgeSource(row.get("source", "manual")),
            evidence=self._deserialize_json(row.get("evidence", "[]")),
            metadata=self._deserialize_json(row.get("metadata", "{}")),
            valid_from=row["valid_from"],
            valid_to=self._nan_to_none(row.get("valid_to")),
            created_at=row["created_at"],
        )

    # ------------------------------------------------------------------
    # Node CRUD
    # ------------------------------------------------------------------

    def add_node(
        self,
        name: str,
        node_type: NodeType | str,
        description: Optional[str] = None,
        metadata: Optional[dict] = None,
    ) -> Node:
        """Add a new node to the graph. Returns the created Node."""
        if isinstance(node_type, str):
            node_type = NodeType(node_type)

        # Checked before it is kept: a stored row that breaks this model would
        # stop every later load or save.
        node = Node(
            name=name, node_type=node_type, description=description, metadata=metadata or {}
        )
        self.check_text(node.name, node.description)
        row = {
            "id": node.id,
            "name": node.name,
            "node_type": node.node_type.value,
            "description": node.description,
            "metadata": self._serialize_json(node.metadata),
            "created_at": node.created_at,
        }
        self.nodes_df = pd.concat(
            [self.nodes_df, pd.DataFrame([row])], ignore_index=True
        )
        self.unsaved = True
        self.revision += 1
        return node

    def get_node(self, node_id: str) -> Optional[Node]:
        """Get a node by its ID. Returns None if not found."""
        mask = self.nodes_df["id"] == node_id
        matches = self.nodes_df[mask]
        if matches.empty:
            return None
        return self._row_to_node(matches.iloc[0])

    def get_node_by_name(
        self, name: str, node_type: Optional[NodeType] = None
    ) -> Optional[Node]:
        """Get a node by its exact name, optionally restricted to one type."""
        mask = self.nodes_df["name"] == name
        if node_type is not None:
            mask = mask & (self.nodes_df["node_type"] == node_type.value)
        matches = self.nodes_df[mask]
        if matches.empty:
            return None
        return self._row_to_node(matches.iloc[0])

    def get_nodes_by_type(self, node_type: NodeType | str) -> list[Node]:
        """Get all nodes of a specific type."""
        if isinstance(node_type, NodeType):
            node_type = node_type.value
        mask = self.nodes_df["node_type"] == node_type
        return [self._row_to_node(row) for _, row in self.nodes_df[mask].iterrows()]

    def search_nodes(
        self,
        query: str,
        node_type: Optional[NodeType | str] = None,
        limit: int = 20,
    ) -> list[Node]:
        """Search nodes by name substring (case-insensitive).

        Optionally filter by node type. Returns at most ``limit`` results.
        """
        if self.nodes_df.empty:
            return []

        mask = self.nodes_df["name"].str.contains(query, case=False, na=False, regex=False)

        if node_type is not None:
            type_val = node_type.value if isinstance(node_type, NodeType) else node_type
            mask = mask & (self.nodes_df["node_type"] == type_val)

        results = self.nodes_df[mask].head(limit)
        return [self._row_to_node(row) for _, row in results.iterrows()]

    # ------------------------------------------------------------------
    # Edge CRUD
    # ------------------------------------------------------------------

    def add_edge(
        self,
        source_id: str,
        target_id: str,
        edge_type: EdgeType | str,
        weight: float = 1.0,
        confidence: float = 1.0,
        source: EdgeSource | str = EdgeSource.manual,
        evidence: Optional[list[str]] = None,
        metadata: Optional[dict] = None,
    ) -> Edge:
        """Add a new edge to the graph. Returns the created Edge."""
        if isinstance(edge_type, str):
            edge_type = EdgeType(edge_type)
        if isinstance(source, str):
            source = EdgeSource(source)

        now = datetime.now().isoformat()
        edge = Edge(  # checked before it is kept, as in add_node
            source_id=source_id,
            target_id=target_id,
            edge_type=edge_type,
            weight=weight,
            confidence=confidence,
            source=source,
            evidence=evidence or [],
            metadata=metadata or {},
            valid_from=now,
            valid_to=None,
            created_at=now,
        )
        row = {
            "id": edge.id,
            "source_id": edge.source_id,
            "target_id": edge.target_id,
            "edge_type": edge.edge_type.value,
            "weight": edge.weight,
            "confidence": edge.confidence,
            "source": edge.source.value,
            "evidence": self._serialize_json(edge.evidence),
            "metadata": self._serialize_json(edge.metadata),
            "valid_from": now,
            "valid_to": None,
            "created_at": now,
        }
        self.edges_df = pd.concat(
            [self.edges_df, pd.DataFrame([row])], ignore_index=True
        )
        self.revision += 1
        return edge

    def get_edge(self, edge_id: str) -> Optional[Edge]:
        """Get an edge by its ID. Returns None if not found."""
        mask = self.edges_df["id"] == edge_id
        matches = self.edges_df[mask]
        if matches.empty:
            return None
        return self._row_to_edge(matches.iloc[0])

    def update_edge(self, edge_id: str, **fields) -> Optional[Edge]:
        """Update fields on an existing edge. Returns the updated Edge or None."""
        mask = self.edges_df["id"] == edge_id
        if not mask.any():
            return None

        # The whole edge is checked before any of it is changed.
        changed = Edge.model_validate(
            {**self._row_to_edge(self.edges_df[mask].iloc[0]).model_dump(), **fields}
        )
        values = {}
        for key in fields:
            value = getattr(changed, key)
            if key in ("evidence", "metadata"):
                value = self._serialize_json(value)
            if key == "edge_type" and isinstance(value, EdgeType):
                value = value.value
            if key == "source" and isinstance(value, EdgeSource):
                value = value.value
            values[key] = value
        for key, value in values.items():
            self.edges_df.loc[mask, key] = value

        self.revision += 1
        return self._row_to_edge(self.edges_df[mask].iloc[0])

    def expire_edge(self, edge_id: str, valid_to: Optional[str] = None) -> Optional[Edge]:
        """Mark an edge as expired by setting its valid_to timestamp.

        Args:
            edge_id: The edge to expire.
            valid_to: ISO-format timestamp. Defaults to now.

        Returns:
            The updated Edge, or None if not found.
        """
        valid_to = valid_to or datetime.now().isoformat()
        return self.update_edge(edge_id, valid_to=valid_to)

    def current_edges(self) -> pd.DataFrame:
        """Edges that hold now: already started and not yet expired."""
        if self.edges_df.empty:
            return self.edges_df
        now = datetime.now().isoformat()
        return self.edges_df[
            (self.edges_df["valid_from"] <= now)
            & (self.edges_df["valid_to"].isna() | (self.edges_df["valid_to"] >= now))
        ]

    def delete_edge(self, edge_id: str) -> None:
        """Permanently remove an edge from the store."""
        mask = self.edges_df["id"] != edge_id
        self.edges_df = self.edges_df[mask].reset_index(drop=True)
        self.revision += 1

    def get_edges_for_node(
        self,
        node_id: str,
        edge_types: Optional[list[EdgeType | str]] = None,
        as_of: Optional[str] = None,
    ) -> list[Edge]:
        """Get all edges connected to a node (as source or target).

        Args:
            node_id: The node to query.
            edge_types: Optional list of edge types to filter on.
            as_of: ISO-format date for temporal filtering. Only returns edges
                   where ``valid_from <= as_of`` and (``valid_to`` is null or
                   ``valid_to >= as_of``).
        """
        if self.edges_df.empty:
            return []

        mask = (self.edges_df["source_id"] == node_id) | (
            self.edges_df["target_id"] == node_id
        )

        if edge_types:
            type_values = [
                et.value if isinstance(et, EdgeType) else et for et in edge_types
            ]
            mask = mask & self.edges_df["edge_type"].isin(type_values)

        if as_of is not None:
            mask = mask & (self.edges_df["valid_from"] <= as_of)
            mask = mask & (
                self.edges_df["valid_to"].isna() | (self.edges_df["valid_to"] >= as_of)
            )

        return [self._row_to_edge(row) for _, row in self.edges_df[mask].iterrows()]

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save(self) -> None:
        """Write DataFrames to Parquet files.

        Each file is replaced whole, so an interrupted save leaves the previous
        one readable.  The two are replaced one after the other.
        """
        self._replace_parquet(self.nodes_df, self._nodes_path)
        self._replace_parquet(self.edges_df, self._edges_path)
        self.unsaved = False

    @staticmethod
    def _replace_parquet(frame: pd.DataFrame, path: str) -> None:
        temporary = f"{path}.tmp"
        with open(temporary, "wb") as handle:
            frame.to_parquet(handle, index=False)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)

    # ------------------------------------------------------------------
    # Stats
    # ------------------------------------------------------------------

    def get_stats(self) -> GraphStats:
        """Return statistics about the current graph."""
        node_type_counts: dict[str, int] = {}
        if not self.nodes_df.empty:
            node_type_counts = self.nodes_df["node_type"].value_counts().to_dict()

        edge_type_counts: dict[str, int] = {}
        active_edges = 0
        expired_edges = 0
        if not self.edges_df.empty:
            edge_type_counts = self.edges_df["edge_type"].value_counts().to_dict()
            active_edges = int(self.edges_df["valid_to"].isna().sum())
            expired_edges = int(self.edges_df["valid_to"].notna().sum())

        return GraphStats(
            total_nodes=len(self.nodes_df),
            total_edges=len(self.edges_df),
            node_type_counts=node_type_counts,
            edge_type_counts=edge_type_counts,
            active_edges=active_edges,
            expired_edges=expired_edges,
        )
