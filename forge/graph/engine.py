"""GPU-accelerated graph engine for the NeuralForge knowledge graph.

Uses cuGraph when it can run on a GPU, falls back to networkx otherwise.
"""
import logging
import time
from collections import deque
from datetime import datetime
from typing import Optional

import networkx as nx

from forge.graph.models import (
    Contradiction,
    Edge,
    EdgeSource,
    EdgeType,
    ExpertRanking,
    Node,
    NodeType,
    TraversalResult,
)
from forge.graph.store import GraphStore

logger = logging.getLogger(__name__)

# PageRank damping factor: the default in networkx and in cuGraph.
_DAMPING = 0.85


def _can_use_cugraph() -> bool:
    """Run cuGraph once: it imports on a machine whose GPU it cannot use."""
    try:
        import cudf
        import cugraph

        graph = cugraph.Graph(directed=True)
        graph.from_cudf_edgelist(cudf.DataFrame({"src": ["a"], "dst": ["b"]}),
                                 source="src", destination="dst")
        cugraph.pagerank(graph)
    except ImportError:
        return False
    except Exception as exc:  # driver, device and memory faults have their own types
        logger.warning("cuGraph cannot use a GPU here, so graph algorithms run on networkx: %s", exc)
        return False
    return True


HAS_CUGRAPH = _can_use_cugraph()
if HAS_CUGRAPH:
    import cudf
    import cugraph

# How often (seconds) the engine checks whether the store has changed
_DEFAULT_RELOAD_INTERVAL = 300


class GraphEngine:
    """High-level graph engine with cuGraph acceleration and networkx fallback.

    Args:
        store: The underlying ``GraphStore`` for persistence.
        reload_interval: Seconds between automatic reloads from the store.
    """

    def __init__(self, store: GraphStore, reload_interval: int = _DEFAULT_RELOAD_INTERVAL):
        self.store = store
        self._graph = None
        self._edges = None  # the edges the cuGraph graph was built from
        self._pending_nodes: list[dict] = []
        self._pending_edges: list[dict] = []
        self._last_reload: float = 0
        self._loaded_revision: Optional[int] = None
        self._reload_interval = reload_interval

    # ------------------------------------------------------------------
    # Graph loading
    # ------------------------------------------------------------------

    def load(self) -> None:
        """Build (or rebuild) the in-memory graph from the store DataFrames."""
        if HAS_CUGRAPH:
            self._load_cugraph()
        else:
            self._load_networkx()
        self._last_reload = time.time()
        self._loaded_revision = self.store.revision
        self._pending_nodes.clear()
        self._pending_edges.clear()

    def _load_networkx(self) -> None:
        """Build a networkx DiGraph from the store."""
        g = nx.DiGraph()
        for _, row in self.store.nodes_df.iterrows():
            g.add_node(row["id"], name=row["name"], node_type=row["node_type"])
        for _, row in self.store.current_edges().iterrows():
            g.add_edge(
                row["source_id"],
                row["target_id"],
                edge_id=row["id"],
                edge_type=row["edge_type"],
                weight=float(row.get("weight", 1.0)),
                valid_from=row.get("valid_from"),
                valid_to=row.get("valid_to"),
            )
        self._graph = g

    def _load_cugraph(self) -> None:
        """Build a cuGraph graph from the store."""
        self._use_edges(self.store.current_edges())

    def _use_edges(self, edges) -> None:
        self._edges = edges
        self._graph = None if edges.empty else self._cugraph_graph(edges, directed=True)

    @staticmethod
    def _cugraph_graph(edges, directed: bool):
        frame = cudf.DataFrame({"src": edges["source_id"], "dst": edges["target_id"]})
        graph = cugraph.Graph(directed=directed)
        graph.from_cudf_edgelist(frame, source="src", destination="dst")
        return graph

    def _maybe_reload(self) -> None:
        """Reload if the store has changed, or edges may have expired since."""
        if (self.store.revision != self._loaded_revision
                or time.time() - self._last_reload >= self._reload_interval):
            self.load()

    def force_reload(self) -> None:
        """Force an immediate reload of the graph from the store."""
        self.load()

    # ------------------------------------------------------------------
    # Mutations (buffered through the store)
    # ------------------------------------------------------------------

    def add_node(self, **kwargs) -> Node:
        """Add a node via the store and mark graph as needing reload."""
        node = self.store.add_node(**kwargs)
        self._pending_nodes.append({"id": node.id})
        # If we have a networkx graph, update it incrementally
        if self._graph is not None and not HAS_CUGRAPH:
            self._graph.add_node(
                node.id, name=node.name, node_type=node.node_type.value
            )
        return node

    def add_edge(self, **kwargs) -> Edge:
        """Add an edge via the store and mark graph as needing reload."""
        edge = self.store.add_edge(**kwargs)
        self._pending_edges.append({"id": edge.id})
        # Incremental update for networkx
        if self._graph is not None and not HAS_CUGRAPH:
            self._graph.add_edge(
                edge.source_id,
                edge.target_id,
                edge_id=edge.id,
                edge_type=edge.edge_type.value,
                weight=edge.weight,
                valid_from=edge.valid_from,
                valid_to=edge.valid_to,
            )
        return edge

    # ------------------------------------------------------------------
    # Queries
    # ------------------------------------------------------------------

    def traverse(
        self,
        node_id: str,
        depth: int = 2,
        edge_types: Optional[list[EdgeType | str]] = None,
        as_of: Optional[str] = None,
    ) -> TraversalResult:
        """BFS traversal from a node up to ``depth`` hops.

        Follows the edges valid at ``as_of`` (default: now), filtered by
        ``edge_types`` if provided.
        """
        self._maybe_reload()
        as_of = as_of or datetime.now().isoformat()
        if self._graph is None:
            return TraversalResult(root_id=node_id, depth=0)

        visited_nodes: dict[str, Node] = {}
        collected_edges: list[Edge] = []
        queue: deque[tuple[str, int]] = deque([(node_id, 0)])
        visited: set[str] = {node_id}
        max_depth_reached = 0

        while queue:
            current_id, current_depth = queue.popleft()
            if current_depth > depth:
                continue
            max_depth_reached = max(max_depth_reached, current_depth)

            # Get the node from store
            node = self.store.get_node(current_id)
            if node:
                visited_nodes[current_id] = node

            if current_depth == depth:
                continue

            # Get edges through store (respects temporal filtering)
            edges = self.store.get_edges_for_node(
                current_id, edge_types=edge_types, as_of=as_of
            )
            for edge in edges:
                collected_edges.append(edge)
                neighbor = (
                    edge.target_id
                    if edge.source_id == current_id
                    else edge.source_id
                )
                if neighbor not in visited:
                    visited.add(neighbor)
                    queue.append((neighbor, current_depth + 1))

        return TraversalResult(
            root_id=node_id,
            nodes=list(visited_nodes.values()),
            edges=collected_edges,
            depth=max_depth_reached,
        )

    def pagerank(self, personalization: Optional[dict[str, float]] = None) -> dict[str, float]:
        """Compute PageRank scores for all nodes.

        Args:
            personalization: Optional mapping of node IDs to personalization weights.

        Returns:
            Mapping of node ID to PageRank score.
        """
        self._maybe_reload()
        if HAS_CUGRAPH:
            return self._cugraph_pagerank()

        if self._graph is None or self._graph.number_of_nodes() == 0:
            return {}
        return nx.pagerank(self._graph, personalization=personalization)

    def _cugraph_pagerank(self) -> dict[str, float]:
        """PageRank on the GPU, with the nodes that have no edges added back.

        cuGraph sees only the edge list. A node without edges links nowhere, so
        its score, and how much it lowers the others, follow from the result.
        """
        nodes = list(self.store.nodes_df["id"])
        if self._graph is None:
            return dict.fromkeys(nodes, 1 / len(nodes)) if nodes else {}

        result = cugraph.pagerank(self._graph)
        scores = dict(zip(result["vertex"].to_pandas(), result["pagerank"].to_pandas()))
        unlinked = [node for node in nodes if node not in scores]
        if not unlinked:
            return scores

        sources = set(self._edges["source_id"])
        dangling = sum(score for node, score in scores.items() if node not in sources)
        # What every node gets from random jumps and from nodes with no way out.
        share = (1 - _DAMPING + _DAMPING * dangling) / len(scores)
        scale = 1 / (1 + len(unlinked) * share)
        scores = {node: score * scale for node, score in scores.items()}
        scores.update(dict.fromkeys(unlinked, share * scale))
        return scores

    def find_communities(self) -> dict[str, int]:
        """Detect communities using Louvain algorithm.

        Returns:
            Mapping of node ID to community ID.
        """
        self._maybe_reload()
        if self._graph is None:
            if not HAS_CUGRAPH:
                return {}
            # Without edges there is no cuGraph graph; every node stands alone.
            return {node: number for number, node in enumerate(self.store.nodes_df["id"])}

        if HAS_CUGRAPH:
            # cuGraph's Louvain only accepts an undirected graph.
            parts, _ = cugraph.louvain(self._cugraph_graph(self._edges, directed=False))
            found = dict(zip(parts["vertex"].to_pandas(), parts["partition"].to_pandas()))
            # An edge list has no isolated nodes; networkx gives each its own community.
            next_id = max(found.values(), default=-1) + 1
            for node_id in self.store.nodes_df["id"]:
                if node_id not in found:
                    found[node_id] = next_id
                    next_id += 1
            return found

        # networkx louvain works on undirected graphs
        undirected = self._graph.to_undirected()
        if undirected.number_of_nodes() == 0:
            return {}

        communities = nx.community.louvain_communities(undirected, seed=42)
        result: dict[str, int] = {}
        for community_id, members in enumerate(communities):
            for node_id in members:
                result[node_id] = community_id
        return result

    def shortest_path(self, source_id: str, target_id: str) -> list[str]:
        """Find the shortest path between two nodes.

        Returns:
            List of node IDs from source to target, or empty list if no path.
        """
        self._maybe_reload()
        if self._graph is None:
            return []

        graph = self._graph
        if HAS_CUGRAPH:
            # A path over a graph this size needs no GPU: walk the same edges.
            graph = nx.from_pandas_edgelist(
                self._edges, "source_id", "target_id", create_using=nx.DiGraph
            )
            graph.add_nodes_from(self.store.nodes_df["id"])

        try:
            return list(nx.shortest_path(graph, source_id, target_id))
        except (nx.NetworkXNoPath, nx.NodeNotFound):
            return []

    def _matches_topic(self, edge: Edge, topic: Optional[str]) -> bool:
        """True if *topic* names an endpoint or what discovery recorded on the edge."""
        if not topic:
            return True
        needle = topic.lower()
        texts = [
            node.name for node in
            (self.store.get_node(edge.source_id), self.store.get_node(edge.target_id))
            if node
        ]
        metadata = edge.metadata or {}
        texts += [str(metadata.get(key, "")) for key in ("topic", "summary")]
        return any(needle in text.lower() for text in texts)

    def find_contradictions(self, topic: Optional[str] = None) -> list[Contradiction]:
        """Find contradicting edges in the graph.

        Contradictions are pairs of edges where one is ``contradicts`` or
        ``incompatible_with`` and the other is ``agrees_with`` between nodes
        that share a common neighbor.  Standalone contradiction edges are also
        reported.
        """
        self._maybe_reload()
        contradictions: list[Contradiction] = []

        edges = self.store.current_edges()
        if edges.empty:
            return contradictions

        contra_types = {
            EdgeType.contradicts.value,
            EdgeType.incompatible_with.value,
        }
        agree_types = {
            EdgeType.agrees_with.value,
        }

        contra_edges = edges[edges["edge_type"].isin(contra_types)]
        agree_edges = edges[edges["edge_type"].isin(agree_types)]

        # Pair contradiction edges with agreement edges on shared nodes
        for _, c_row in contra_edges.iterrows():
            c_edge = self.store._row_to_edge(c_row)
            if not self._matches_topic(c_edge, topic):
                continue

            for _, a_row in agree_edges.iterrows():
                a_edge = self.store._row_to_edge(a_row)
                nodes_involved = {c_edge.source_id, c_edge.target_id}
                if a_edge.source_id in nodes_involved or a_edge.target_id in nodes_involved:
                    contradictions.append(
                        Contradiction(
                            edge_a=c_edge,
                            edge_b=a_edge,
                            topic=topic or "",
                            explanation=(
                                f"Contradiction between {c_edge.edge_type.value} and "
                                f"{a_edge.edge_type.value}"
                            ),
                        )
                    )

        # Report standalone contradiction edges when no pairs found
        if not contradictions:
            for _, c_row in contra_edges.iterrows():
                c_edge = self.store._row_to_edge(c_row)
                if not self._matches_topic(c_edge, topic):
                    continue
                contradictions.append(
                    Contradiction(
                        edge_a=c_edge,
                        edge_b=c_edge,
                        topic=topic or "",
                        explanation=f"Explicit {c_edge.edge_type.value} relationship",
                    )
                )

        return contradictions

    def expert_authority(self, topic: str) -> list[ExpertRanking]:
        """Rank experts by authority on a topic.

        Authority is based on the number of edges connecting an expert node
        to concept nodes whose name matches the topic, weighted by PageRank.
        """
        self._maybe_reload()
        rankings: list[ExpertRanking] = []

        experts = self.store.get_nodes_by_type(NodeType.expert)
        if not experts:
            return rankings

        pr_scores = self.pagerank()
        now = datetime.now().isoformat()

        for expert in experts:
            edges = self.store.get_edges_for_node(expert.id, as_of=now)
            topic_edge_count = 0
            for edge in edges:
                other_id = (
                    edge.target_id if edge.source_id == expert.id else edge.source_id
                )
                other_node = self.store.get_node(other_id)
                if other_node and topic.lower() in other_node.name.lower():
                    topic_edge_count += 1

            if topic_edge_count > 0:
                score = pr_scores.get(expert.id, 0.0) * topic_edge_count
                rankings.append(
                    ExpertRanking(
                        expert_id=expert.id,
                        expert_name=expert.name,
                        topic=topic,
                        score=score,
                        edge_count=topic_edge_count,
                    )
                )

        rankings.sort(key=lambda r: r.score, reverse=True)
        return rankings

    def find_changes_since(self, date: str, topic: Optional[str] = None) -> list[Edge]:
        """Find edges created or modified since a given date.

        Args:
            date: ISO-format date string.
            topic: Optional topic filter (matches node names).

        Returns:
            List of edges created after ``date``.
        """
        self._maybe_reload()
        if self.store.edges_df.empty:
            return []

        mask = self.store.edges_df["created_at"] >= date
        results = []
        for _, row in self.store.edges_df[mask].iterrows():
            edge = self.store._row_to_edge(row)
            if not self._matches_topic(edge, topic):
                continue
            results.append(edge)
        return results

    def get_graph_as_of(self, date: str):
        """Rebuild the graph with only edges valid at the given date.

        Filters edges where ``valid_from <= date`` and (``valid_to`` is null
        or ``valid_to >= date``), then rebuilds the in-memory graph.

        Returns:
            The engine instance (for chaining).
        """
        if self.store.edges_df.empty:
            if not HAS_CUGRAPH:
                self._graph = nx.DiGraph()
            else:  # pragma: no cover
                self._graph = None
            return self

        mask = self.store.edges_df["valid_from"] <= date
        mask = mask & (
            self.store.edges_df["valid_to"].isna()
            | (self.store.edges_df["valid_to"] >= date)
        )

        if HAS_CUGRAPH:
            self._use_edges(self.store.edges_df[mask])
        else:
            g = nx.DiGraph()
            for _, row in self.store.nodes_df.iterrows():
                g.add_node(row["id"], name=row["name"], node_type=row["node_type"])
            for _, row in self.store.edges_df[mask].iterrows():
                g.add_edge(
                    row["source_id"],
                    row["target_id"],
                    edge_id=row["id"],
                    edge_type=row["edge_type"],
                    weight=float(row.get("weight", 1.0)),
                    valid_from=row.get("valid_from"),
                    valid_to=row.get("valid_to"),
                )
            self._graph = g

        # Keep this view for the queries chained onto it.
        self._loaded_revision = self.store.revision
        self._last_reload = time.time()
        return self

    # ------------------------------------------------------------------
    # Domain-specific convenience methods
    # ------------------------------------------------------------------

    def add_expert(self, name: str, **metadata) -> Node:
        """Add an expert node. Returns existing if name already taken."""
        existing = self.get_expert(name)
        if existing is not None:
            return existing
        return self.add_node(
            name=name,
            node_type=NodeType.expert,
            metadata=metadata if metadata else None,
        )

    def get_expert(self, name: str) -> Optional[Node]:
        """Get an expert node by name."""
        return self.store.get_node_by_name(name, NodeType.expert)

    def get_all_experts(self) -> list[Node]:
        """Return all expert nodes."""
        return self.store.get_nodes_by_type(NodeType.expert)

    def has_expert(self, name: str) -> bool:
        """Check if an expert node exists."""
        return self.get_expert(name) is not None

    def add_concept(self, name: str, **metadata) -> Node:
        """Add a concept node. Returns existing if name already taken."""
        existing = self.store.get_node_by_name(name)
        if existing is not None and existing.node_type == NodeType.concept:
            return existing
        return self.add_node(
            name=name,
            node_type=NodeType.concept,
            metadata=metadata if metadata else None,
        )

    def get_concept(self, name: str) -> Optional[Node]:
        """Get a concept node by name."""
        node = self.store.get_node_by_name(name)
        if node is not None and node.node_type == NodeType.concept:
            return node
        return None

    def get_all_concepts(self) -> list[Node]:
        """Return all concept nodes."""
        return self.store.get_nodes_by_type(NodeType.concept)

    def add_relationship(
        self,
        expert_a: str,
        expert_b: str,
        rel_type: str,
        **metadata,
    ) -> Optional[Edge]:
        """Add a relationship edge between two experts by name."""
        node_a = self.get_expert(expert_a)
        node_b = self.get_expert(expert_b)
        if node_a is None or node_b is None:
            logger.warning(
                "Cannot create relationship: expert(s) not found (%s, %s)",
                expert_a, expert_b,
            )
            return None

        try:
            edge_type = EdgeType(rel_type)
        except ValueError:
            edge_type = EdgeType.related_to

        confidence = metadata.pop("confidence", 1.0)
        return self.add_edge(
            source_id=node_a.id,
            target_id=node_b.id,
            edge_type=edge_type,
            confidence=confidence,
            source=EdgeSource.auto_discovered,
            metadata=metadata if metadata else None,
        )

    def node_count(self) -> int:
        """Total nodes in graph."""
        return len(self.store.nodes_df)

    def edge_count(self) -> int:
        """Total edges in graph."""
        return len(self.store.edges_df)

    def is_empty(self) -> bool:
        """Check if the graph has no nodes."""
        return self.node_count() == 0

    def clear(self) -> None:
        """Clear the entire graph (in-memory only)."""
        import pandas as pd
        from forge.graph.store import _NODE_COLUMNS, _EDGE_COLUMNS
        self.store.nodes_df = pd.DataFrame(columns=_NODE_COLUMNS)
        self.store.edges_df = pd.DataFrame(columns=_EDGE_COLUMNS)
        if not HAS_CUGRAPH:
            self._graph = nx.DiGraph()
        else:  # pragma: no cover
            self._graph = None
