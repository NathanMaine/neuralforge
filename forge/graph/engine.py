"""GPU-accelerated graph engine for the NeuralForge knowledge graph.

Uses cuGraph when it can run on a GPU, falls back to networkx otherwise.
"""
import logging
import re
import time
from collections import deque
from datetime import datetime
from typing import Optional

import networkx as nx  # type: ignore[import-untyped]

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
        import cudf  # type: ignore[import-not-found]
        import cugraph  # type: ignore[import-not-found]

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


def _terms(text: str) -> str:
    """Lower-case words and marks, spaced so that only whole ones can match."""
    return f" {' '.join(re.findall(r'\w+|[^\w\s]', text.lower()))} "


def _topic_matcher(topic: str):
    """A test for text that contains *topic*, or that *topic* names in full.

    The first finds nodes by part of a name. The second lets a whole question
    find what it mentions.
    """
    needle, terms = topic.lower(), _terms(topic)

    def matches(text: str) -> bool:
        return needle in text.lower() or (bool(text.strip()) and _terms(text) in terms)

    return matches


def _describe(edge: Edge, names: dict[str, str]) -> str:
    """The edge in words: who, how, and what discovery recorded about it."""
    verb = edge.edge_type.value.replace("_", " ")
    if edge.edge_type == EdgeType.incompatible_with:
        verb = f"is {verb}"
    text = (f"{names.get(edge.source_id, edge.source_id)} {verb} "
            f"{names.get(edge.target_id, edge.target_id)}")
    metadata = edge.metadata or {}
    if metadata.get("topic"):
        text += f" on {metadata['topic']}"
    if metadata.get("summary"):
        text += f": {metadata['summary']}"
    return text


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
        self._scores: Optional[dict[str, float]] = None  # PageRank of the loaded graph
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
        self._scores = None
        self._last_reload = time.time()
        self._loaded_revision = self.store.revision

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

    # ------------------------------------------------------------------
    # Mutations
    # ------------------------------------------------------------------

    def add_node(self, **kwargs) -> Node:
        """Add a node via the store. The next query rebuilds the graph."""
        return self.store.add_node(**kwargs)

    def add_edge(self, **kwargs) -> Edge:
        """Add an edge via the store. The next query rebuilds the graph."""
        return self.store.add_edge(**kwargs)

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

    def pagerank(self) -> dict[str, float]:
        """PageRank score of every node by ID, worked out once per loaded graph."""
        self._maybe_reload()
        if self._scores is None:
            if HAS_CUGRAPH:
                self._scores = self._cugraph_pagerank()
            elif self._graph is None or self._graph.number_of_nodes() == 0:
                self._scores = {}
            else:
                self._scores = nx.pagerank(self._graph)
        return self._scores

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

    def _names(self) -> dict[str, str]:
        """Every node's name by ID, for reading many edges in one pass."""
        return dict(zip(self.store.nodes_df["id"], self.store.nodes_df["name"]))

    def _about(self, edge: Edge, matches, names: dict[str, str]) -> bool:
        """True if *matches* accepts an endpoint or what discovery recorded."""
        texts = [names.get(edge.source_id, ""), names.get(edge.target_id, "")]
        texts += [str((edge.metadata or {}).get(key, "")) for key in ("topic", "summary")]
        return any(map(matches, texts))

    def find_contradictions(self, topic: Optional[str] = None) -> list[Contradiction]:
        """Find contradicting edges, optionally about *topic*, a term or a question.

        Each ``contradicts`` or ``incompatible_with`` edge is paired with every
        ``agrees_with`` edge between the same two nodes, or with itself if there
        is none.
        """
        self._maybe_reload()
        edges = self.store.current_edges()
        if edges.empty:
            return []

        names = self._names()
        matches = _topic_matcher(topic or "")
        agreements: dict[frozenset, list[Edge]] = {}
        for _, row in edges[edges["edge_type"] == EdgeType.agrees_with.value].iterrows():
            edge = self.store._row_to_edge(row)
            agreements.setdefault(frozenset((edge.source_id, edge.target_id)), []).append(edge)

        contradictions: list[Contradiction] = []
        kinds = (EdgeType.contradicts.value, EdgeType.incompatible_with.value)
        for _, row in edges[edges["edge_type"].isin(kinds)].iterrows():
            edge = self.store._row_to_edge(row)
            if not self._about(edge, matches, names):
                continue
            for other in agreements.get(frozenset((edge.source_id, edge.target_id)), [edge]):
                contradictions.append(Contradiction(
                    edge_a=edge,
                    edge_b=other,
                    topic=topic or "",
                    explanation=_describe(edge, names),
                ))
        return contradictions

    def expert_authority(self, topic: str) -> list[ExpertRanking]:
        """Rank experts by authority on *topic*, a term or a whole question.

        The score is an expert's PageRank times the number of current edges that
        link them to a node the topic names, other than an expert.
        """
        self._maybe_reload()
        matches = _topic_matcher(topic)
        names = self._names()
        experts = set(self.store.nodes_df.loc[
            self.store.nodes_df["node_type"] == NodeType.expert.value, "id"])
        named = {node for node, name in names.items() if node not in experts and matches(name)}

        counts: dict[str, int] = {}
        edges = self.store.current_edges()
        for source, target in zip(edges["source_id"], edges["target_id"]):
            for expert, other in ((source, target), (target, source)):
                if expert in experts and other in named:
                    counts[expert] = counts.get(expert, 0) + 1
        if not counts:
            return []

        scores = self.pagerank()
        rankings = [
            ExpertRanking(
                expert_id=expert,
                expert_name=names[expert],
                topic=topic,
                score=scores.get(expert, 0.0) * count,
                edge_count=count,
            )
            for expert, count in counts.items()
        ]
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
        names, matches = self._names(), _topic_matcher(topic or "")
        results = []
        for _, row in self.store.edges_df[mask].iterrows():
            edge = self.store._row_to_edge(row)
            if self._about(edge, matches, names):
                results.append(edge)
        return results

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
