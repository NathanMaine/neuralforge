"""Keeps an expert node in the knowledge graph for every creator in Qdrant."""
import logging

from forge.core import qdrant_client
from forge.graph.engine import GraphEngine

logger = logging.getLogger(__name__)


class DataSync:
    """Registers creators as experts, and finds or adds any that are missing."""

    def __init__(self, graph_engine: GraphEngine):
        self.graph = graph_engine

    def register_expert(self, creator: str, source_type: str = "document") -> bool:
        """Ensure *creator* has an expert node, persisting it if newly created.

        Returns ``True`` when a node was created.
        """
        created = not self.graph.has_expert(creator)
        if created:
            self.graph.add_expert(creator, source_type=source_type)
        # Also covers a node whose earlier save failed.
        if created or self.graph.store.unsaved:
            self.graph.store.save()
        return created

    # ------------------------------------------------------------------
    # Consistency checks
    # ------------------------------------------------------------------

    def check_consistency(self) -> dict:
        """Compare Qdrant creators vs graph expert nodes.

        Returns
        -------
        dict
            ``consistent`` (bool), ``qdrant_only`` (list of creator names
            in Qdrant but not in graph), ``graph_only`` (list of expert
            names in graph but not in Qdrant).
        """
        qdrant_names = set(qdrant_client.get_all_expert_names())
        graph_experts = {
            n.name for n in self.graph.get_all_experts()
        }

        qdrant_only = sorted(qdrant_names - graph_experts)
        graph_only = sorted(graph_experts - qdrant_names)

        return {
            "consistent": len(qdrant_only) == 0 and len(graph_only) == 0,
            "qdrant_only": qdrant_only,
            "graph_only": graph_only,
        }

    # ------------------------------------------------------------------
    # Repair
    # ------------------------------------------------------------------

    def repair(self) -> dict:
        """Create missing graph nodes for Qdrant-only creators.

        Returns
        -------
        dict
            ``repaired`` (int) and ``names`` (list of created expert names).
        """
        status = self.check_consistency()
        created: list[str] = []

        for name in status["qdrant_only"]:
            self.graph.add_expert(name)
            created.append(name)

        return {
            "repaired": len(created),
            "names": created,
        }
