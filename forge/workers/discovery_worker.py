"""Discovery worker -- compares expert pairs and records relationships.

Wraps :func:`forge.graph.discovery.discover_pair` to run as a
scheduled background task.
"""
import asyncio
import itertools
import logging
import random

from forge.config import DISCOVERY_PAIRS_PER_RUN
from forge.core.qdrant_client import get_all_expert_names, get_collection_info
from forge.core.sync import DataSync
from forge.graph.discovery import discover_pair, create_edge_from_discovery
from forge.graph.engine import GraphEngine
from forge.graph.models import EdgeSource

logger = logging.getLogger(__name__)


def _linked_pairs(engine: GraphEngine) -> set[frozenset[str]]:
    """Expert-name pairs that discovery has already connected."""
    edges = engine.store.edges_df
    if edges.empty:
        return set()
    names = {node.id: node.name for node in engine.get_all_experts()}
    found = edges[edges["source"] == EdgeSource.auto_discovered.value]
    return {
        frozenset((names.get(a, a), names.get(b, b)))
        for a, b in zip(found["source_id"], found["target_id"])
    }


async def run_discovery() -> dict:
    """Run one discovery pass over a sample of unlinked expert pairs.

    Returns
    -------
    dict
        Summary with ``pairs_checked``, ``relationships_found``,
        and ``errors`` counts.
    """
    from forge.api.main import get_graph_engine  # api imports the scheduler

    summary = {"pairs_checked": 0, "relationships_found": 0, "errors": 0}
    engine = get_graph_engine()
    if engine is None:
        return summary

    experts = await asyncio.to_thread(get_all_expert_names)
    # No names can mean an empty knowledge base or a database that is down.
    if not experts and await asyncio.to_thread(get_collection_info) is None:
        logger.error("Discovery could not read the vector database")
        summary["errors"] += 1
    linked = _linked_pairs(engine)
    pairs = [p for p in itertools.combinations(experts, 2) if frozenset(p) not in linked]
    # A random sample, so later runs reach pairs that earlier ones did not.
    pairs = random.sample(pairs, min(DISCOVERY_PAIRS_PER_RUN, len(pairs)))

    for expert_a, expert_b in pairs:
        try:
            result = await discover_pair(expert_a, expert_b)
            if result is not None:
                sync = DataSync(engine)
                sync.register_expert(expert_a)
                sync.register_expert(expert_b)
                if create_edge_from_discovery(engine, result):
                    summary["relationships_found"] += 1
                    engine.store.save()
            summary["pairs_checked"] += 1
        except Exception:
            logger.exception("Error discovering pair %s/%s", expert_a, expert_b)
            summary["errors"] += 1

    logger.info("Discovery pass complete: %s", summary)
    return summary
