"""Auto-discover expert relationships via NIM classification.

Finds the two closest stored passages of a pair of experts; if they are close
enough to be about the same thing, the model says whether the experts agree,
disagree or build on each other, and that becomes a graph edge.
"""
import asyncio
import logging
from typing import Optional

from forge.config import DISCOVERY_CONFIDENCE_FLOOR, DISCOVERY_MIN_SIMILARITY
from forge.core import nim_client, qdrant_client
from forge.core.errors import BackendUnavailable
from forge.graph.engine import GraphEngine

logger = logging.getLogger(__name__)

# Passages taken from the first expert when looking for common ground.
_SAMPLE_SIZE = 20

# Model label -> edge type. "extends" has no stated direction, so it stays generic.
_EDGE_TYPES = {"agrees": "agrees_with", "disagrees": "contradicts", "extends": "related_to"}

CLASSIFICATION_PROMPT = (
    "Given related excerpts from two experts, classify their relationship as "
    "one of: agrees, disagrees, extends, or unrelated.\n\n"
    "Expert A ({expert_a}):\n{text_a}\n\n"
    "Expert B ({expert_b}):\n{text_b}\n\n"
    "Respond with JSON only: {{\"relationship\": \"...\", \"confidence\": 0.0-1.0, "
    "\"topic\": \"a few words\", \"summary\": \"brief explanation\"}}"
)


def find_closest_passages(expert_a: str, expert_b: str) -> Optional[tuple[str, str, float]]:
    """Return ``(text_a, text_b, similarity)`` for the pair's closest current passages.

    *None* when nothing reaches ``DISCOVERY_MIN_SIMILARITY``. Blocking.
    """
    best: Optional[tuple[str, str, float]] = None
    for point in qdrant_client.sample_points(expert_a, _SAMPLE_SIZE):
        for hit in qdrant_client.search_vectors(
                point["vector"], limit=1, expert=expert_b, current_only=True):
            if hit["score"] >= DISCOVERY_MIN_SIMILARITY and (best is None or hit["score"] > best[2]):
                best = (point["text"], hit["text"], hit["score"])
    return best


async def discover_pair(expert_a: str, expert_b: str) -> Optional[dict]:
    """Discover the relationship between two experts.

    Returns
    -------
    dict or None
        ``expert_a``, ``expert_b``, ``topic``, ``relationship``,
        ``confidence``, ``summary`` and ``similarity``. *None* when they share
        no topic, or the model reports no usable relationship.
    """
    passages = await asyncio.to_thread(find_closest_passages, expert_a, expert_b)
    if passages is None:
        return None
    text_a, text_b, similarity = passages

    result = await nim_client.classify_json(CLASSIFICATION_PROMPT.format(
        expert_a=expert_a, expert_b=expert_b, text_a=text_a, text_b=text_b,
    ))

    if result is None:
        raise BackendUnavailable("language model")

    # Model output is untrusted: only a known label with a sane score counts.
    if not isinstance(result, dict):
        return None
    relationship = result.get("relationship")
    confidence = result.get("confidence")
    if not isinstance(relationship, str) or relationship not in _EDGE_TYPES:
        return None
    if isinstance(confidence, bool) or not isinstance(confidence, (int, float)):
        return None
    if not DISCOVERY_CONFIDENCE_FLOOR <= confidence <= 1.0:
        return None

    return {
        "expert_a": expert_a,
        "expert_b": expert_b,
        "topic": str(result.get("topic", ""))[:80],
        "relationship": relationship,
        "confidence": float(confidence),
        "summary": str(result.get("summary", ""))[:500],
        "similarity": similarity,
    }


def create_edge_from_discovery(engine: GraphEngine, result: dict) -> bool:
    """Add the edge for a discovery result. Returns ``True`` if one was added."""
    edge = engine.add_relationship(
        result["expert_a"],
        result["expert_b"],
        rel_type=_EDGE_TYPES[result["relationship"]],
        relationship=result["relationship"],
        topic=result["topic"],
        confidence=result["confidence"],
        summary=result.get("summary", ""),
    )
    if edge is None:
        return False
    logger.info(
        "Created edge: %s -[%s]-> %s (topic=%s, conf=%.2f)",
        result["expert_a"], result["relationship"], result["expert_b"],
        result["topic"], result["confidence"],
    )
    return True
