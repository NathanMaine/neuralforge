"""Clean-up worker -- the weekly run that looks for outdated documents.

Wraps :func:`forge.cleanup.run.start` to run as a scheduled background task.
"""
import logging

from forge.cleanup import run

logger = logging.getLogger(__name__)


async def run_cleanup() -> None:
    """Run the clean-up once. What it did and found is in ``GET /api/cleanup``."""
    try:
        await run.start("schedule")
    except run.Busy as exc:
        logger.info("No scheduled clean-up run this time: %s", exc)
