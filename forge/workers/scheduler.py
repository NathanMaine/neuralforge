"""Background task scheduler using APScheduler.

Runs discovery (every 6 hours), blog scraping (daily at 2 AM) and the
clean-up (weekly at 3 AM) as background jobs.
"""
import logging
from typing import Optional

from apscheduler.schedulers.asyncio import AsyncIOScheduler  # type: ignore[import-untyped]

from forge import config
from forge.config import DISCOVERY_INTERVAL_HOURS

logger = logging.getLogger(__name__)

_scheduler: Optional[AsyncIOScheduler] = None


def get_scheduler() -> AsyncIOScheduler:
    """Get or create the singleton scheduler instance.

    Returns
    -------
    AsyncIOScheduler
        The application scheduler.
    """
    global _scheduler
    if _scheduler is None:
        # By default a job that starts a second late is dropped without running.
        _scheduler = AsyncIOScheduler(
            job_defaults={"misfire_grace_time": 3600, "coalesce": True})
    return _scheduler


def start_scheduler() -> AsyncIOScheduler:
    """Configure and start the background scheduler.

    Registers:
    - Discovery worker: runs every ``DISCOVERY_INTERVAL_HOURS`` hours.
    - Scrape worker: runs daily at 2:00 AM.
    - Clean-up worker: runs on ``CLEANUP_DAY`` at 3:00 AM, unless that is ``off``.

    Returns
    -------
    AsyncIOScheduler
        The running scheduler instance.
    """
    scheduler = get_scheduler()

    if scheduler.running:
        logger.warning("Scheduler is already running")
        return scheduler

    # Import workers here to avoid circular imports
    from forge.workers.cleanup_worker import run_cleanup
    from forge.workers.discovery_worker import run_discovery
    from forge.workers.scrape_worker import run_scrape

    # Discovery: every N hours
    scheduler.add_job(
        run_discovery,
        "interval",
        hours=DISCOVERY_INTERVAL_HOURS,
        id="discovery_worker",
        name="Expert Discovery",
        replace_existing=True,
    )

    # Blog scraping: daily at 2 AM
    scheduler.add_job(
        run_scrape,
        "cron",
        hour=2,
        minute=0,
        id="scrape_worker",
        name="Blog Scraper",
        replace_existing=True,
    )

    # Clean-up: once a week at 3 AM
    if config.CLEANUP_DAY != "off":
        scheduler.add_job(
            run_cleanup,
            "cron",
            day_of_week=config.CLEANUP_DAY,
            hour=3,
            minute=0,
            id="cleanup_worker",
            name="Data Clean-up",
            replace_existing=True,
        )

    scheduler.start()
    logger.info(
        "Scheduler started: discovery every %dh, scraping daily at 2 AM, clean-up at 3 AM (day: %s)",
        DISCOVERY_INTERVAL_HOURS, config.CLEANUP_DAY,
    )
    return scheduler


def stop_scheduler() -> None:
    """Shut down the scheduler gracefully."""
    global _scheduler
    if _scheduler is not None and _scheduler.running:
        _scheduler.shutdown(wait=False)
        logger.info("Scheduler stopped")
    _scheduler = None


def is_running() -> bool:
    """Return True if the scheduler is currently running."""
    return _scheduler is not None and _scheduler.running


def get_jobs() -> list[dict]:
    """Return a list of scheduled jobs with their details.

    Returns
    -------
    list[dict]
        Each dict has ``id``, ``name``, ``next_run``, and ``trigger`` keys.
    """
    if _scheduler is None:
        return []

    jobs = []
    for job in _scheduler.get_jobs():
        jobs.append({
            "id": job.id,
            "name": job.name,
            "next_run": str(job.next_run_time) if job.next_run_time else None,
            "trigger": str(job.trigger),
        })
    return jobs
