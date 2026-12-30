"""Comprehensive tests for forge.workers -- 15+ tests.

Tests scheduler lifecycle, discovery worker, and scrape worker.
All external dependencies (Qdrant, NIM, blog scraper) are mocked.
"""
import httpx
import pytest
from unittest.mock import AsyncMock, MagicMock, patch

from forge.workers.scheduler import (
    get_scheduler,
    start_scheduler,
    stop_scheduler,
    is_running,
    get_jobs,
)
from forge.workers.discovery_worker import run_discovery
from forge.workers.scrape_worker import run_scrape
from forge.graph.engine import GraphEngine
from forge.graph.store import GraphStore


# ---------------------------------------------------------------------------
# Scheduler
# ---------------------------------------------------------------------------


class TestScheduler:
    """Tests for the scheduler module."""

    def setup_method(self):
        """Reset scheduler state before each test."""
        stop_scheduler()

    def teardown_method(self):
        """Clean up scheduler after each test."""
        stop_scheduler()

    def test_get_scheduler_singleton(self):
        """get_scheduler returns the same instance."""
        s1 = get_scheduler()
        s2 = get_scheduler()
        assert s1 is s2

    def test_is_running_initially_false(self):
        """Scheduler is not running initially."""
        # After stop_scheduler in setup, _scheduler is None
        assert not is_running()

    def test_get_jobs_empty(self):
        """No jobs when scheduler has not been started."""
        assert get_jobs() == []

    @patch("forge.workers.scheduler.AsyncIOScheduler")
    def test_start_scheduler(self, MockScheduler):
        """start_scheduler configures and starts."""
        import forge.workers.scheduler as sched_module

        mock_instance = MagicMock()
        mock_instance.running = False
        mock_instance.get_jobs.return_value = []
        MockScheduler.return_value = mock_instance

        # Reset the singleton
        sched_module._scheduler = None

        assert start_scheduler() is mock_instance

        mock_instance.add_job.assert_called()
        mock_instance.start.assert_called_once()
        # Should have added 3 jobs (discovery + scrape + clean-up)
        assert mock_instance.add_job.call_count == 3

    @pytest.mark.asyncio
    @pytest.mark.parametrize("day, planned", [("wed", "Wed 03:00"), ("off", None)])
    async def test_the_clean_up_runs_once_a_week(self, monkeypatch, day, planned):
        from forge import config

        monkeypatch.setattr(config, "CLEANUP_DAY", day)
        start_scheduler()
        job = get_scheduler().get_job("cleanup_worker")
        stop_scheduler()  # while its event loop is there
        assert (job and f"{job.next_run_time:%a %H:%M}") == planned

    @patch("forge.workers.scheduler.AsyncIOScheduler")
    def test_start_scheduler_already_running(self, MockScheduler):
        """start_scheduler returns existing if already running."""
        import forge.workers.scheduler as sched_module

        mock_instance = MagicMock()
        mock_instance.running = True
        MockScheduler.return_value = mock_instance
        sched_module._scheduler = mock_instance

        assert start_scheduler() is mock_instance

        # Should not add jobs or start again
        mock_instance.add_job.assert_not_called()
        mock_instance.start.assert_not_called()

    def test_stop_scheduler_when_not_running(self):
        """stop_scheduler is safe when nothing is running."""
        stop_scheduler()  # Should not raise

    @patch("forge.workers.scheduler.AsyncIOScheduler")
    def test_stop_scheduler_when_running(self, MockScheduler):
        """stop_scheduler shuts down a running scheduler."""
        import forge.workers.scheduler as sched_module

        mock_instance = MagicMock()
        mock_instance.running = True
        sched_module._scheduler = mock_instance

        stop_scheduler()

        mock_instance.shutdown.assert_called_once_with(wait=False)

    @patch("forge.workers.scheduler.AsyncIOScheduler")
    def test_get_jobs_with_jobs(self, MockScheduler):
        """get_jobs returns job details."""
        import forge.workers.scheduler as sched_module

        mock_job = MagicMock()
        mock_job.id = "test_job"
        mock_job.name = "Test Job"
        mock_job.next_run_time = "2024-01-01T00:00:00"
        mock_job.trigger = "interval[hours=6]"

        mock_instance = MagicMock()
        mock_instance.get_jobs.return_value = [mock_job]
        sched_module._scheduler = mock_instance

        jobs = get_jobs()

        assert len(jobs) == 1
        assert jobs[0]["id"] == "test_job"
        assert jobs[0]["name"] == "Test Job"


# ---------------------------------------------------------------------------
# Discovery Worker
# ---------------------------------------------------------------------------


def _found(a, b):
    return {"expert_a": a, "expert_b": b, "topic": "graphs", "relationship": "agrees",
            "confidence": 0.9, "summary": "", "similarity": 0.8}


@pytest.fixture
def graph(tmp_path):
    engine = GraphEngine(GraphStore(data_dir=str(tmp_path / "graph")))
    with patch("forge.api.main.get_graph_engine", return_value=engine):
        yield engine


def _experts(*names):
    return patch("forge.workers.discovery_worker.get_all_expert_names", return_value=list(names))


def _discover(**kwargs):
    return patch("forge.workers.discovery_worker.discover_pair", new_callable=AsyncMock, **kwargs)


class TestDiscoveryWorker:
    """Tests for the discovery worker."""

    @pytest.mark.asyncio
    async def test_not_enough_experts(self, graph):
        with _experts("alice"):
            result = await run_discovery()
        assert result["pairs_checked"] == 0

    @pytest.mark.parametrize("scroll, errors", [
        ({"side_effect": httpx.ReadTimeout("slow")}, 1),
        ({"side_effect": httpx.ConnectError("refused")}, 1),
        ({"return_value": httpx.Response(404, request=httpx.Request("POST", "http://q"))}, 0),
    ])
    @pytest.mark.asyncio
    async def test_a_failed_name_scan_is_an_error_and_a_new_collection_is_not(
        self, graph, scroll, errors,
    ):
        with patch("forge.core.qdrant_client._post", **scroll):
            result = await run_discovery()
        assert result["errors"] == errors

    @pytest.mark.asyncio
    async def test_relationship_is_saved_to_disk(self, graph, tmp_path):
        with _experts("alice", "bob"), _discover(side_effect=_found):
            result = await run_discovery()

        assert result == {"pairs_checked": 1, "relationships_found": 1, "errors": 0}
        reloaded = GraphEngine(GraphStore(data_dir=str(tmp_path / "graph")))
        reloaded.load()
        assert reloaded.edge_count() == 1
        assert {n.name for n in reloaded.get_all_experts()} == {"alice", "bob"}

    @pytest.mark.asyncio
    async def test_linked_pairs_are_not_asked_again(self, graph):
        with _experts("alice", "bob"), _discover(side_effect=_found) as discover:
            await run_discovery()
            result = await run_discovery()

        assert discover.await_count == 1
        assert result["pairs_checked"] == 0
        assert graph.edge_count() == 1

    @pytest.mark.asyncio
    async def test_later_runs_reach_every_pair(self, graph, monkeypatch):
        monkeypatch.setattr("forge.workers.discovery_worker.DISCOVERY_PAIRS_PER_RUN", 1)
        seen = set()
        with _experts("a", "b", "c"), _discover(return_value=None) as discover:
            for _ in range(60):
                await run_discovery()
        seen = {c.args for c in discover.await_args_list}
        assert seen == {("a", "b"), ("a", "c"), ("b", "c")}

    @pytest.mark.asyncio
    async def test_nothing_found_creates_nothing(self, graph):
        with _experts("alice", "bob"), _discover(return_value=None):
            result = await run_discovery()
        assert result["relationships_found"] == 0
        assert graph.edge_count() == 0

    @pytest.mark.asyncio
    async def test_errors_are_counted(self, graph):
        with _experts("alice", "bob"), _discover(side_effect=RuntimeError("boom")):
            result = await run_discovery()
        assert result["errors"] == 1

    @pytest.mark.asyncio
    async def test_skips_without_a_graph(self):
        with patch("forge.api.main.get_graph_engine", return_value=None), _experts("a", "b"):
            result = await run_discovery()
        assert result["pairs_checked"] == 0


# ---------------------------------------------------------------------------
# Scrape Worker
# ---------------------------------------------------------------------------


class TestScrapeWorker:
    """Tests for scrape_worker.run_scrape."""

    @pytest.mark.asyncio
    @patch("forge.workers.scrape_worker.load_sources", return_value=[])
    async def test_no_sources(self, mock_load):
        """No sources returns zeros."""
        result = await run_scrape()
        assert result["sources_processed"] == 0
        assert result["total_ingested"] == 0

    @pytest.mark.asyncio
    @patch("forge.workers.scrape_worker.scrape_blog", new_callable=AsyncMock)
    @patch("forge.workers.scrape_worker.load_sources")
    async def test_scrape_one_source(self, mock_load, mock_scrape):
        """Scrapes a single source successfully."""
        mock_load.return_value = [
            {"url": "https://a.com", "name": "Test", "creator": "alice"}
        ]
        mock_scrape.return_value = {
            "source": "Test",
            "discovered": 10,
            "extracted": 5,
            "ingested": 15,
            "skipped": 5,
        }

        result = await run_scrape()
        assert result["sources_processed"] == 1
        assert result["total_discovered"] == 10
        assert result["total_ingested"] == 15

    @pytest.mark.asyncio
    @patch("forge.workers.scrape_worker.scrape_blog", new_callable=AsyncMock, side_effect=Exception("oops"))
    @patch("forge.workers.scrape_worker.load_sources")
    async def test_scrape_handles_errors(self, mock_load, mock_scrape):
        """Errors during scraping are counted."""
        mock_load.return_value = [
            {"url": "https://fail.com", "name": "Fail", "creator": "bob"}
        ]

        result = await run_scrape()
        assert result["errors"] == 1
        assert result["sources_processed"] == 0


# ---------------------------------------------------------------------------
# Clean-up Worker
# ---------------------------------------------------------------------------


class TestCleanupWorker:
    @pytest.mark.asyncio
    async def test_it_starts_a_run_and_waits_for_it(self):
        from forge.workers.cleanup_worker import run_cleanup

        done = []

        async def run():
            done.append(True)
        with patch("forge.cleanup.run.start", side_effect=lambda by: run()) as start:
            await run_cleanup()
        start.assert_called_once_with("schedule")
        assert done

    @pytest.mark.asyncio
    async def test_it_leaves_a_run_alone_that_is_going_on(self):
        from forge.cleanup.run import Busy
        from forge.workers.cleanup_worker import run_cleanup

        with patch("forge.cleanup.run.start", side_effect=Busy("already")):
            await run_cleanup()  # says so in the log, and nothing else
