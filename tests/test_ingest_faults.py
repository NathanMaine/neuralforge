"""Faults in the files and jobs around ingestion are handled, not hidden."""
import io
import json
import zipfile
from datetime import timedelta
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from forge.ingest import blog_scraper
from forge.workers import scheduler


@pytest.fixture
def client():
    with patch("forge.api.main.GraphStore"), \
         patch("forge.api.main.GraphEngine"), \
         patch("forge.api.main.bootstrap_graph", return_value={"skipped": True}), \
         patch("forge.api.main.GuardrailsEngine", return_value=MagicMock(enabled=False)), \
         patch("forge.api.main.start_scheduler"), \
         patch("forge.api.main.stop_scheduler"):
        import forge.api.main as main

        with TestClient(main.app, raise_server_exceptions=False) as test_client:
            yield test_client


@pytest.fixture
def sources_file(monkeypatch, tmp_path):
    path = tmp_path / "data" / "sources.json"
    monkeypatch.setattr(blog_scraper, "_SOURCES_PATH", path)
    monkeypatch.setattr(blog_scraper, "_OLD_SOURCES_PATH", tmp_path / "old.json")
    return path


BLOG = {"url": "https://blog.example", "name": "Blog", "creator": "Ada"}


class TestTheSourceList:
    @pytest.mark.parametrize("damaged", ['[{"url": "https://a.exam', '{"url": "x"}'])
    def test_a_list_that_cannot_be_read_is_not_overwritten(self, client, sources_file, damaged):
        sources_file.parent.mkdir()
        sources_file.write_text(damaged)
        answer = client.post("/api/ingest/sources", json=BLOG)
        assert answer.status_code == 500
        assert "sources.json" in answer.json()["detail"]
        assert sources_file.read_text() == damaged

    def test_a_list_that_cannot_be_read_is_not_reported_as_empty(self, client, sources_file):
        sources_file.parent.mkdir()
        sources_file.write_text("[{")
        answer = client.get("/api/ingest/sources")
        assert answer.status_code == 500 and "sources.json" in answer.json()["detail"]

    @pytest.mark.asyncio
    async def test_the_nightly_run_counts_it_as_an_error(self, sources_file):
        from forge.workers.scrape_worker import run_scrape

        sources_file.parent.mkdir()
        sources_file.write_text("[{")
        assert (await run_scrape())["errors"] == 1

    @pytest.mark.asyncio
    async def test_one_bad_entry_does_not_stop_the_other_sources(self, sources_file):
        from forge.workers.scrape_worker import run_scrape

        sources_file.parent.mkdir()
        sources_file.write_text(json.dumps(["https://a.example", {"name": "no address"}, BLOG]))
        done = {"discovered": 1, "ingested": 1}

        async def scrape(source):
            return done if source["url"] and source["creator"] else {}

        with patch("forge.workers.scrape_worker.scrape_blog", side_effect=scrape):
            result = await run_scrape()
        assert (result["errors"], result["sources_processed"]) == (2, 1)

    def test_an_interrupted_save_leaves_the_old_list(self, sources_file):
        blog_scraper.add_source(**BLOG)
        before = sources_file.read_text()
        with patch("forge.core.utils.json.dump", side_effect=OSError("disk full")), \
             pytest.raises(OSError):
            blog_scraper.add_source(**BLOG)
        assert sources_file.read_text() == before
        assert len(json.loads(before)) == 1


@pytest.mark.asyncio
async def test_a_job_that_starts_late_still_runs(monkeypatch):
    monkeypatch.setattr(scheduler, "_scheduler", None)
    with patch("forge.workers.scrape_worker.run_scrape"), \
         patch("forge.workers.discovery_worker.run_discovery"):
        running = scheduler.start_scheduler()
    try:
        for job in running.get_jobs():
            # A busy or sleeping computer reaches the 2 AM job some minutes late.
            assert timedelta(seconds=job.misfire_grace_time) >= timedelta(minutes=30)
            assert job.coalesce  # several missed runs become one
    finally:
        scheduler.stop_scheduler()


def _zip(**parts):
    packed = io.BytesIO()
    with zipfile.ZipFile(packed, "w") as archive:
        for name, data in parts.items():
            archive.writestr(name.replace("__", "/") + ".xml", data)
    return packed.getvalue()


def _truncated_part():
    text = "<w:p><w:t>" + "word " * 5000 + "</w:t></w:p>"
    packed = io.BytesIO()
    with zipfile.ZipFile(packed, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("word/document.xml", text)
    data = bytearray(packed.getvalue())
    data[60:90] = b"\xff" * 30
    return bytes(data)


def _locked_part():
    data = bytearray(_zip(word__document="<w:p><w:t>secret</w:t></w:p>"))
    data[6] |= 1  # the "encrypted" flag, in both places a zip keeps it
    data[data.find(b"PK\x01\x02") + 8] |= 1
    return bytes(data)


@pytest.mark.parametrize("name, content", [
    ("a.docx", _locked_part()),
    ("a.docx", b"this is not a zip file"),
    ("a.docx", b""),
    ("a.docx", _zip(word__document=b"\xff\xfe<w:p>")),
    ("a.docx", _truncated_part()),
    ("a.docx", _zip(other="nothing Word would write")),
    ("a.csv", b"name,notes\nAda," + b"x" * 200_000),
])
def test_a_damaged_file_is_the_senders_problem(client, name, content):
    with patch("forge.api.routes.ingest.ingest_chunks", new_callable=AsyncMock) as store:
        answer = client.post("/api/ingest/documents", files={"file": (name, content)})
    assert answer.status_code == 400
    assert answer.json()["detail"]
    store.assert_not_called()


@pytest.mark.parametrize("error", [NotImplementedError("zip version 9.9"), OSError(22, "Invalid argument")])
def test_a_zip_the_library_gives_up_on_is_the_senders_problem(client, error):
    with patch("forge.ingest.document_loader.zipfile.ZipFile", side_effect=error):
        assert client.post("/api/ingest/documents", files={"file": ("a.docx", b"x")}).status_code == 400


def test_a_disk_fault_is_not_the_senders_problem(client):
    with patch("forge.ingest.document_loader.zipfile.ZipFile", side_effect=OSError(5, "I/O error")):
        assert client.post("/api/ingest/documents", files={"file": ("a.docx", b"x")}).status_code == 500


@pytest.mark.parametrize("content, kept", [
    ("\n\nname,role\nAda,admin\n", ["name: Ada", "role: admin"]),
    ("Staff list 2026\nname,role\nAda,admin\n", ["Ada", "admin"]),
    ("name,role\nAda,admin,night shift\n", ["name: Ada", "role: admin", "night shift"]),
])
def test_no_cell_of_a_csv_is_dropped(tmp_path, content, kept):
    from forge.ingest.document_loader import load_document

    path = tmp_path / "staff.csv"
    path.write_text(content)
    text = load_document(str(path))["text"]
    assert all(cell in text for cell in kept), text


@pytest.mark.parametrize("wanted", [0, -5])
def test_a_scrape_of_no_articles_is_refused(client, wanted):
    answer = client.post("/api/ingest/blog", json={**BLOG, "max_articles": wanted})
    assert answer.status_code == 422


def test_a_scrape_reads_no_more_articles_than_were_asked_for(client, monkeypatch):
    monkeypatch.setattr(blog_scraper, "SCRAPE_REQUEST_DELAY", 0)
    with patch.object(blog_scraper, "discover_articles", return_value=[f"https://blog.example/{n}" for n in range(5)]), \
         patch.object(blog_scraper, "extract_article", return_value=None) as read:
        client.post("/api/ingest/blog", json={**BLOG, "max_articles": 3})
    assert read.call_count == 3
