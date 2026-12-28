"""One version number, reported the same everywhere."""
from pathlib import Path

import pytest

import forge
from forge.ingest.blog_scraper import _HEADERS
from forge.mcp.server import handle_request


@pytest.mark.asyncio
async def test_mcp_reports_the_package_version():
    resp = await handle_request({"jsonrpc": "2.0", "id": 1, "method": "initialize"})
    assert resp["result"]["serverInfo"]["version"] == forge.__version__


def test_web_footer_names_the_package_version():
    page = Path(__file__).resolve().parents[1] / "web" / "index.html"
    assert f"NeuralForge v{forge.__version__} |" in page.read_text()


def test_scraper_user_agent_names_the_package_version():
    assert _HEADERS["User-Agent"].startswith(f"NeuralForge/{forge.__version__} ")


def test_the_release_badge_of_the_readme_shows_it():
    badge = Path(__file__).resolve().parents[1] / "docs" / "badges" / "release.svg"
    assert f">v{forge.__version__}<" in badge.read_text()


def test_the_status_note_of_the_readme_names_it():
    readme = Path(__file__).resolve().parents[1] / "README.md"
    note, = [line for line in readme.read_text().splitlines() if line.startswith("> **Status:")]
    assert f"version {forge.__version__} " in note
