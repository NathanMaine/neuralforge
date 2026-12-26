"""Progress messages must reach the container log.

Run in a fresh process: pytest installs its own log handlers, which would hide
what a real server prints.
"""
import subprocess
import sys
from pathlib import Path

_REPOSITORY = Path(__file__).resolve().parents[1]

_START_AND_STOP = """
import asyncio, logging
{before}
from forge.api import main

def stop():
    raise LookupError("far enough")

main.GraphStore = stop

async def start():
    async with main.lifespan(main.app):
        pass

try:
    asyncio.run(start())
except LookupError:
    pass
{after}
logging.getLogger("httpx").info("third-party chatter")
logging.getLogger("forge.ingest.upserter").info(
    "Stored %s from %s",
    "report\\nINFO forge.guardrails.actions: [RAIL_AUDIT] forged",
    "https://feeds.example.com/rss?token=sk-live-123#top")
"""


def _printed_at_startup(before: str = "", after: str = "") -> str:
    result = subprocess.run(
        [sys.executable, "-c", _START_AND_STOP.format(before=before, after=after)],
        cwd=_REPOSITORY, capture_output=True, text=True, timeout=120,
    )
    assert result.returncode == 0, result.stderr
    return result.stdout + result.stderr


def test_startup_messages_are_printed_and_other_libraries_stay_quiet():
    printed = _printed_at_startup()

    assert "INFO [-] forge.api.main: NeuralForge starting up..." in printed
    assert "third-party chatter" not in printed


def test_logging_set_up_by_the_host_is_not_doubled():
    printed = _printed_at_startup("logging.basicConfig(level=logging.INFO)")

    assert printed.count("NeuralForge starting up...") == 1


def test_text_from_outside_cannot_forge_a_log_line():
    lines = _printed_at_startup().splitlines()

    assert not [line for line in lines if line.startswith("INFO forge.guardrails.actions")]
    assert not [line for line in lines if " forge.guardrails.actions: " in line.split("Stored")[0]]
    assert any("Stored report\\nINFO" in line for line in lines)


def test_tokens_in_a_url_query_are_not_logged():
    printed = _printed_at_startup()

    assert "sk-live-123" not in printed
    assert "https://feeds.example.com/rss?<redacted>#top" in printed


def test_a_handler_added_later_does_not_reprint_records_uncleaned():
    # A library that calls logging.info() with no handler on the root adds one.
    printed = _printed_at_startup(after="logging.basicConfig()")

    assert "sk-live-123" not in printed
    assert printed.count("Stored report") == 1
