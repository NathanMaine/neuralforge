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
logging.getLogger("httpx").info("third-party chatter")
"""


def _printed_at_startup(before: str = "") -> str:
    result = subprocess.run(
        [sys.executable, "-c", _START_AND_STOP.format(before=before)],
        cwd=_REPOSITORY, capture_output=True, text=True, timeout=120,
    )
    assert result.returncode == 0, result.stderr
    return result.stdout + result.stderr


def test_startup_messages_are_printed_and_other_libraries_stay_quiet():
    printed = _printed_at_startup()

    assert "INFO forge.api.main: NeuralForge starting up..." in printed
    assert "third-party chatter" not in printed


def test_logging_set_up_by_the_host_is_not_doubled():
    printed = _printed_at_startup("logging.basicConfig(level=logging.INFO)")

    assert printed.count("NeuralForge starting up...") == 1
