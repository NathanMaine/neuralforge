"""Static guards for the deployment files (no Docker needed)."""
import re
from pathlib import Path

import yaml

_ROOT = Path(__file__).resolve().parent.parent


def _dockerfile_instructions() -> list[str]:
    text = (_ROOT / "Dockerfile").read_text().replace("\\\n", " ")
    return [ln.strip() for ln in text.splitlines() if ln.strip() and not ln.startswith("#")]


def _compose() -> dict:
    return yaml.safe_load((_ROOT / "docker-compose.yml").read_text())


def test_qdrant_healthcheck_uses_no_tool_missing_from_the_image():
    # qdrant/qdrant ships neither curl nor wget; a check using them never passes
    # and the API, which waits for service_healthy, never starts.
    command = " ".join(_compose()["services"]["qdrant"]["healthcheck"]["test"])
    assert not re.search(r"\b(curl|wget)\b", command)


def test_apt_runs_as_root_and_the_app_does_not():
    # The RAPIDS base image defaults to the unprivileged "rapids" user.
    instructions = _dockerfile_instructions()
    apt = next(i for i, ln in enumerate(instructions) if "apt-get" in ln)
    users_before = [ln for ln in instructions[:apt] if ln.startswith("USER ")]
    assert users_before and users_before[-1] == "USER root"
    assert [ln for ln in instructions if ln.startswith("USER ")][-1] == "USER rapids"


def test_api_runs_a_single_worker_process():
    # The graph store and scheduler live in process memory. Extra workers each
    # hold a private copy, overwrite each other's files and repeat every job.
    command = next(ln for ln in _dockerfile_instructions() if ln.startswith("CMD ["))
    assert '"--workers", "1"' in command or "--workers" not in command


def test_the_unprivileged_user_owns_the_app_directory():
    # Graph files, logs and sources.json are written under /app at runtime.
    assert any("chown -R rapids:conda /app" in ln for ln in _dockerfile_instructions())
