"""The preflight script must run to its summary on supported machines."""
import subprocess
from pathlib import Path

import pytest

_SCRIPT = Path(__file__).resolve().parent.parent / "check_env.sh"


def _preflight(tmp_path: Path, vram: str, **settings) -> str:
    """Run check_env.sh with stand-ins for the GPU tools and Docker."""
    tools = tmp_path / "bin"
    tools.mkdir()
    stubs = {
        "nvidia-smi": f'case "$*" in *memory.total*) echo "{vram}";; *) echo stub;; esac',
        "nvidia-container-cli": "exit 0",
        "docker": 'echo "Docker version 27.0.0"',
    }
    for name, body in stubs.items():
        stub = tools / name
        stub.write_text(f"#!/bin/sh\n{body}\n")
        stub.chmod(0o755)
    env = {"PATH": f"{tools}:/usr/bin:/bin", "NGC_API_KEY": "nvapi-test-key-000000", **settings}
    result = subprocess.run(
        ["bash", str(_SCRIPT)], cwd=tmp_path, env=env, capture_output=True, text=True, timeout=60,
    )
    return result.stdout


# A counter written as ((n++)) returns 1 when n is 0, which ends a `set -e`
# script after its first check.
def test_preflight_reaches_its_summary(tmp_path):
    out = _preflight(tmp_path, "24576")
    assert "VRAM: 24GB" in out
    assert "checks)" in out


@pytest.mark.parametrize("vram", ["[N/A]", "[Not Supported]", ""])
def test_preflight_survives_a_gpu_with_unified_memory(tmp_path, vram):
    # DGX Spark (GB10) reports its memory total as "[N/A]".
    out = _preflight(tmp_path, vram)
    assert "Could not query VRAM" in out
    assert "checks)" in out


def test_preflight_checks_the_ports_that_are_configured(tmp_path):
    out = _preflight(tmp_path, "24576", NEURALFORGE_PORT="18090", NIM_PORT="18000",
                     TRITON_HTTP_PORT="18001", QDRANT_HTTP_PORT="16333")
    for port in ("18090", "18000", "18001", "16333"):
        assert f"Port {port} " in out


def test_preflight_reads_ports_from_env_file_and_the_shell_wins(tmp_path):
    # docker compose reads .env itself, so the documented `bash check_env.sh`
    # has to as well.
    (tmp_path / ".env").write_text(
        "NEURALFORGE_PORT=18090\nNIM_PORT=18000  # moved\nTRITON_HTTP_PORT=\"18001\"\n"
    )

    out = _preflight(tmp_path, "24576", NEURALFORGE_PORT="28090")

    for port in ("28090", "18000", "18001", "6333"):
        assert f"Port {port} " in out
    assert "checks)" in out
