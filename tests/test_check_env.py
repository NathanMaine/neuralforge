"""The preflight script must run to its summary on supported machines."""
import subprocess
from pathlib import Path

import pytest

_SCRIPT = Path(__file__).resolve().parent.parent / "check_env.sh"


def _preflight(tmp_path: Path, vram: str, extra_tools: dict | None = None, **settings) -> str:
    """Run check_env.sh with stand-ins for the GPU tools and Docker."""
    tools = tmp_path / "bin"
    tools.mkdir()
    stubs = {
        "nvidia-smi": f'case "$*" in *memory.total*) echo "{vram}";; *) echo stub;; esac',
        "nvidia-container-cli": "exit 0",
        "docker": 'echo "Docker version 27.0.0"',
    }
    for name, body in {**stubs, **(extra_tools or {})}.items():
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


def _line(out: str, label: str) -> str:
    return next(ln for ln in out.splitlines() if label in ln)


@pytest.mark.parametrize("env_file", [None, "# NGC_API_KEY=\n", "NGC_API_KEY=\n", 'NGC_API_KEY=""\n'])
def test_preflight_passes_without_an_ngc_key(tmp_path, env_file):
    # The default NIM image and model download without one.
    if env_file is not None:
        (tmp_path / ".env").write_text(env_file)

    line = _line(_preflight(tmp_path, "24576", NGC_API_KEY=""), "NGC_API_KEY")

    assert "PASS" in line and "not set" in line


def test_preflight_says_to_delete_the_old_placeholder_key(tmp_path):
    # Older copies of .env.example shipped it, and compose still passes it to the NIM.
    (tmp_path / ".env").write_text("NGC_API_KEY=your-ngc-api-key-here\n")

    line = _line(_preflight(tmp_path, "24576", NGC_API_KEY=""), "NGC_API_KEY")

    assert "WARN" in line and "delete" in line


@pytest.mark.parametrize("env_file", [
    "NGC_API_KEY=nvapi-abcd1234wxyz\n",
    "export NGC_API_KEY=nvapi-abcd1234wxyz\n",
    'NGC_API_KEY="nvapi-abcd1234wxyz"  # mine\n',
])
def test_preflight_finds_a_key_in_the_env_file_and_masks_it(tmp_path, env_file):
    (tmp_path / ".env").write_text(env_file)

    out = _preflight(tmp_path, "24576", NGC_API_KEY="")

    assert "set (nvap...wxyz)" in _line(out, "NGC_API_KEY")
    assert "abcd1234" not in out


# NVIDIA lists driver 580 or later for the default NIM.
@pytest.mark.parametrize("driver, verdict", [
    ("595.84", "PASS"), ("580.65.06", "PASS"), ("579.99.01", "WARN"), ("550.144.03", "WARN"),
])
def test_preflight_checks_the_driver_the_default_nim_needs(tmp_path, driver, verdict):
    smi = f'case "$*" in *driver_version*) echo "{driver}";; *memory.total*) echo 24576;; esac'

    line = _line(_preflight(tmp_path, "24576", extra_tools={"nvidia-smi": smi}), "NVIDIA Driver:")

    assert verdict in line
    assert ("needs 580 or later" in line) == (verdict == "WARN")


# A 24GB card reports 22 to 24 GB: 23034 MiB is an L4, 23028 an A10.
@pytest.mark.parametrize("vram, verdict", [
    ("24564", "PASS"), ("23034", "PASS"), ("23028", "PASS"),
    ("20475", "WARN"), ("16376", "WARN"), ("6144", "FAIL"),
])
def test_preflight_asks_for_the_memory_the_default_nim_needs(tmp_path, vram, verdict):
    line = _line(_preflight(tmp_path, vram), "VRAM:")
    assert verdict in line and "24GB" in line


def _df(free_gb: int) -> str:
    free_kb = free_gb * 1024 * 1024
    return f'echo "Filesystem 1K-blocks Used Available Use% Mounted"; echo "disk 0 0 {free_kb} 0% /"'


@pytest.mark.parametrize("free_gb, verdict", [(70, "PASS"), (69, "WARN"), (20, "WARN"), (19, "FAIL")])
def test_preflight_asks_for_room_for_the_images_and_model(tmp_path, free_gb, verdict):
    line = _line(_preflight(tmp_path, "24576", extra_tools={"df": _df(free_gb)}), "Available disk:")

    assert verdict in line and "70GB" in line


def test_preflight_sends_a_passing_host_to_the_deploy_steps(tmp_path):
    # `docker compose up` alone skips both model downloads.
    out = _preflight(
        tmp_path, "24576", extra_tools={"df": _df(100)}, NEURALFORGE_PORT="47090",
        NIM_PORT="47000", TRITON_HTTP_PORT="47001", QDRANT_HTTP_PORT="47333",
    )

    assert "All checks passed" in out
    assert "Deploy steps in README.md" in out
    assert "Run: " not in out
