"""The product promises that data stays put, so libraries must not phone home."""
import os
import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
_SWITCH = "NEMO_GUARDRAILS_NO_USAGE_STATS"


def _value_after_import(env: dict) -> str:
    code = f"import forge.guardrails.rails, os; print(os.environ.get('{_SWITCH}'))"
    result = subprocess.run(
        [sys.executable, "-c", code], cwd=ROOT, env=env, capture_output=True, text=True, timeout=120,
    )
    assert result.returncode == 0, result.stderr
    return result.stdout.strip().splitlines()[-1]


def test_importing_the_rails_turns_usage_reporting_off():
    env = {k: v for k, v in os.environ.items() if k != _SWITCH}
    assert _value_after_import(env) == "1"


def test_an_operator_can_still_turn_it_on():
    assert _value_after_import({**os.environ, _SWITCH: "0"}) == "0"


def test_the_image_and_compose_turn_it_off():
    env = yaml.safe_load((ROOT / "docker-compose.yml").read_text())["services"]["neuralforge"]["environment"]
    assert env[_SWITCH] == f"${{{_SWITCH}:-1}}"
    assert f"ENV {_SWITCH}=1" in (ROOT / "Dockerfile").read_text()


def test_a_guardrails_package_without_the_needed_api_is_an_error(tmp_path):
    # Treating it as "not installed" would run unguarded without saying why.
    (tmp_path / "nemoguardrails").mkdir()
    (tmp_path / "nemoguardrails" / "__init__.py").write_text("")
    result = subprocess.run(
        [sys.executable, "-c", "import forge.guardrails.rails"], cwd=ROOT, capture_output=True,
        text=True, timeout=120, env={**os.environ, "PYTHONPATH": str(tmp_path)},
    )
    assert result.returncode != 0
    assert "nemoguardrails" in result.stderr


def test_qdrant_is_told_not_to_report_usage():
    # Qdrant sends usage statistics home unless it is told not to.
    for name in ("docker-compose.yml", "docker-compose.local.yml"):
        env = yaml.safe_load((ROOT / name).read_text())["services"]["qdrant"].get("environment", {})
        assert env.get("QDRANT__TELEMETRY_DISABLED") == "true", name
