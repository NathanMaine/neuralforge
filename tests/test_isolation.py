"""The test suite must not add entries to a real audit log."""
from pathlib import Path

from forge.api.middleware import audit

_REPOSITORY = Path(__file__).resolve().parents[1]


def test_audit_entries_written_by_tests_stay_out_of_the_repository():
    assert _REPOSITORY not in Path(audit._AUDIT_FILE).resolve().parents
