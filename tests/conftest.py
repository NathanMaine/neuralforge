import ipaddress
import os
import socket

import pytest

# Starlette's TestClient sends "Host: testserver".
os.environ.setdefault("NEURALFORGE_ALLOWED_HOSTS", "localhost,127.0.0.1,::1,testserver")


def _is_address(host: str) -> bool:
    try:
        ipaddress.ip_address(host)
        return True
    except ValueError:
        pass
    try:
        socket.inet_aton(host)  # decimal, hex and short forms
        return True
    except OSError:
        return False


@pytest.fixture(scope="session")
def _log_folder(tmp_path_factory):
    return tmp_path_factory.mktemp("logs")


@pytest.fixture(autouse=True)
def _audit_log_outside_the_repository(monkeypatch, _log_folder):
    """Requests made by tests must not land in a real audit log."""
    from forge.api.middleware import audit

    monkeypatch.setattr(audit, "_AUDIT_FILE", str(_log_folder / "audit.jsonl"))


@pytest.fixture(autouse=True)
def _no_real_dns(monkeypatch):
    """Tests mock HTTP, so the URL guard must not need a network to resolve names."""
    from forge.ingest import url_guard

    real = url_guard._resolve

    def resolve(host):
        if host == "localhost" or _is_address(host):
            return real(host)
        return real("93.184.216.34")

    monkeypatch.setattr(url_guard, "_resolve", resolve)
