import chromadb
import pytest
from fastapi import FastAPI
from structlog.testing import capture_logs

from tests.conftest import AppFactory
from tests.http import client_for


@pytest.mark.parametrize("path", ["/health", "/health/live"])
def test_live_returns_ok(app: FastAPI, path: str) -> None:
    """`/health/live` and its `/health` alias return 200 with status ok."""
    with client_for(app) as client:
        response = client.get(path)
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_live_ignores_dependency_failures(
    make_app: AppFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Liveness stays 200 even with no API key and a dead store."""
    app = make_app(api_key="")
    with client_for(app) as client:
        monkeypatch.setattr(app.state.services.vector_store, "ping", lambda: False)
        assert client.get("/health/live").status_code == 200


def test_ready_returns_ok_when_configured(app: FastAPI) -> None:
    """With a key and a healthy store the service is ready."""
    with client_for(app) as client:
        response = client.get("/health/ready")
    assert response.status_code == 200
    assert response.json() == {"status": "ready", "reasons": []}


def test_ready_is_503_without_api_key(make_app: AppFactory) -> None:
    """A missing API key makes the service not ready, with a reason."""
    with client_for(make_app(api_key="")) as client:
        response = client.get("/health/ready")
    assert response.status_code == 503
    assert response.json() == {
        "status": "not_ready",
        "reasons": ["OPENAI_API_KEY is not configured"],
    }


def test_ready_is_503_when_store_ping_fails(app: FastAPI, monkeypatch: pytest.MonkeyPatch) -> None:
    """An unreachable vector store makes the service not ready, with a reason."""
    with client_for(app) as client:
        monkeypatch.setattr(app.state.services.vector_store, "ping", lambda: False)
        response = client.get("/health/ready")
    assert response.status_code == 503
    assert response.json() == {
        "status": "not_ready",
        "reasons": ["vector store is unreachable"],
    }


def _server_version(
    app: FastAPI, monkeypatch: pytest.MonkeyPatch, version: str | Exception
) -> None:
    """Make the store's Chroma client report `version` (or raise it) as the server version."""

    def get_version() -> str:
        if isinstance(version, Exception):
            raise version
        return version

    monkeypatch.setattr(app.state.services.vector_store._client, "get_version", get_version)


def test_ready_when_server_reports_chromas_fixed_version(
    app: FastAPI, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Chroma 1.5.9 servers always answer `1.0.0`; that must not make the service not ready."""
    with client_for(app) as client:
        _server_version(app, monkeypatch, "1.0.0")
        assert client.get("/health/ready").status_code == 200


def test_not_ready_when_server_major_version_differs(
    app: FastAPI, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A 0.x server with a 1.x client is reported with a clear reason; the versions are logged."""
    with client_for(app) as client, capture_logs() as logs:
        _server_version(app, monkeypatch, "0.6.3")
        response = client.get("/health/ready")

    assert response.status_code == 503
    assert response.json() == {
        "status": "not_ready",
        "reasons": ["vector store server version is incompatible with this client"],
    }
    mismatch = next(entry for entry in logs if entry["event"] == "vector_store_version_mismatch")
    assert mismatch["server_version"] == "0.6.3"
    assert mismatch["client_version"] == chromadb.__version__
    assert "0.6.3" not in response.text


@pytest.mark.parametrize("version", [RuntimeError("down"), "not-a-version"])
def test_version_check_does_not_fail_readiness_on_its_own(
    app: FastAPI, monkeypatch: pytest.MonkeyPatch, version: str | Exception
) -> None:
    """Unreachable or unparsable versions are not reported as incompatibility."""
    with client_for(app) as client:
        _server_version(app, monkeypatch, version)
        assert client.get("/health/ready").status_code == 200


def test_unreachable_store_is_reported_as_unreachable_not_incompatible(
    app: FastAPI, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A failed ping reports only the unreachable reason, without a version check."""
    with client_for(app) as client:
        monkeypatch.setattr(app.state.services.vector_store, "ping", lambda: False)
        _server_version(app, monkeypatch, "0.6.3")
        reasons = client.get("/health/ready").json()["reasons"]
    assert reasons == ["vector store is unreachable"]
