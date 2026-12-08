from pathlib import Path
from types import SimpleNamespace
from typing import Any

import chromadb
import pytest

from app.config import Settings
from app.storage.chroma_clients import create_chroma_client, create_http_client


class FakeHttpClient:
    """Stands in for `chromadb.HttpClient` so no server or network is needed."""

    def __init__(self, *, session: Any) -> None:
        """Expose `session` where the real client keeps its HTTP session."""
        self._server = SimpleNamespace(_session=session)
        self.closed = False

    def close(self) -> None:
        """Record that the client was closed."""
        self.closed = True


@pytest.fixture(autouse=True)
def clean_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Isolate from the developer's environment and `.env`."""
    for name in ("CHROMA_MODE", "CHROMA_PATH", "CHROMA_HOST", "CHROMA_PORT", "CHROMA_SSL"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.chdir(tmp_path)


def test_embedded_mode_builds_a_persistent_client(tmp_path: Path) -> None:
    """The default mode opens the embedded store at `CHROMA_PATH`."""
    client = create_chroma_client(Settings(chroma_path=tmp_path / "chroma"))
    try:
        assert (tmp_path / "chroma").is_dir()
        assert client.heartbeat() > 0
    finally:
        client.close()


def test_http_mode_builds_an_http_client_with_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    """HTTP mode passes host, port and SSL to Chroma and applies the request timeout."""
    session = SimpleNamespace(timeout=None)
    calls: list[dict[str, Any]] = []

    def fake_http_client(**kwargs: Any) -> FakeHttpClient:
        calls.append(kwargs)
        return FakeHttpClient(session=session)

    monkeypatch.setattr(chromadb, "HttpClient", fake_http_client)
    settings = Settings(
        chroma_mode="http",
        chroma_host="chroma",
        chroma_port=9000,
        chroma_ssl=True,
        chroma_timeout_seconds=2.5,
    )

    create_chroma_client(settings)

    assert [(c["host"], c["port"], c["ssl"]) for c in calls] == [("chroma", 9000, True)]
    assert calls[0]["settings"].anonymized_telemetry is False
    assert session.timeout == 2.5


def test_unreachable_server_fails_at_startup_with_a_clear_message() -> None:
    """Nothing listens on port 1, so building the client fails and names the address."""
    with pytest.raises(RuntimeError, match=r"Cannot connect to Chroma at http://127\.0\.0\.1:1"):
        create_http_client("127.0.0.1", 1, ssl=False, timeout_seconds=1.0)


def test_missing_session_fails_loudly_and_closes_the_client(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """If a Chroma upgrade moves the HTTP session, startup fails instead of running untimed."""
    fake = FakeHttpClient(session=None)
    monkeypatch.setattr(chromadb, "HttpClient", lambda **_: fake)

    with pytest.raises(RuntimeError, match="Cannot set the Chroma request timeout"):
        create_http_client("chroma", 8000, ssl=False, timeout_seconds=1.0)

    assert fake.closed is True
