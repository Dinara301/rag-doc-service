from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr

from app.config import Settings
from app.main import create_app
from app.storage.chroma_clients import create_persistent_client
from app.storage.vector_store import (
    ChromaVectorStore,
    DocumentRecord,
    StoredChunk,
    StoreUnavailableError,
)
from tests.conftest import FakeAnswerGenerator, HashEmbedder

INTERNAL_ADDRESS = "chroma.internal.example:8000"


class FlakyCollection:
    """Wraps a Chroma collection; `method` raises `error` for the first `failures` calls."""

    def __init__(
        self, inner: Any, method: str, *, failures: int, error: Exception | None = None
    ) -> None:
        """Delegate to `inner`, failing `method` `failures` times (forever if negative)."""
        self._inner = inner
        self._method = method
        self._failures = failures
        self._error = error or httpx.ConnectError(f"connection to {INTERNAL_ADDRESS} refused")
        self.calls = 0

    def __getattr__(self, name: str) -> Any:
        """Return the wrapped attribute, counting and failing the chosen method."""
        attribute = getattr(self._inner, name)
        if name != self._method:
            return attribute

        def call(*args: Any, **kwargs: Any) -> Any:
            self.calls += 1
            if self._failures < 0 or self.calls <= self._failures:
                raise self._error
            return attribute(*args, **kwargs)

        return call


def _store(tmp_path: Path) -> ChromaVectorStore:
    """A real embedded store that does not sleep between retries."""
    return ChromaVectorStore(
        create_persistent_client(tmp_path / "chroma"), read_attempts=3, retry_wait_seconds=0
    )


def _add_document(store: ChromaVectorStore) -> None:
    """Store one two-chunk document."""
    store.add_chunks(
        ids=["a-0", "a-1"],
        chunks=[StoredChunk(document_id="a", filename="a.md", text=f"part {i}") for i in range(2)],
        embeddings=[[1.0, 0.0], [0.0, 1.0]],
    )


def test_read_succeeds_on_the_second_attempt(tmp_path: Path) -> None:
    """A single connection failure during a read is retried transparently."""
    store = _store(tmp_path)
    try:
        _add_document(store)
        flaky = FlakyCollection(store._collection, "count", failures=1)
        store._collection = flaky  # type: ignore[assignment]

        hits = store.query(embedding=[1.0, 0.0], top_k=1)

        assert [hit.text for hit in hits] == ["part 0"]
        assert flaky.calls == 2
    finally:
        store.close()


def test_listing_is_retried_too(tmp_path: Path) -> None:
    """Listing documents is an idempotent read and is retried like a query."""
    store = _store(tmp_path)
    try:
        _add_document(store)
        flaky = FlakyCollection(store._registry, "get", failures=2)
        store._registry = flaky  # type: ignore[assignment]

        assert store.list_documents() == [DocumentRecord("a", "a.md", 2)]
        assert flaky.calls == 3
    finally:
        store.close()


def test_read_gives_up_after_the_configured_attempts(tmp_path: Path) -> None:
    """A store that stays down raises `StoreUnavailableError` after exactly three attempts."""
    store = _store(tmp_path)
    try:
        flaky = FlakyCollection(store._registry, "get", failures=-1)
        store._registry = flaky  # type: ignore[assignment]

        with pytest.raises(StoreUnavailableError):
            store.list_documents()

        assert flaky.calls == 3
    finally:
        store.close()


def test_write_is_attempted_once(tmp_path: Path) -> None:
    """Writes are not retried: a connection failure surfaces after a single attempt."""
    store = _store(tmp_path)
    try:
        flaky = FlakyCollection(store._collection, "add", failures=1)
        store._collection = flaky  # type: ignore[assignment]

        with pytest.raises(StoreUnavailableError):
            _add_document(store)

        assert flaky.calls == 1
    finally:
        store.close()


def test_delete_is_attempted_once(tmp_path: Path) -> None:
    """Deletes are not retried either."""
    store = _store(tmp_path)
    try:
        _add_document(store)
        flaky = FlakyCollection(store._registry, "get", failures=1)
        store._registry = flaky  # type: ignore[assignment]

        with pytest.raises(StoreUnavailableError):
            store.delete_document("a")

        assert flaky.calls == 1
    finally:
        store.close()


def test_other_errors_are_not_retried_or_converted(tmp_path: Path) -> None:
    """Only connection failures are treated as outages; a bug surfaces unchanged and at once."""
    store = _store(tmp_path)
    try:
        flaky = FlakyCollection(store._registry, "get", failures=-1, error=ValueError("bug"))
        store._registry = flaky  # type: ignore[assignment]

        with pytest.raises(ValueError, match="bug"):
            store.list_documents()

        assert flaky.calls == 1
    finally:
        store.close()


def test_ping_is_not_retried(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Readiness reports the current state immediately instead of retrying."""
    store = _store(tmp_path)
    calls: list[int] = []

    def failing_heartbeat() -> int:
        calls.append(1)
        raise httpx.ConnectError("down")

    try:
        monkeypatch.setattr(store._client, "heartbeat", failing_heartbeat)

        assert store.ping() is False
        assert len(calls) == 1
    finally:
        store.close()


class DownCollection:
    """Collection stand-in whose every data operation fails like a lost connection."""

    def __getattr__(self, name: str) -> Any:
        """Return a function that raises a connection error."""

        def call(*_: Any, **__: Any) -> Any:
            raise httpx.ConnectError(f"connection to {INTERNAL_ADDRESS} refused")

        return call


def _down_app(tmp_path: Path) -> TestClient:
    """An app whose store started healthy and then lost its connection."""
    store = _store(tmp_path)
    store._collection = DownCollection()  # type: ignore[assignment]
    store._registry = DownCollection()  # type: ignore[assignment]
    app = create_app(
        Settings(openai_api_key=SecretStr("k"), chroma_path=tmp_path / "unused"),
        vector_store=store,
        embedder=HashEmbedder(),
        generator=FakeAnswerGenerator(),
    )
    return TestClient(app, raise_server_exceptions=False)


@pytest.mark.parametrize(
    ("method", "path", "kwargs"),
    [
        ("get", "/documents", {}),
        ("delete", "/documents/abc", {}),
        ("post", "/query", {"json": {"question": "anything?"}}),
        ("post", "/documents", {"files": [("files", ("a.txt", b"hello world", "text/plain"))]}),
    ],
    ids=["list", "delete", "query", "ingest"],
)
def test_outage_returns_a_generic_503(
    tmp_path: Path, method: str, path: str, kwargs: dict[str, Any]
) -> None:
    """Every route answers 503 with a generic message and the request id; no address leaks."""
    client = _down_app(tmp_path)
    with client:
        response = getattr(client, method)(path, **kwargs)

    assert response.status_code == 503
    body = response.json()
    assert body["detail"] == "Vector store is unavailable; retry later"
    assert body["request_id"] == response.headers["X-Request-ID"]
    assert INTERNAL_ADDRESS not in response.text
