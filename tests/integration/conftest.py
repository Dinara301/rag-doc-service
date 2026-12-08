import os
import uuid
from collections.abc import Iterator
from typing import Any

import pytest

from app.storage.chroma_clients import create_http_client
from app.storage.vector_store import ChromaVectorStore

HOST: str = os.environ.get("CHROMA_TEST_HOST", "127.0.0.1")
PORT: int = int(os.environ.get("CHROMA_TEST_PORT", "8000"))


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    """Mark every test under `tests/integration` so the default run skips them."""
    for item in items:
        if "tests/integration/" in item.nodeid:
            item.add_marker(pytest.mark.integration)


@pytest.fixture(scope="session", autouse=True)
def chroma_server() -> None:
    """Fail with instructions if no Chroma server answers; the tests need a real one."""
    try:
        create_http_client(HOST, PORT, ssl=False, timeout_seconds=2).close()
    except RuntimeError as exc:
        pytest.fail(
            f"{exc}\nStart a server first, for example:\n"
            f"  uv run chroma run --path /tmp/chroma-it --port {PORT}\n"
            "and set CHROMA_TEST_HOST / CHROMA_TEST_PORT if it is not on 127.0.0.1:8000.",
            pytrace=False,
        )


@pytest.fixture
def server_store() -> Iterator[ChromaVectorStore]:
    """A store on the live server with unique collections, removed after the test."""
    client = create_http_client(HOST, PORT, ssl=False, timeout_seconds=10)
    name = f"it-{uuid.uuid4().hex}"
    store = ChromaVectorStore(client, collection_name=name, max_batch_size=3, retry_wait_seconds=0)
    try:
        yield store
    finally:
        for collection in (name, f"{name}_registry"):
            client.delete_collection(collection)
        store.close()


def raw_session(store: ChromaVectorStore) -> Any:
    """The Chroma HTTP client's own session (private; guarded by a test below)."""
    return store._client._server._session  # type: ignore[attr-defined]
