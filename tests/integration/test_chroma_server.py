import socket
import time
from typing import Any

import chromadb
import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr

from app.config import Settings
from app.main import create_app
from app.storage.chroma_clients import create_http_client
from app.storage.vector_store import (
    ChromaVectorStore,
    DocumentRecord,
    StoredChunk,
    StoreUnavailableError,
)
from tests.conftest import FakeAnswerGenerator, HashEmbedder
from tests.integration.conftest import HOST, PORT, raw_session


def _add(store: ChromaVectorStore, document_id: str, filename: str, count: int) -> None:
    """Add a document of `count` chunks (more than the batch size of 3 exercises batching)."""
    store.add_chunks(
        ids=[f"{document_id}-{i}" for i in range(count)],
        chunks=[
            StoredChunk(document_id=document_id, filename=filename, text=f"{filename} part {i}")
            for i in range(count)
        ],
        embeddings=[[1.0, float(i)] for i in range(count)],
    )


def test_store_contract_on_a_real_server(server_store: ChromaVectorStore) -> None:
    """Add (batched), query, list via the registry, and delete work over HTTP."""
    _add(server_store, "a", "a.md", 7)
    _add(server_store, "b", "b.md", 2)

    assert server_store.list_documents() == [
        DocumentRecord("a", "a.md", 7),
        DocumentRecord("b", "b.md", 2),
    ]
    hits = server_store.query(embedding=[1.0, 0.0], top_k=3)
    assert len(hits) == 3
    assert all(0.0 <= hit.score <= 1.0 for hit in hits)

    assert server_store.delete_document("a") is True
    assert server_store.delete_document("a") is False
    assert [r.document_id for r in server_store.list_documents()] == ["b"]
    assert {hit.document_id for hit in server_store.query(embedding=[1.0, 0.0], top_k=10)} == {"b"}


def test_ping_and_version_check_on_a_real_server(server_store: ChromaVectorStore) -> None:
    """A live server answers the heartbeat and passes the major-version check."""
    assert server_store.ping() is True
    assert server_store.check_compatibility() is None


def test_request_timeout_is_applied_to_the_chroma_session() -> None:
    """Guards the private attribute we rely on: the configured timeout reaches the session."""
    client = create_http_client(HOST, PORT, ssl=False, timeout_seconds=7)
    try:
        assert raw_session_of(client).timeout.read == 7
    finally:
        client.close()


def raw_session_of(client: Any) -> Any:
    """The HTTP session of a Chroma client."""
    return client._server._session


def test_a_silent_server_times_out_instead_of_hanging(server_store: ChromaVectorStore) -> None:
    """A server that accepts connections but never answers fails fast and maps to unavailable."""
    session = raw_session(server_store)
    session.timeout = 0.5
    silent = socket.socket()
    silent.bind(("127.0.0.1", 0))
    silent.listen(5)
    port = silent.getsockname()[1]
    server: Any = server_store._client._server
    real_url = server._api_url
    server._api_url = f"http://127.0.0.1:{port}/api/v2"
    started = time.monotonic()
    try:
        with pytest.raises(StoreUnavailableError):
            server_store.list_documents()
    finally:
        server._api_url = real_url
        silent.close()

    assert time.monotonic() - started < 10


def test_api_round_trip_over_http(server_store: ChromaVectorStore) -> None:
    """Ingest, list, query, delete and readiness through the API on a real Chroma server."""
    app = create_app(
        Settings(openai_api_key=SecretStr("k"), chroma_mode="http", chroma_host=HOST),
        vector_store=server_store,
        embedder=HashEmbedder(),
        generator=FakeAnswerGenerator(),
    )
    files = [("files", ("widgets.txt", b"Widgets are small mechanical devices.", "text/plain"))]
    with TestClient(app) as client:
        assert client.get("/health/ready").status_code == 200
        document_id = client.post("/documents", files=files).json()["documents"][0]["document_id"]
        assert [d["filename"] for d in client.get("/documents").json()["documents"]] == [
            "widgets.txt"
        ]
        answer = client.post("/query", json={"question": "What are widgets?"}).json()
        assert answer["sources"][0]["filename"] == "widgets.txt"
        assert client.delete(f"/documents/{document_id}").status_code == 204
        assert client.get("/documents").json()["documents"] == []


def test_app_builds_its_own_http_client_from_settings() -> None:
    """With `CHROMA_MODE=http` the app connects itself and reports ready."""
    settings = Settings(
        openai_api_key=SecretStr("k"),
        chroma_mode="http",
        chroma_host=HOST,
        chroma_port=PORT,
    )
    app = create_app(settings, embedder=HashEmbedder(), generator=FakeAnswerGenerator())
    with TestClient(app) as client:
        assert client.get("/health/ready").json() == {"status": "ready", "reasons": []}


def test_client_and_server_share_a_major_version() -> None:
    """The locked client and the server under test are the same Chroma generation."""
    client = create_http_client(HOST, PORT, ssl=False, timeout_seconds=5)
    try:
        server_major = client.get_version().split(".")[0]
        assert server_major == chromadb.__version__.split(".")[0]
    finally:
        client.close()
