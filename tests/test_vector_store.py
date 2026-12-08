import uuid
from pathlib import Path
from typing import Any, cast

import chromadb
import pytest
from chromadb.api.client import Client
from chromadb.config import Settings as ChromaSettings

from app.storage.chroma_clients import create_persistent_client
from app.storage.vector_store import ChromaVectorStore, DocumentRecord, StoredChunk


def test_ping_is_true_for_a_healthy_store(tmp_path: Path) -> None:
    """A freshly opened Chroma store answers its heartbeat."""
    store = ChromaVectorStore(create_persistent_client(tmp_path / "chroma"))
    try:
        assert store.ping() is True
    finally:
        store.close()


def test_ping_is_false_when_the_client_raises(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Any client error is reported as unreachable instead of propagating."""
    store = ChromaVectorStore(create_persistent_client(tmp_path / "chroma"))

    def broken_heartbeat() -> int:
        raise ConnectionError("chroma is down")

    monkeypatch.setattr(store._client, "heartbeat", broken_heartbeat)
    try:
        assert store.ping() is False
    finally:
        store.close()


def test_add_chunks_splits_writes_into_batches(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """More chunks than the batch size are written in several calls, each chunk once."""
    store = ChromaVectorStore(create_persistent_client(tmp_path / "chroma"), max_batch_size=3)
    batch_sizes: list[int] = []
    original_add = store._collection.add

    def counting_add(**kwargs: Any) -> None:
        batch_sizes.append(len(kwargs["ids"]))
        original_add(**kwargs)

    monkeypatch.setattr(store._collection, "add", counting_add)
    chunks = [StoredChunk(document_id="doc", filename="a.txt", text=f"t{i}") for i in range(8)]
    try:
        store.add_chunks(
            ids=[f"doc-{i}" for i in range(8)],
            chunks=chunks,
            embeddings=[[float(i), 1.0] for i in range(8)],
        )
        assert batch_sizes == [3, 3, 2]
        assert store.list_documents() == [
            DocumentRecord(document_id="doc", filename="a.txt", chunk_count=8)
        ]
    finally:
        store.close()


def test_default_batch_size_comes_from_the_chroma_client(tmp_path: Path) -> None:
    """Without an override, the client's own maximum batch size is used."""
    store = ChromaVectorStore(create_persistent_client(tmp_path / "chroma"))
    try:
        assert store._max_batch_size == store._client.get_max_batch_size()
    finally:
        store.close()


def test_add_chunks_with_no_chunks_writes_nothing(tmp_path: Path) -> None:
    """An empty write is a no-op."""
    store = ChromaVectorStore(create_persistent_client(tmp_path / "chroma"))
    try:
        store.add_chunks(ids=[], chunks=[], embeddings=[])
        assert store.list_documents() == []
    finally:
        store.close()


def test_more_chunks_than_the_chroma_limit_are_stored(tmp_path: Path) -> None:
    """A write one chunk over the client's real maximum succeeds (a single call would fail)."""
    store = ChromaVectorStore(create_persistent_client(tmp_path / "chroma"))
    count = store._client.get_max_batch_size() + 1
    try:
        store.add_chunks(
            ids=[f"doc-{i}" for i in range(count)],
            chunks=[StoredChunk(document_id="doc", filename="a.txt", text="t")] * count,
            embeddings=[[float(i % 7), 1.0] for i in range(count)],
        )
        assert store.list_documents()[0].chunk_count == count
    finally:
        store.close()


def _ephemeral_store(max_batch_size: int | None = None) -> ChromaVectorStore:
    """A store on an in-memory client with a unique collection (ephemeral clients are shared)."""
    client = cast(
        "Client",
        chromadb.EphemeralClient(settings=ChromaSettings(anonymized_telemetry=False)),
    )
    return ChromaVectorStore(
        client, collection_name=f"test-{uuid.uuid4().hex}", max_batch_size=max_batch_size
    )


def test_store_works_with_an_injected_ephemeral_client() -> None:
    """Any client can be injected: add, query, list and delete work on an in-memory one."""
    store = _ephemeral_store()
    try:
        store.add_chunks(
            ids=["d-0", "d-1"],
            chunks=[
                StoredChunk(document_id="d", filename="a.md", text="near"),
                StoredChunk(document_id="d", filename="a.md", text="far"),
            ],
            embeddings=[[1.0, 0.0], [0.0, 1.0]],
        )

        hits = store.query(embedding=[1.0, 0.0], top_k=1)
        assert [hit.text for hit in hits] == ["near"]
        assert store.list_documents() == [
            DocumentRecord(document_id="d", filename="a.md", chunk_count=2)
        ]
        assert store.delete_document("d") is True
        assert store.list_documents() == []
    finally:
        store.close()


def test_close_closes_the_injected_client() -> None:
    """The store owns the client it is given and closes it on shutdown."""
    store = _ephemeral_store()
    client = store._client

    store.close()

    assert client._closed is True


def test_persistent_client_factory_creates_the_directory(tmp_path: Path) -> None:
    """`create_persistent_client` makes the directory and returns a working client."""
    target = tmp_path / "nested" / "chroma"

    client = create_persistent_client(target)
    try:
        assert target.is_dir()
        assert client.heartbeat() > 0
    finally:
        client.close()
