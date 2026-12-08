import uuid
from collections.abc import Sequence
from pathlib import Path
from typing import Any, cast

import chromadb
import pytest
from chromadb.api.client import Client
from chromadb.config import Settings as ChromaSettings
from structlog.testing import capture_logs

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


class FailingCollection:
    """Wraps a Chroma collection and fails the chosen method, after `allow` successful calls."""

    def __init__(self, inner: Any, method: str, *, allow: int = 0) -> None:
        """Delegate to `inner`; raise from `method` once `allow` calls have succeeded."""
        self._inner = inner
        self._method = method
        self._allow = allow

    def __getattr__(self, name: str) -> Any:
        """Return the wrapped attribute, wrapping the failing method."""
        attribute = getattr(self._inner, name)
        if name != self._method:
            return attribute

        def call(*args: Any, **kwargs: Any) -> Any:
            if self._allow <= 0:
                raise RuntimeError(f"simulated {name} failure")
            self._allow -= 1
            return attribute(*args, **kwargs)

        return call


def _chunks(document_id: str, filename: str, count: int) -> tuple[list[str], list[StoredChunk]]:
    """Return ids and chunks for a document of `count` chunks."""
    return (
        [f"{document_id}-{index}" for index in range(count)],
        [
            StoredChunk(document_id=document_id, filename=filename, text=f"{filename} part {i}")
            for i in range(count)
        ],
    )


def _add(store: ChromaVectorStore, document_id: str, filename: str, count: int) -> None:
    """Add a document of `count` chunks with simple embeddings."""
    ids, chunks = _chunks(document_id, filename, count)
    store.add_chunks(ids=ids, chunks=chunks, embeddings=[[1.0, float(i)] for i in range(count)])


def test_list_documents_reads_the_registry_not_the_chunks(tmp_path: Path) -> None:
    """Counts come from the registry, sorted by filename, without touching the chunk collection."""
    store = ChromaVectorStore(create_persistent_client(tmp_path / "chroma"))
    try:
        _add(store, "b", "b.md", 3)
        _add(store, "a", "a.md", 2)
        store._collection = FailingCollection(store._collection, "get")  # type: ignore[assignment]

        assert store.list_documents() == [
            DocumentRecord(document_id="a", filename="a.md", chunk_count=2),
            DocumentRecord(document_id="b", filename="b.md", chunk_count=3),
        ]
    finally:
        store.close()


def test_delete_removes_registry_entry_and_chunks(tmp_path: Path) -> None:
    """Deleting a document removes it from the listing and from search results."""
    store = ChromaVectorStore(create_persistent_client(tmp_path / "chroma"))
    try:
        _add(store, "a", "a.md", 2)
        _add(store, "b", "b.md", 1)

        assert store.delete_document("a") is True

        assert [record.document_id for record in store.list_documents()] == ["b"]
        assert {hit.document_id for hit in store.query(embedding=[1.0, 0.0], top_k=10)} == {"b"}
        assert store.delete_document("a") is False
    finally:
        store.close()


def test_failed_chunk_write_never_lists_the_document(tmp_path: Path) -> None:
    """If a later batch fails, the registry is not written, so no phantom document is listed."""
    store = ChromaVectorStore(create_persistent_client(tmp_path / "chroma"), max_batch_size=2)
    try:
        store._collection = FailingCollection(  # type: ignore[assignment]
            store._collection, "add", allow=1
        )

        with pytest.raises(RuntimeError, match="simulated add failure"):
            _add(store, "a", "a.md", 5)

        assert store.list_documents() == []
    finally:
        store.close()


def test_failed_registry_write_leaves_chunks_that_delete_cleans_up(tmp_path: Path) -> None:
    """Chunks are written first; if the registry write fails, delete still removes the chunks."""
    store = ChromaVectorStore(create_persistent_client(tmp_path / "chroma"))
    try:
        store._registry = FailingCollection(store._registry, "upsert")  # type: ignore[assignment]

        with pytest.raises(RuntimeError, match="simulated upsert failure"):
            _add(store, "a", "a.md", 2)

        assert store.list_documents() == []
        assert store.delete_document("a") is True
        assert store.query(embedding=[1.0, 0.0], top_k=10) == []
    finally:
        store.close()


def test_failed_chunk_delete_is_not_listed_and_a_retry_finishes(tmp_path: Path) -> None:
    """The registry entry goes first, so a half-finished delete is not listed and can be retried."""
    store = ChromaVectorStore(create_persistent_client(tmp_path / "chroma"))
    try:
        _add(store, "a", "a.md", 2)
        real_chunks = store._collection
        store._collection = FailingCollection(real_chunks, "delete")  # type: ignore[assignment]

        with pytest.raises(RuntimeError, match="simulated delete failure"):
            store.delete_document("a")
        assert store.list_documents() == []

        store._collection = real_chunks
        assert store.delete_document("a") is True
        assert store.query(embedding=[1.0, 0.0], top_k=10) == []
    finally:
        store.close()


def test_chunks_without_a_registry_are_reported_at_startup(tmp_path: Path) -> None:
    """Data from before the registry existed is not listed; a warning says to re-ingest."""
    path = tmp_path / "chroma"
    old = ChromaVectorStore(create_persistent_client(path))
    legacy_vectors: list[Sequence[float]] = [[1.0, 0.0]]
    old._collection.add(
        ids=["a-0"],
        documents=["legacy"],
        embeddings=legacy_vectors,
        metadatas=[{"document_id": "a", "filename": "a.md"}],
    )
    old.close()

    with capture_logs() as logs:
        store = ChromaVectorStore(create_persistent_client(path))
    try:
        assert [entry["event"] for entry in logs] == ["registry_missing"]
        assert store.list_documents() == []
    finally:
        store.close()
