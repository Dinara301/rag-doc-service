from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Protocol, TypeVar

import chromadb
import httpx
import structlog
from chromadb.api.client import Client
from tenacity import (
    RetryCallState,
    Retrying,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential_jitter,
)

log = structlog.get_logger(__name__)

# Chroma needs an embedding or a document per record; registry records carry neither meaningfully.
_REGISTRY_VECTOR: list[float] = [0.0]

_T = TypeVar("_T")

DEFAULT_READ_ATTEMPTS: int = 3
DEFAULT_RETRY_WAIT_SECONDS: float = 0.2


class StoreUnavailableError(Exception):
    """The vector store could not be reached (connection failure or timeout)."""


def _log_retry(state: RetryCallState) -> None:
    """Log a retried read with the attempt number and the error type only."""
    outcome = state.outcome
    error = outcome.exception() if outcome else None
    log.warning(
        "vector_store_read_retry",
        attempt=state.attempt_number,
        error_type=type(error).__name__ if error else None,
    )


@dataclass(frozen=True)
class StoredChunk:
    """A chunk of document text to persist, tagged with its source document."""

    document_id: str
    filename: str
    text: str


@dataclass(frozen=True)
class RetrievedChunk:
    """A chunk returned by a similarity search, with a score in [0, 1] (higher is closer)."""

    document_id: str
    filename: str
    text: str
    score: float


@dataclass(frozen=True)
class DocumentRecord:
    """Summary of one ingested document: its id, filename and number of stored chunks."""

    document_id: str
    filename: str
    chunk_count: int


_ChromaEmbeddings = list[Sequence[float] | Sequence[int]]


class VectorStore(Protocol):
    """Storage abstraction the RAG layer depends on; hides the concrete vector database."""

    def add_chunks(
        self,
        *,
        ids: list[str],
        chunks: list[StoredChunk],
        embeddings: list[list[float]],
    ) -> None:
        """Persist chunks with their embeddings; `ids`, `chunks` and `embeddings` align by index.

        Raises `StoreUnavailableError` if the store cannot be reached.
        """

    def query(self, *, embedding: list[float], top_k: int) -> list[RetrievedChunk]:
        """Return up to `top_k` chunks nearest to `embedding`, best match first."""

    def list_documents(self) -> list[DocumentRecord]:
        """Return a summary of every ingested document."""

    def delete_document(self, document_id: str) -> bool:
        """Delete a document and all its chunks; return False if the document does not exist."""

    def ping(self) -> bool:
        """Return True if the store is reachable and can serve requests; never raises."""

    def check_compatibility(self) -> str | None:
        """Return why the store's server cannot work with this client, or None if it can.

        Never raises; reachability is `ping`'s job, so an unreachable server returns None.
        """

    def close(self) -> None:
        """Release the store's resources; called once on application shutdown."""


class ChromaVectorStore:
    """`VectorStore` backed by ChromaDB (cosine distance) on an injected client.

    Chunks live in one collection. A second, small "registry" collection holds one record per
    document (filename and chunk count), so listing documents does not scan every chunk
    (ADR-0010).
    """

    def __init__(
        self,
        client: Client,
        collection_name: str = "documents",
        *,
        max_batch_size: int | None = None,
        read_attempts: int = DEFAULT_READ_ATTEMPTS,
        retry_wait_seconds: float = DEFAULT_RETRY_WAIT_SECONDS,
    ) -> None:
        """Use `client` and open or create the chunk collection `collection_name` and its registry.

        The store takes ownership of `client` and closes it in `close()`. Build clients with
        `app.storage.chroma_clients`. `max_batch_size` caps how many chunks go into one Chroma
        `add` call; it defaults to the client's own limit (a single larger call fails). Tests
        pass a small value. Reads (`query`, `list_documents`) are tried up to `read_attempts`
        times on connection failures, waiting about `retry_wait_seconds` (doubling, with jitter)
        between tries; writes are never retried. Every operation raises
        `StoreUnavailableError` when the store cannot be reached.
        """
        self._client = client
        self._read_retrying = Retrying(
            stop=stop_after_attempt(read_attempts),
            wait=wait_exponential_jitter(
                multiplier=retry_wait_seconds, max=2.0, jitter=retry_wait_seconds
            ),
            retry=retry_if_exception_type(httpx.TransportError),
            before_sleep=_log_retry,
            reraise=True,
        )
        self._max_batch_size = max_batch_size or self._client.get_max_batch_size()
        self._collection = self._client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )
        self._registry = self._client.get_or_create_collection(
            name=f"{collection_name}_registry", embedding_function=None
        )
        if self._collection.count() > 0 and self._registry.count() == 0:
            log.warning("registry_missing", hint="chunks exist without a registry; re-ingest")

    def add_chunks(
        self,
        *,
        ids: list[str],
        chunks: list[StoredChunk],
        embeddings: list[list[float]],
    ) -> None:
        """Persist chunks and register their document(s); never retried (see `_add_chunks`)."""
        self._once(lambda: self._add_chunks(ids, chunks, embeddings))

    def _add_chunks(
        self, ids: list[str], chunks: list[StoredChunk], embeddings: list[list[float]]
    ) -> None:
        """Persist chunks with their embeddings in batches of at most `max_batch_size`.

        `ids`, `chunks` and `embeddings` align by index and must hold every chunk of the
        document(s) in one call: the registry records the chunk count of this call. Chunks are
        written first and the registry last, so a failure never lists a document that is not
        fully stored. Earlier batches stay written; ingest deletes the document in that case
        (ADR-0007).
        """
        for start in range(0, len(ids), self._max_batch_size):
            end = start + self._max_batch_size
            batch_chunks = chunks[start:end]
            vectors: _ChromaEmbeddings = [*embeddings[start:end]]
            self._collection.add(
                ids=ids[start:end],
                documents=[chunk.text for chunk in batch_chunks],
                embeddings=vectors,
                metadatas=[
                    {"document_id": chunk.document_id, "filename": chunk.filename}
                    for chunk in batch_chunks
                ],
            )
        self._register(chunks)

    def query(self, *, embedding: list[float], top_k: int) -> list[RetrievedChunk]:
        """Return up to `top_k` nearest chunks, best match first; retried on connection errors."""
        return self._read(lambda: self._query(embedding, top_k))

    def _query(self, embedding: list[float], top_k: int) -> list[RetrievedChunk]:
        """Run the similarity search.

        The score is `1 - cosine distance`, clamped to [0, 1]. An empty store returns `[]`.
        """
        total = self._collection.count()
        if total == 0:
            return []
        query_vectors: _ChromaEmbeddings = [embedding]
        result = self._collection.query(
            query_embeddings=query_vectors,
            n_results=min(top_k, total),
            include=["documents", "metadatas", "distances"],
        )
        documents = (result.get("documents") or [[]])[0]
        metadatas = (result.get("metadatas") or [[]])[0]
        distances = (result.get("distances") or [[]])[0]
        retrieved: list[RetrievedChunk] = []
        for text, metadata, distance in zip(documents, metadatas, distances, strict=True):
            if text is None or metadata is None:
                continue
            retrieved.append(
                RetrievedChunk(
                    document_id=str(metadata["document_id"]),
                    filename=str(metadata["filename"]),
                    text=text,
                    score=max(0.0, min(1.0, 1.0 - float(distance))),
                )
            )
        return retrieved

    def _register(self, chunks: list[StoredChunk]) -> None:
        """Record each document of `chunks` (filename and chunk count) in the registry."""
        counts: dict[str, int] = {}
        filenames: dict[str, str] = {}
        for chunk in chunks:
            counts[chunk.document_id] = counts.get(chunk.document_id, 0) + 1
            filenames.setdefault(chunk.document_id, chunk.filename)
        if not counts:
            return
        vectors: _ChromaEmbeddings = [_REGISTRY_VECTOR for _ in counts]
        self._registry.upsert(
            ids=list(counts),
            embeddings=vectors,
            metadatas=[
                {"filename": filenames[document_id], "chunk_count": count}
                for document_id, count in counts.items()
            ],
        )

    def list_documents(self) -> list[DocumentRecord]:
        """Return every registered document, ordered by filename then id; retried on outages."""
        return self._read(self._list_documents)

    def _list_documents(self) -> list[DocumentRecord]:
        """Read the registry."""
        payload = self._registry.get(include=["metadatas"])
        records = [
            DocumentRecord(
                document_id=document_id,
                filename=str(metadata["filename"]),
                chunk_count=int(str(metadata["chunk_count"])),
            )
            for document_id, metadata in zip(
                payload["ids"], payload.get("metadatas") or [], strict=True
            )
            if metadata is not None
        ]
        return sorted(records, key=lambda record: (record.filename, record.document_id))

    def delete_document(self, document_id: str) -> bool:
        """Delete a document and its chunks; False if it is not stored. Never retried."""
        return self._once(lambda: self._delete_document(document_id))

    def _delete_document(self, document_id: str) -> bool:
        """Delete the registry entry, then the chunks.

        The registry goes first, so a failure part-way never lists a document whose chunks are
        gone. Retrying a failed delete still finds and removes the leftover chunks.
        """
        registered = bool(self._registry.get(ids=[document_id])["ids"])
        if registered:
            self._registry.delete(ids=[document_id])
        chunk_ids = self._collection.get(where={"document_id": document_id}).get("ids") or []
        if chunk_ids:
            self._collection.delete(ids=chunk_ids)
        return registered or bool(chunk_ids)

    def _read(self, operation: Callable[[], _T]) -> _T:
        """Run an idempotent read, retrying connection failures before giving up."""
        return self._once(lambda: self._read_retrying(operation))

    @staticmethod
    def _once(operation: Callable[[], _T]) -> _T:
        """Run `operation` once, turning connection failures into `StoreUnavailableError`."""
        try:
            return operation()
        except httpx.TransportError as exc:
            raise StoreUnavailableError("Vector store is unreachable") from exc

    def ping(self) -> bool:
        """Return True if the Chroma heartbeat succeeds; any error counts as unreachable.

        Not retried: a probe must report the current state without delay.
        """
        try:
            self._client.heartbeat()
        except Exception:
            return False
        return True

    def check_compatibility(self) -> str | None:
        """Return a reason if the server's major version differs from the client's, else None.

        Chroma 1.5.9 servers report a fixed `1.0.0` from `/version`, so an exact comparison
        would always fail; the major version still catches a 0.x server with a 1.x client
        (ADR-0009). Unreachable servers and unparsable versions are not reported here.
        """
        try:
            server_version = self._client.get_version()
            server_major = int(server_version.split(".")[0])
        except Exception:
            return None
        client_version = chromadb.__version__
        if server_major == int(client_version.split(".")[0]):
            return None
        log.warning(
            "vector_store_version_mismatch",
            client_version=client_version,
            server_version=server_version,
        )
        return "vector store server version is incompatible with this client"

    def close(self) -> None:
        """Close the underlying Chroma client and release its file handles."""
        self._client.close()
