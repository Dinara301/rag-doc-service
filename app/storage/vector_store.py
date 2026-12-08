from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

from chromadb.api.client import Client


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
        """Persist chunks with their embeddings; `ids`, `chunks` and `embeddings` align by index."""

    def query(self, *, embedding: list[float], top_k: int) -> list[RetrievedChunk]:
        """Return up to `top_k` chunks nearest to `embedding`, best match first."""

    def list_documents(self) -> list[DocumentRecord]:
        """Return a summary of every ingested document."""

    def delete_document(self, document_id: str) -> bool:
        """Delete all chunks of a document; return False if the document does not exist."""

    def ping(self) -> bool:
        """Return True if the store is reachable and can serve requests; never raises."""

    def close(self) -> None:
        """Release the store's resources; called once on application shutdown."""


class ChromaVectorStore:
    """`VectorStore` backed by a ChromaDB collection (cosine distance) on an injected client."""

    def __init__(
        self,
        client: Client,
        collection_name: str = "documents",
        *,
        max_batch_size: int | None = None,
    ) -> None:
        """Use `client` and open or create the chunk collection `collection_name`.

        The store takes ownership of `client` and closes it in `close()`. Build clients with
        `app.storage.chroma_clients`. `max_batch_size` caps how many chunks go into one Chroma
        `add` call; it defaults to the client's own limit (a single larger call fails). Tests
        pass a small value.
        """
        self._client = client
        self._max_batch_size = max_batch_size or self._client.get_max_batch_size()
        self._collection = self._client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def add_chunks(
        self,
        *,
        ids: list[str],
        chunks: list[StoredChunk],
        embeddings: list[list[float]],
    ) -> None:
        """Persist chunks with their embeddings in batches of at most `max_batch_size`.

        `ids`, `chunks` and `embeddings` align by index. If a later batch fails, earlier batches
        stay written; ingest deletes the document in that case (ADR-0007).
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

    def query(self, *, embedding: list[float], top_k: int) -> list[RetrievedChunk]:
        """Return up to `top_k` chunks nearest to `embedding`, best match first.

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

    def list_documents(self) -> list[DocumentRecord]:
        """Return a summary of every ingested document, counting chunks per document."""
        payload = self._collection.get(include=["metadatas"])
        chunk_counts: Counter[tuple[str, str]] = Counter()
        for metadata in payload.get("metadatas") or []:
            if metadata is not None:
                chunk_counts[(str(metadata["document_id"]), str(metadata["filename"]))] += 1
        return [
            DocumentRecord(document_id=document_id, filename=filename, chunk_count=count)
            for (document_id, filename), count in chunk_counts.items()
        ]

    def delete_document(self, document_id: str) -> bool:
        """Delete all chunks of a document; return False if the document does not exist."""
        existing = self._collection.get(where={"document_id": document_id})
        ids = existing.get("ids") or []
        if not ids:
            return False
        self._collection.delete(ids=ids)
        return True

    def ping(self) -> bool:
        """Return True if the Chroma heartbeat succeeds; any error counts as unreachable."""
        try:
            self._client.heartbeat()
        except Exception:
            return False
        return True

    def close(self) -> None:
        """Close the underlying Chroma client and release its file handles."""
        self._client.close()
