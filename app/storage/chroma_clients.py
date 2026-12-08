from pathlib import Path
from typing import cast

import chromadb
from chromadb.api.client import Client
from chromadb.config import Settings as ChromaSettings


def _client_settings() -> ChromaSettings:
    """Chroma client settings shared by every client we build: telemetry off."""
    return ChromaSettings(anonymized_telemetry=False)


def create_persistent_client(path: Path) -> Client:
    """Open (creating the directory if needed) an embedded Chroma client stored at `path`.

    `PersistentClient` is typed as `ClientAPI`, which omits `close()` and
    `get_max_batch_size()`; the object is the concrete `Client`, which has them.
    """
    path.mkdir(parents=True, exist_ok=True)
    return cast("Client", chromadb.PersistentClient(path=str(path), settings=_client_settings()))
