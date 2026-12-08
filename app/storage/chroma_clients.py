from pathlib import Path
from typing import Any, cast

import chromadb
from chromadb.api.client import Client
from chromadb.config import Settings as ChromaSettings

from app.config import Settings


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


def create_http_client(host: str, port: int, *, ssl: bool, timeout_seconds: float) -> Client:
    """Connect to a Chroma server and apply a request timeout.

    `chromadb.HttpClient` connects while it is built, so an unreachable server fails here, at
    startup, with a clear message. It also creates its HTTP session without a timeout and offers
    no option to set one, so a hung server would block requests forever; we set the timeout on
    that session afterwards and fail loudly if a Chroma upgrade moves it.
    """
    try:
        client = cast(
            "Client",
            chromadb.HttpClient(host=host, port=port, ssl=ssl, settings=_client_settings()),
        )
    except ValueError as exc:
        scheme = "https" if ssl else "http"
        raise RuntimeError(f"Cannot connect to Chroma at {scheme}://{host}:{port}: {exc}") from exc

    session: Any = getattr(getattr(client, "_server", None), "_session", None)
    if session is None or not hasattr(session, "timeout"):
        client.close()
        raise RuntimeError(
            "Cannot set the Chroma request timeout: the client's HTTP session was not found "
            f"(chromadb {chromadb.__version__}); update app/storage/chroma_clients.py"
        )
    session.timeout = timeout_seconds
    return client


def create_chroma_client(settings: Settings) -> Client:
    """Build the Chroma client selected by `CHROMA_MODE` (embedded or HTTP)."""
    if settings.chroma_mode == "http":
        return create_http_client(
            settings.chroma_host,
            settings.chroma_port,
            ssl=settings.chroma_ssl,
            timeout_seconds=settings.chroma_timeout_seconds,
        )
    return create_persistent_client(settings.chroma_path)
