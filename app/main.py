from collections.abc import AsyncIterator
from contextlib import AsyncExitStack, asynccontextmanager

import structlog
from asgi_correlation_id import CorrelationIdMiddleware
from fastapi import FastAPI
from openai import OpenAI

from app.api.errors import REQUEST_ID_HEADER, register_exception_handlers
from app.api.limits import RequestSizeLimitMiddleware
from app.api.routes import router
from app.config import Settings
from app.dependencies import AppServices
from app.logging_config import configure_logging
from app.metrics import setup_metrics
from app.rag.llm import AnswerGenerator, Embedder, OpenAIAnswerGenerator, OpenAIEmbedder
from app.storage.chroma_clients import create_persistent_client
from app.storage.vector_store import ChromaVectorStore, VectorStore

# Placeholder so the app can start (and serve /health, /documents) without a key;
# OpenAI-backed routes return 503 until OPENAI_API_KEY is configured.
_UNCONFIGURED_API_KEY: str = "unconfigured"

log = structlog.get_logger(__name__)


def build_openai_client(settings: Settings) -> OpenAI:
    """Create the OpenAI client with the configured timeout and retry budget.

    The SDK retries connection errors, 408, 409, 429 and 5xx responses with exponential
    backoff; `openai_max_retries=0` disables that.
    """
    return OpenAI(
        api_key=settings.openai_api_key.get_secret_value() or _UNCONFIGURED_API_KEY,
        timeout=settings.openai_timeout_seconds,
        max_retries=settings.openai_max_retries,
    )


def create_app(
    settings: Settings | None = None,
    *,
    vector_store: VectorStore | None = None,
    embedder: Embedder | None = None,
    generator: AnswerGenerator | None = None,
) -> FastAPI:
    """Build the FastAPI application; services are created at startup and closed at shutdown.

    Every argument is optional: `settings` defaults to `Settings()`, and the vector store,
    embedder and generator default to the Chroma/OpenAI implementations. Tests pass fakes to
    avoid live API calls. The app takes ownership of a `vector_store` passed in and closes it
    on shutdown. Services exist only while the lifespan is running, so use the app as a context
    manager in tests (`with TestClient(app)`).

    Run with: ``uvicorn app.main:create_app --factory --reload``
    """
    resolved = settings or Settings()
    configure_logging(resolved.log_level, json_logs=resolved.log_json)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        """Build `AppServices` on startup and release their resources on shutdown."""
        async with AsyncExitStack() as stack:
            store = vector_store or ChromaVectorStore(
                create_persistent_client(resolved.chroma_path)
            )
            stack.callback(store.close)

            resolved_embedder, resolved_generator = embedder, generator
            if resolved_embedder is None or resolved_generator is None:
                client = build_openai_client(resolved)
                stack.callback(client.close)
                resolved_embedder = resolved_embedder or OpenAIEmbedder(
                    client, resolved.embedding_model
                )
                resolved_generator = resolved_generator or OpenAIAnswerGenerator(
                    client, resolved.chat_model
                )

            app.state.services = AppServices(
                settings=resolved,
                vector_store=store,
                embedder=resolved_embedder,
                generator=resolved_generator,
            )
            log.info(
                "app_started",
                chat_model=resolved.chat_model,
                embedding_model=resolved.embedding_model,
                openai_configured=resolved.openai_configured,
            )
            yield
            log.info("app_stopping")
            del app.state.services

    app = FastAPI(title="doc-qa-api", version="0.1.0", lifespan=lifespan)
    # Added first so it runs inside the correlation-ID middleware and its 413 carries the ID.
    app.add_middleware(RequestSizeLimitMiddleware, max_bytes=resolved.max_request_bytes)
    app.add_middleware(CorrelationIdMiddleware, header_name=REQUEST_ID_HEADER)
    if resolved.metrics_enabled:
        setup_metrics(app)
    app.include_router(router)
    register_exception_handlers(app)
    return app
