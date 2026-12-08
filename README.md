# doc-qa-api

REST API RAG service: upload tech docs (PDF, Markdown, TXT) and ask questions. Answers are JSON with citations.

Project rules: [PROJECT_RULES.md](PROJECT_RULES.md). Design: [DESIGN.md](DESIGN.md).

## Decisions and changes

- Decisions with real alternatives are recorded as ADRs in [docs/adr](docs/adr/README.md).
- Every change is listed in [CHANGELOG.md](CHANGELOG.md).
- Commit messages follow Conventional Commits and carry `Why`, `What`, `Tests`, `Docs`, and (when relevant) `ADR` lines in the body.

## Setup

Python 3.11 to 3.13. Dependencies are managed with [uv](https://docs.astral.sh/uv/getting-started/installation/) and pinned in `uv.lock`.

```bash
uv sync                  # creates .venv from uv.lock (runtime + dev tools)
uv run python scripts/warm_tiktoken.py   # one-time download of the tokenizer file
cp .env.example .env
# set OPENAI_API_KEY in .env
```

The warm step fills `.cache/tiktoken` (ignored by git) so chunking, tests and containers need no network afterwards ([ADR-0008](docs/adr/0008-token-aware-chunking-library.md)); tests stop with a clear message if it is missing. Set `TIKTOKEN_CACHE_DIR` to use another directory.

Use `uv run <command>` to run anything inside the environment (or `source .venv/bin/activate`). To change dependencies use `uv add <pkg>` (or `uv add --dev <pkg>`), which updates `pyproject.toml` and `uv.lock` together; commit both.

## Configuration

Settings come from environment variables or a local `.env` file ([pydantic-settings](https://docs.pydantic.dev/latest/concepts/pydantic_settings/), [ADR-0004](docs/adr/0004-config-lifespan-and-health.md)). Invalid values stop startup with a validation error; the API key is never printed. Chroma options that the selected `CHROMA_MODE` ignores are rejected.

| Variable | Default | Meaning |
| --- | --- | --- |
| `OPENAI_API_KEY` | empty | Required for ingest and query (503 without it) |
| `CHAT_MODEL` | `gpt-4o-mini` | Answer model |
| `EMBEDDING_MODEL` | `text-embedding-3-small` | Embedding model |
| `OPENAI_TIMEOUT_SECONDS` | `30` | Per-request timeout for OpenAI calls |
| `OPENAI_MAX_RETRIES` | `2` | SDK retries (0-10) with backoff on connection errors, 408, 409, 429 and 5xx |
| `CHROMA_MODE` | `embedded` | `embedded` (local directory) or `http` (Chroma server, [ADR-0009](docs/adr/0009-chroma-server-mode.md)) |
| `CHROMA_PATH` | `data/chroma` | Embedded Chroma directory (embedded mode only) |
| `CHROMA_HOST` | `localhost` | Chroma server host (http mode only) |
| `CHROMA_PORT` | `8000` | Chroma server port (http mode only) |
| `CHROMA_SSL` | `false` | Use HTTPS to reach Chroma (http mode only) |
| `CHROMA_TIMEOUT_SECONDS` | `10` | Per-request timeout for Chroma calls (http mode only) |
| `CHUNK_SIZE_TOKENS` | `800` | Maximum chunk size in `cl100k_base` tokens |
| `CHUNK_OVERLAP_TOKENS` | `150` | Overlap between chunks in tokens (counted inside the size; must be smaller than it) |
| `MAX_FILE_BYTES` | `10485760` | Per-file upload limit (400 when exceeded) |
| `MAX_REQUEST_BYTES` | `52428800` | Whole-request limit, checked from `Content-Length` before the body is read (413); must be >= `MAX_FILE_BYTES` |
| `LOG_LEVEL` | `INFO` | `DEBUG`, `INFO`, `WARNING`, `ERROR` or `CRITICAL` |
| `LOG_JSON` | `true` | JSON lines on stdout; `false` for readable console output in development |
| `METRICS_ENABLED` | `true` | Expose Prometheus metrics at `/metrics` |
| `ALLOWED_EXTENSIONS` | `[".pdf", ".md", ".markdown", ".txt"]` (JSON list) | Accepted file types |

## Run

```bash
uv run uvicorn app.main:create_app --factory --reload
```

The app is built by a factory, so importing `app.main` has no side effects (no `data/` created).

To use a separate Chroma server instead of the embedded store (the server must be running first; use the same release as the locked client):

```bash
uv run chroma run --path /tmp/chroma-data --port 8000
CHROMA_MODE=http CHROMA_HOST=127.0.0.1 CHROMA_PORT=8000 uv run uvicorn app.main:create_app --factory
```

Health endpoints: `GET /health/live` (alias `/health`) answers 200 while the process is up and never checks dependencies; `GET /health/ready` answers 200 when the API key is set and the vector store responds, otherwise 503 with a list of `reasons`. Use live for restarts and ready for traffic routing.

## Logging

Logs are written to stdout as one JSON object per line (`timestamp`, `level`, `logger`, `event`, plus fields). Our logs, stdlib logs and uvicorn's logs share this format ([ADR-0005](docs/adr/0005-observability-stack.md)). Set `LOG_JSON=false` for readable output while developing. The service logs counts and ids only (for example `documents_ingested` with `document_count` and `chunk_count`); API keys, file contents, filenames and questions are never logged.

Every response carries an `X-Request-ID` header, and every log line written during that request has the same `request_id`. Send your own `X-Request-ID` (a UUID, dashed or 32-hex) to trace a call across services; anything else is replaced with a generated ID.

## Operations

`GET /metrics` serves Prometheus metrics ([ADR-0005](docs/adr/0005-observability-stack.md)); set `METRICS_ENABLED=false` to turn it off. Main series: `http_requests_total{handler,method,status}` (status grouped as `2xx`, `4xx`, `5xx`), `http_request_duration_seconds{handler,method}` (buckets up to 30s) request/response size summaries, and runtime metrics (`python_gc_*`, `python_info`, plus `process_*` CPU, memory and file descriptors on Linux). `handler` is the route template, for example `/documents/{document_id}`, so label cardinality stays bounded. Health probes and `/metrics` are not counted.

`/metrics` has no authentication: expose it only on a private network. Counters are per instance, so scrape every replica.

## Errors

Errors (except FastAPI's 422 validation errors) share one JSON shape:

```json
{ "detail": "OpenAI request timed out", "request_id": "4ede32b925734861abd48c8b03ca8b41" }
```

`request_id` equals the `X-Request-ID` response header; quote it when reporting a problem. Unexpected failures return `500` with `"Internal server error"`; the details are only in the logs. Status codes per failure are listed in [DESIGN.md](DESIGN.md#failure-modes).

## Chroma troubleshooting

- **Startup fails with `Cannot connect to Chroma at ...`** (`CHROMA_MODE=http`): the server must be running before the API starts; check `CHROMA_HOST`, `CHROMA_PORT`, `CHROMA_SSL`.
- **`/health/ready` says `vector store is unreachable`**: Chroma does not answer a heartbeat. Requests that need it return `503` meanwhile.
- **`/health/ready` says `vector store server version is incompatible with this client`**: the server and the `chromadb` client are different major versions (for example a 0.x server with the locked 1.x client). Run the Chroma image with the same release as the client (`uv pip show chromadb`); the log line `vector_store_version_mismatch` has both versions. Chroma 1.5.9 servers report a fixed `1.0.0`, so only the major version is compared, and a mismatch within the same major is not detected.
- **Documents ingested before the registry was added are not listed**: the store logs `registry_missing` at startup. Delete the Chroma data and re-ingest ([ADR-0010](docs/adr/0010-documents-registry.md)).

## Chroma troubleshooting

- **Startup fails with `Cannot connect to Chroma at ...`** (`CHROMA_MODE=http`): the server must be running before the API starts; check `CHROMA_HOST`, `CHROMA_PORT`, `CHROMA_SSL`.
- **`/health/ready` says `vector store is unreachable`**: Chroma does not answer a heartbeat. Requests that need it return `503` meanwhile.
- **`/health/ready` says `vector store server version is incompatible with this client`**: the server and the `chromadb` client are different major versions (for example a 0.x server with the locked 1.x client). Run the Chroma image with the same release as the client (`uv pip show chromadb`); the log line `vector_store_version_mismatch` has both versions. Chroma 1.5.9 servers report a fixed `1.0.0`, so only the major version is compared, and a mismatch within the same major is not detected.
- **Documents ingested before the registry was added are not listed**: the store logs `registry_missing` at startup. Delete the Chroma data and re-ingest ([ADR-0010](docs/adr/0010-documents-registry.md)).

## Example

Upload:

```bash
curl -s -X POST http://127.0.0.1:8000/documents \
  -F "files=@README.md"
```

Query:

```bash
curl -s -X POST http://127.0.0.1:8000/query \
  -H "Content-Type: application/json" \
  -d '{"question":"What does this service do?","top_k":5}'
```

## Tests

Tests mock OpenAI (hash embeddings + fake generator). They never call the live API.

```bash
uv run pytest
```

### Running integration tests

Tests marked `integration` (in `tests/integration/`) run the store and API against a real Chroma server over HTTP. They are skipped by default. Start a server, then select them:

```bash
uv run chroma run --path /tmp/chroma-it --port 8000   # in another terminal
uv run pytest -m integration
```

Set `CHROMA_TEST_HOST` / `CHROMA_TEST_PORT` if the server is not on `127.0.0.1:8000`. Each test uses uniquely named collections and removes them, so the server can be reused. With no server the run stops with a message that says how to start one. CI will run them against the Chroma container (Plan 09). For a production-like check use the same Chroma release as the locked client (`uv pip show chromadb`).

## Quality checks

All of these must pass before every commit:

```bash
uv run ruff check            # lint (also enforces the docstring rule)
uv run ruff format --check   # formatting; run `uv run ruff format` to fix
uv run mypy                  # strict type check (required by PROJECT_RULES.md)
uv run pytest
```

Optional, but recommended: run the same checks (plus whitespace/YAML/TOML hooks) automatically on `git commit`:

```bash
uv run pre-commit install          # once per clone
uv run pre-commit run --all-files  # run manually
```

Audit dependencies for known vulnerabilities (needs network):

```bash
uv run pip-audit
```

Known findings (2026-11-03): `chromadb 1.5.9` has 5 advisories with no fixed release yet (PYSEC-2026-311, -3813, -3814, -3815). They concern the Chroma HTTP server (remote model loading, RBAC/tenant checks). Embedded mode with OpenAI embeddings does not expose them. With `CHROMA_MODE=http`, keep the Chroma server on a private network that only the API can reach, and do not enable its auth providers or remote-code options ([ADR-0009](docs/adr/0009-chroma-server-mode.md)).

Ruff is configured in `pyproject.toml` (line length 100; rules E, F, I, B, UP, S, D with Google docstring style). Module docstrings (`D100`) are not required, matching `PROJECT_RULES.md`; `assert` is allowed in tests.
