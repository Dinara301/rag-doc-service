# 0009. Chroma server mode

- Status: Accepted
- Date: 2026-12-08

## Context

The embedded `PersistentClient` keeps data in the API process's directory, so only one API instance can use it and the API is not stateless. Stateless replicas need a shared vector store.

## Options

- Chroma server (`chromadb.HttpClient`): stays on Chroma, small change. Single node, no replication or HA, minimal auth, no cross-document transactions.
- pgvector: transactions, backups, HA, one store for metadata and vectors. A bigger migration.
- Qdrant: built for this, HA and sharding, rich filters. A new store to operate.
- Managed vector service: least operations, vendor lock-in.

## Decision

- `CHROMA_MODE=embedded` (default, local dev and tests) or `http` (`CHROMA_HOST`, `CHROMA_PORT`, `CHROMA_SSL`, `CHROMA_TIMEOUT_SECONDS`). Options that the chosen mode ignores are rejected at startup, so a forgotten `CHROMA_MODE=http` cannot silently use the local directory.
- `chromadb.HttpClient` has no timeout option and connects while it is built. We set the timeout on its HTTP session afterwards (a private attribute; startup fails loudly if a Chroma upgrade moves it) and an unreachable server fails startup with the address in the message. Building the client against a server that accepts connections but never answers can still block; the orchestrator should start Chroma first and probe it.
- Reads (`query`, `list_documents`) are retried 3 times on connection errors with `tenacity`; writes, deletes and readiness pings are not. Lost connections surface as `StoreUnavailableError` and map to a generic 503.
- Chroma stays on a private network: its auth providers are not used and the server has known unfixed advisories (see the README).
- Client and server versions are pinned together. The server's `/version` is a fixed `1.0.0` in Chroma 1.5.9, so readiness compares only major versions (catches a 0.x server with a 1.x client, not a mismatch inside one major); the exact release is pinned in the deployment files.
- `VectorStore` stays a protocol, so a swap to pgvector or Qdrant is one new class.

## Consequences

- API replicas share one store and hold no state; Chroma becomes the single point of failure.
- Startup needs Chroma to be up; a later outage is reported by `/health/ready` and, after the next steps, as 503s.
