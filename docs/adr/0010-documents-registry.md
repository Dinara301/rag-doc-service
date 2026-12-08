# 0010. Documents registry

- Status: Accepted
- Date: 2026-12-08

## Context

`list_documents` loaded the metadata of every chunk and counted in Python on each call, so it cost O(chunks). `query` also calls it to tell an empty store from an unanswerable question.

## Options

- Registry collection in Chroma: one small record per document (filename, chunk count); no new dependency.
- Paginate the full scan: bounds memory, still O(chunks).
- External SQL table: transactional, but a new dependency and a second store to run.

## Decision

- A second collection, `<collection>_registry`, holds one record per document. `list_documents` reads only it.
- Write order keeps listings truthful without transactions: on add, chunks first and registry last; on delete, registry first and chunks last. A failed add lists nothing (ingest then deletes the leftover chunks, ADR-0007); a failed delete is not listed and a retry removes the leftover chunks.
- No migration (the project is pre-release): data written before the registry is not listed. The store logs `registry_missing` at startup; delete the Chroma data and re-ingest.

## Consequences

- Listing cost depends on the number of documents, not chunks.
- Leftover chunks can be searchable for a short time after a failed add or delete until cleanup or a retry; they are never listed.
- Chroma has no cross-collection transactions, so this ordering is the consistency model; a SQL store would replace it.
