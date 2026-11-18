# Verifiable retrieval upgrade

User specification: hybrid retrieval, optional reranking, incremental lifecycle,
offline judgments/metrics, compatible endpoints and persistence. Work in develop
is explicitly authorized. Commit only the upgrade and required retrieval
dependencies; no push or main integration before validation.

## Verified starting points

- Actual GitHub main: `7dbb21f0b6cfbbe5d95155782dcf7494767ae79b`; 14 offline tests pass.
- Current develop HEAD: `aefde42`, substantial pre-existing work; 178 tests run,
  1 skipped. Never overwrite unrelated files, databases, frontend or credentials.
- Main has vector-only retrieval, a 0.45 distance cutoff, web refresh, source/index
  based chunk IDs, a separate Groq formatter, and per-message SQLite commits.
  No main BM25/reranker/MCP. Develop has additional evidence validation and
  prototype BM25/RRF code; these are not evidence of main functionality.

## Architecture

SQLite stores desired documents/chunks, hashes, revisions, tombstones and vector
application state. Desired state commits before Chroma changes. Failed mutations
remain pending and are reconciled deterministically; there is no cross-store
transaction. Both retrieval lanes consult active registry records, so obsolete,
pending and deleted vector results cannot authorize retrieval. Lexical scores
are rebuildable from those records. Writes are bounded; document limits and
single-process writer synchronization are explicit. Registry loss is not silently
treated as an empty healthy index.

`DocumentIndex(registry_path, collection, game_id)` provides
`upsert(source,text,metadata=None) -> document_id`, `delete(source) -> bool`,
`records() -> list[dict]`, `refresh(documents,max_documents=100,delete_missing=False)`
and `reconcile(max_documents=100) -> dict`. Each record contains `id`,
`document_id`, `text`, `metadata`. Metadata includes game/source identity,
content hash and revision. Canonical document identity is independent of content.

`HybridRetriever(collection, records_callable, config, reranker=None)` exposes
`search(query, mode='hybrid') -> list[dict]` and `last_diagnostics`.
Independent semantic and BM25 candidate lists are deduplicated through configurable
RRF. `RetrievalConfig` bounds each lane, fusion and reranking. Optional CPU
cross-encoder loading is cached; timed-out work cannot create an unbounded queue.
Returned rows retain document identities and scores without calling distances
confidence. Game namespaces are isolated at storage and retrieval.

The existing API envelopes, provider errors, web fallback and per-message
conversation writes remain intact. GameSearchTool adapts retrieval records to its
existing evidence boundary. A registry path lives beside the configured Chroma
directory; tests inject temporary paths. Legacy vectors require explicit import
or clearly reported legacy operation; migration never silently deletes them.

Offline evaluation uses a checked-in authored game-document fixture, paraphrases,
hard negatives and graded qrels. Compare main L2 vector ranking, BM25, hybrid and
hybrid+reranker using identical corpus/judgments. Report Recall@5/10, MRR@10,
NDCG@10, warm latency distributions, process RSS, cold/index costs and hardware.
No claim that this small fixture establishes factual accuracy or production scale.

## Acceptance

Tests cover updates, stale chunks, deletions, idempotence, refresh, partial failure,
reconciliation/corruption, empty stores, isolation, optional ranking and outages.
Exact main and develop baselines, offline results, reproducible commands and
limitations appear in the final report/README. No paid API calls or production
cache mutations during evaluation.
