# Verifiable retrieval implementation plan

Spec: `docs/superpowers/specs/2026-11-17-verifiable-retrieval.md`.
Implementation uses subagent-driven-development for the independent modules;
the controller owns integration, validation, documentation and the final commit.
User explicitly chose current develop, overriding worktree setup. Do not commit
from workers or touch existing data. Work against source, not graph claims.

## Tasks and interfaces

1. Lifecycle: create `tools/document_index.py` and `tests/test_document_index.py`.
   Implement the DocumentIndex interface in the spec, deterministic source IDs,
   bounded chunks, desired/applied revisions, tombstones, content change detection,
   no re-embedding on metadata-only updates, and deterministic reconciliation.
   Failing tests precede production code. Use real temporary Chroma and fixture
   embeddings for lifecycle checks; model and provider outages are injected.
2. Retrieval: create `tools/retrieval.py`, `tests/test_retrieval_engine.py`.
   Independent lanes consume DocumentIndex records. RetrievalConfig fields:
   dense_limit=30, lexical_limit=30, fused_limit=40, rrf_k=60,
   rerank_limit=20, result_limit=10, rerank=False. Expose HybridRetriever and
   CrossEncoderReranker; preserve source text. Test deterministic fusion,
   missing/corrupt/deleted vectors, mode ablations, timeout and disabled loading.
3. Evaluation: create `tests/retrieval_benchmark.json`,
   `tests/evaluate_offline_retrieval.py`, `tests/test_retrieval_metrics.py`.
   Build authored graded fixtures, separate main-L2 and new indexes, cached local
   SentenceTransformer and CPU cross-encoder, local-only by default. Report
   rankings, metric denominators, warm p50/p95, sampled RSS, dataset/model hashes,
   dependency versions, hardware, indexing/cold costs. Test metric formulas and
   dataset validation before running models. Preserve results in docs.
4. Controller integrates lifecycle/retrieval with GameSearchTool; keeps web and
   provider boundaries and conversation semantics. Add bounded CLI upsert/delete/
   refresh/reconcile commands. Ensure legacy behavior is explicit, no blind import
   at request time. Test managed-cache retrieval and lifecycle failures through
   API; cap or disable existing reranker coherently.
5. Run focused and full tests, offline benchmark, and independent code review.
   Correct findings, record exact results and tradeoffs in README and technical
   report. Stage only upgrade files and dependencies; verify the staged tree in an
   isolated exported tree before the authorized develop commit. No push.

## Verification commands

`python -m unittest discover -s backend/rpgagents/tests -p 'test_*.py'`

`python backend/rpgagents/tests/evaluate_offline_retrieval.py --help`

The evaluator's exact local-only command and result path will be recorded once
its public CLI is implemented. No model download or generation is required.

## Preflight interface review

| Tasks | Shared contract | Resolution |
|---|---|---|
| 1/2 | Registry records: id/document_id/text/metadata | Dictionary rows; metadata includes revision/hash/game/source |
| 1/4 | Upsert/delete/reconcile and registry path | Controller passes collection plus path; no conversation DB coupling |
| 2/3 | Config, search modes, optional ranker | Worker messages carry exact signatures; evaluation excludes generation |
| 2/4 | Ranked rows to existing assessment | Keep original text and namespace, preserve error boundaries |
| 3/5 | Measured results | Generated result artifact, no hand-entered performance numbers |
| All | Existing dirty checkout | Explicit user choice; no worker commits, controller stages scoped dependencies |
