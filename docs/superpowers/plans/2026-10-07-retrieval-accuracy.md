# Retrieval Accuracy Implementation Plan

> For agentic workers: execute the tightly coupled retrieval changes in this session with test-first checkpoints. Review each deliverable before integration.

**Goal:** Implement the evidence stage of the approved context-aware assistant direction and measure accuracy changes without altering the frozen benchmark questions.

**Architecture:** Metadata validation and local reranking produce a bounded set of source passages. A structured evidence assessment decides whether every requested fact is supported; a deterministic renderer emits only validated source quotations and citations. The same contract serves cached and fresh sources.

**Tech Stack:** Existing Python, FastAPI, Pydantic, Chroma, Sentence Transformers, BeautifulSoup, Groq, and unittest; no new dependency.

**Spec:** `docs/CONTEXT_AWARE_ASSISTANT.md`.

## Global constraints

- Implement retrieval accuracy first. Player memory and agent decisions are documented future stages.
- Preserve all unrelated working-tree changes and existing production cache contents during tests.
- Keep `retrieval_validation_cases.json` and original run artifacts unchanged.
- API request/response envelopes remain compatible; answer generation becomes conservative evidence rendering.
- At most one cache assessment and one post-search assessment per request; assessment errors never authorize cache reuse.
- Tests must exercise parser, selection, routing, persistence, and answer behavior. Mock external I/O for offline tests; use real providers and models for explicit live verification.
- Work in the existing checkout because the approved current state includes uncommitted retrieval changes. Do not discard, commit, or move unrelated work.

## Task 1 — Evidence contract and source-bound answers

Files: create `backend/rpgagents/src/rpgagents/tools/answer_evidence.py` and `backend/rpgagents/tests/test_answer_evidence.py`.

Interface: `assess_evidence(game_name, query, passages) -> EvidenceAssessment`; `EvidencePassage` records text, source, title, and metadata; `RetrievalResult` records route and assessment, renders tool context and the user answer.

- [x] Write failing tests for unknown citations, invented quotations, omitted/conflicting requirements, malformed provider output, empty evidence, and extractive rendering without invented claims.
- [x] Implement strict structured-output parsing and exact quotation validation using existing Pydantic/Groq.
- [x] Require every supported requirement to have a real source quote; derive final completeness from both the overall verdict and all requirement statuses.
- [x] Render only source-backed text and citations; report missing/current-status uncertainty explicitly.
- [x] Run focused tests and inspect the contract for cases where malformed output could authorize reuse.

## Task 2 — Shared cache/web assessment and consistent indexing

Files: modify `tools/game_search_tool.py`, `main.py`, existing cache/freshness/evidence tests, and add `tests/test_retrieval_assessment.py`.

Interface: `GameSearchTool.search(game_name, query) -> RetrievalResult`; `_run` retains the CrewAI string interface by formatting that result. The backend uses the structured result's answer renderer.

- [x] Write failing routing tests for incomplete cached evidence, useful lower-scoring alternative passages, conditions and metadata conflicts, provider failures, and source refresh deleting obsolete chunks.
- [x] Preserve metadata filters; rank a bounded, diverse pool rather than accept the top passage as a complete answer.
- [x] Assess cached evidence before returning a cache route. Search once on insufficient support and reassess compatible cached plus fresh evidence without retaining replaced stale source text.
- [x] Use the same passage units for indexing and live assessment; make source IDs stable across document ordering and remove obsolete chunks only after successful replacement upsert.
- [x] Wire `rag_then_format` to the conservative renderer, retaining its callable compatibility and API envelopes.
- [x] Adapt prior unit tests to the revised contract without silently replacing semantic tests with assertions on mocks; semantic provider behavior is checked by live controls.

## Task 3 — Complete web evidence and source diversity

Files: modify `tools/web_search_tool.py`, `tools/evidence.py`, add `tests/test_web_evidence_extraction.py`, and retain existing web regressions.

- [x] Add failing HTML fixtures covering upgrade/attribute tables, nested inline markup, relevant short lists, and article headings.
- [x] Preserve labeled table rows and paragraphs together; remove navigation without treating arbitrary short facts as discardable headings.
- [x] Mark full-page versus search-snippet content in metadata. Keep the bounded fetched source pool available for assessment rather than discarding useful alternatives early.
- [x] Improve source discovery toward maintained documentation without hardcoding answers or imposing a universal wiki-only rule.
- [x] Run extraction and web regressions; review independent-source and scope behavior.

## Task 4 — Measurement and documentation

Files: adapt `tests/test_live_cache_reuse.py` observers and `tests/evaluate_retrieval.py`; update `docs/RETRIEVAL_VALIDATION.md`, backend README, user request flow, and a new dated results report.

- [x] Capture structured assessments, quotes, route, actual provider calls, and failure reasons; retain original gold cases and raw reports.
- [x] Make controlled-mode provider requirements explicit: web is stubbed, but the new evidence assessor calls Groq.
- [x] Run the complete offline suite.
- [x] Run real controlled cache probes and the frozen 72-request regression suite using isolated Chroma and SQLite stores.
- [x] Review full answers, including source mistakes and incomplete abstentions. Compare with the original 31/66 complete-answer and 13/29 correct-cache baselines.
- [x] Report actual results and limitations; do not claim the 80–90% target without sufficient unseen-topic validation.

## Execution notes

Baseline: 53 offline tests ran successfully with one opt-in skip on 2026-10-07. The working tree already contains unrelated modifications and earlier uncommitted retrieval work. No production cache reset is part of this implementation.

Task order: contract first; selection/indexing and extraction next; measurement after integration. Shared interface review: passages retain metadata across extraction/indexing; assessment references supplied passage IDs; renderer adds URLs from trusted application mappings rather than model-generated URLs; observer instruments the structured search path.

Completed 2026-10-08: resumed the stopped integration, ran 82 offline tests (one opt-in skip), 12 standalone real-provider controls and all 72 frozen backend requests. All implementation deliverables were reviewed. The broader benchmark records failures and does not demonstrate target accuracy; see docs/RETRIEVAL_ACCURACY_RESULTS_2026-10-08.md. Player memory and bounded agent decisions remain documented later stages.
