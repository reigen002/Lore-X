# Broader retrieval validation

This opt-in evaluation measures the current backend across eight additional games: Minecraft, Terraria, Stardew Valley, Skyrim, Elden Ring, Hollow Knight, Hades, and Counter-Strike 2. The frozen [case manifest](../backend/rpgagents/tests/retrieval_validation_cases.json) contains 24 questions, independent reference URLs, required facts, and two paraphrases of each question.

## Run

From the repository root:

```powershell
# List cases without loading credentials, models, or databases.
.venv/Scripts/python.exe backend/rpgagents/tests/evaluate_retrieval.py --list

# 72 real POST /ask requests, followed by 12 controlled cache probes.
.venv/Scripts/python.exe backend/rpgagents/tests/evaluate_retrieval.py --live

# Real local embeddings, reranker, and Chroma; no search or Groq requests.
.venv/Scripts/python.exe backend/rpgagents/tests/evaluate_retrieval.py --controls-only

# Optional targeted investigation; this is not a full benchmark run.
.venv/Scripts/python.exe backend/rpgagents/tests/evaluate_retrieval.py --live --case cs2_defuse

# Offline regression checks, including the evaluator's scoring safeguards.
.venv/Scripts/python.exe -m unittest discover -s backend/rpgagents/tests -p 'test_*.py'
```

Live mode loads `backend/rpgagents/.env` and requires the installed backend dependencies, Serper and Groq credentials, and network access. It uses the real FastAPI app through `TestClient`; no separate HTTP server is required. Model files must be available locally or downloadable. Requests consume the configured services' quota.

Each run creates `.tmp/retrieval_validation/<UTC timestamp>_<unique suffix>/`, containing an isolated Chroma database, an isolated conversation SQLite database, the exact manifest, `report.json`, and a full-answer `review.md`. The production Chroma directory is hashed before and after the run. The runner rejects an overlapping evaluation path and records whether the production cache, retrieval source files, and case manifest stayed unchanged.

Exit codes: `0` means the automated checks passed; `1` means measured pipeline/check failures; `2` means evaluation setup or execution stopped. A zero exit code still requires answer review. Partial reports are saved after each completed request.

## Protocol

Each scenario starts with an empty game collection. Its original request must attempt web search. The runner records the resulting indexed chunks, including IDs, documents, and metadata. Before **each** paraphrase, it restores exactly that original snapshot. A paraphrase that falls back to web therefore cannot improve the cache available to the next paraphrase. Other scenarios for the same game also start empty.

The 24 scenarios comprise 16 stable facts, four compound or scope-sensitive questions, two dated update questions, and two invented-item questions. The temporal questions specify particular September 2026 releases; they test recent evidence handling, not unrestricted resolution of the word “latest.” Invented items are synthetic abstention probes and make no claim about every possible community mod.

The 12 controlled probes seed one known passage into the evaluation cache and invoke the real retrieval tool. Four useful passages should be reused. Eight misleading, incomplete, expired, or incorrectly scoped passages should be rejected. Chroma, embeddings, metadata gates, the reranker and the Groq evidence assessor execute normally. Web fallback is replaced with an empty sentinel. Consequently `--controls-only` also requires `GROQ_API_KEY`, network access and available provider quota. Empty or metadata-rejected evidence makes no assessment call. Controls exercise source-bound rendering, but do not test live search quality.

Production retrieval code, query wording, and expected facts remain fixed during measurement. Pipeline failures are retained for diagnosis; they are not repaired during a benchmark run.

## Interpretation

The JSON traces include HTTP status, full answers, returned evidence, actual web results, reranker passages and raw scores, retrieval logs, elapsed time, chunk counts, source metadata, structured assessments and actual assessment-call responses or failure classes. Routes come from `RetrievalResult`, and observers instrument `GameSearchTool.search()`. The API renders validated quotations without a separate formatting call. Automated checks cover required facts, explicit contradictions, citation URL membership, cold search, and paraphrase reuse. The scoring helpers reject simple negation and exclude source URLs and echoed questions from fact matching.

These checks are smoke tests. Keyword matches do not establish factual relationships, and citation membership does not establish that a source supports a claim. Review every full answer against the frozen references and returned evidence; record correctness/completeness, grounding of additional claims, and safe abstention separately from the original automated results. A correct partial answer remains incomplete. Safe abstention on an answerable question remains an accuracy miss.

Report denominators explicitly:

- Required-answer accuracy and retrieval completeness: 66 requests across 22 answerable scenarios.
- Unsupported-answer handling: six requests across two invented-item scenarios.
- Conditional paraphrase reuse: two opportunities per original request whose retrieved context passes all required-fact checks and was indexed. This is an automated eligibility proxy, not an independent proof that the entire indexed cache is sufficient.
- Cache precision: correctness/completeness of requests actually served from cache; distinguish incomplete evidence from incorrect facts.
- Controlled acceptance/rejection: four positive and eight negative probes, reported separately.
- Latency: request timings, with cold and cached requests separated when available.

An empty denominator is unmeasured. The 72 requests are correlated variants of 24 scenarios, not 72 independent topics. A single run with these games and sources cannot establish general accuracy, robustness to all stale or adversarial content, or future provider reliability. Evidence errors, unavailable pages, rate limits, and search misses remain visible in the final report. A negative control rejected solely because its assessor was unavailable demonstrates safe routing, not successful semantic discrimination; report those separately from provider-completed controls.

The 2026-10-08 implementation and measured limitations are recorded in [the evidence-assessment results](RETRIEVAL_ACCURACY_RESULTS_2026-10-08.md). The earlier raw run and baseline review remain unchanged.
