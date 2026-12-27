# Lore-X search runtime

The HTTP API uses the same retrieval and evidence checks for `/ask` and `/chat`. Of those two routes, only `/chat` reads or writes conversations. The earlier [December 16 measurements](benchmarks/2026-12-16/search-runtime.json) include four retrieval modes and eight load experiments.

## Query planning and recovery

The December 27 search loop applies to both HTTP routes and the shared search tool.
The sidebar still sends the original message. Only chat resolves a supported
previous topic and saves the conversation. A short unresolved reference such as
“How do I beat him?” returns a clarification with the existing `abstained`
outcome and `none` route. That path needs no search or model call.

| Setting | Default | Behavior |
| --- | --- | --- |
| `LORE_X_QUERY_REWRITE` | `0` | Set to `1` to permit one Groq rewrite of a short descriptive identification question. It uses the verifier's credential and quota lock, skips a busy lock, and allows four seconds, 192 output tokens and zero retries. |
| `LORE_X_SEARCH_SECONDS` | `110` | One cooperative deadline between 1 and 140 seconds for search. Remote calls use the remaining budget. Running inference, synchronous I/O and lock waits can finish after the deadline. |
| `LORE_X_SOURCE_HINTS` | `1` | Set to `0` to disable seeded site and directory lookups. Edition exclusions and learned domain history remain active. |
| `RETRIEVAL_MAX_WEB_ROUNDS` | `2` | Allows one initial search and up to one correction for a missing requirement. Set to `1` to disable the second round. |

1. The planner normalizes whitespace, Unicode, a common spelling error and
   selected gaming shorthand. For example, `1h str dex int reqs` expands to
   `one-handed strength dexterity intelligence requirements`. It preserves
   quoted abbreviations and keeps the original question for verification.
   A rewrite must retain the ordered content words, numbers and negations.
   Rejected or unavailable rewrites fall back to the local plan.
2. Each distinct variant runs in the same game namespace. Two variants can
   run concurrently. The second fusion counts each document once per list
   with reciprocal rank weight `1 / (RETRIEVAL_RRF_K + rank)`. Ties favor
   original order. Different documents get a first passage before additional
   passages from the same document. A failed extra lookup leaves the original
   results available.
3. Incomplete evidence can trigger web discovery. A fetched page must pass
   source, topic, scope, length and quality checks before automatic indexing.
   Only full pages with at least 60 characters and eight distinct words
   qualify. Snippets and mixed page/snippet extracts are temporary. A valid
   page can still be wrong. Verification checks whether the cited text
   supports the requested answer.
4. Publication checks tombstones under the writer lock. After vector changes,
   Chroma must return the expected chunk IDs, text and metadata before SQLite
   exposes the revision. On failure the revision stays pending for
   `reconcile`. Fresh text may still be assessed for this request. Successful
   publication triggers another retrieval against the new generation.
   Refreshed URLs supersede old passages. Duplicate rounds and identical
   evidence skip another verification. Provider failure stops correction.

The per-game history in `LORE_X_RUNTIME_DIR/sources.sqlite3` records a hash of
the game ID, domain, counters for pages, failures and citations, and last-seen
time. Reads use up to 128 domains seen in 90 days. Writes prune that game's
older rows. A domain with two or more citations, an observed page and a
positive track record can suggest a site search. Reputation also breaks
relevance ties. It never bypasses source checks.

For a request trace, copy the `X-LoreX-Request-ID` response header from
`/ask` or `/chat` and find its `search_trace` record in the backend log.
The record shows intent, rewrite status, candidate counts, web rejection
reasons, confirmed writes, re-retrieval, verification attempts, reported
token counts and timings. It omits the question, source URLs and quotes.
Token counts reflect available provider usage fields. These counters do
not measure billing or factual accuracy.

Before migrating older collections, back up the store and stop clients
using embedded Chroma. Run the [legacy import preview](../README.md#verifiable-retrieval-and-document-lifecycle)
first. It counts eligible sources without publishing documents. Opening a
store can initialize an empty registry. Import skips registered sources,
tombstones and sources marked as containing snippets. Review unmarked legacy
content separately. The application never bulk-imports legacy chunks on request.

### Offline shorthand comparison

The [paired measurements](benchmarks/2026-12-27/query-plans.json) use 22
handwritten shorthand questions, 100 frozen documents, nine games, the same
relevance labels in each arm and local MiniLM embeddings with two CPU threads
on an AMD Ryzen 5 4600H.
The comparison ranks the first ten unique documents from up to 40 hybrid
results. Each query gets a warm-up lookup followed by one timed retrieval per
arm with alternating order. Only three questions triggered an extra variant.

| Hybrid input | Recall@5 | Recall@10 | MRR@10 | NDCG@10 | Median retrieval |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original shorthand | 0.9621 | 1.0000 | 0.7273 | 0.8014 | 24.11 ms |
| Local plan | 0.9621 | 1.0000 | 0.7273 | 0.8014 | 23.75 ms |

The measured ranking metrics were unchanged. Each of the three expanded
questions took longer. Their median rose from 25.76 to 36.49 ms. The
overall median across all 22 queries cannot establish a speedup.
Timing excludes planning, web access and
verification. The run did not exercise live rewrites or judge answer accuracy.
The frozen article text is local. To repeat the comparison, use the matching
dataset hash from the report and locally cached model weights.

```powershell
.venv/Scripts/python.exe backend/rpgagents/tests/evaluate_query_plans.py --dataset .tmp/real_game_retrieval_pool.json --output .tmp/query-plans.json
```

### Regression checks on December 27, 2026

The backend baseline ran 289 tests with one skip. After the changes, 312
passed and one opt-in live test was skipped.
The integration tests use temporary SQLite and Chroma stores, fixture
embeddings and simulated web and verification responses. They exercise
cache reuse, post-write ranking, recovery from a silent write failure,
request tracing and unchanged conversation behavior.

## Profile configuration

The default local mode requires a loopback client address and a local Host header. All local users share one history. Bind both services to loopback. A proxy that rewrites the peer address and Host can make a remote request look local, so enable tokens before using any proxy.

For separate profiles, generate random tokens in a private terminal. This PowerShell example sets the environment for the current session. Keep the resulting credentials private.

```powershell
$alice = .venv/Scripts/python.exe -c "import secrets; print(secrets.token_urlsafe(32))"
$bob = .venv/Scripts/python.exe -c "import secrets; print(secrets.token_urlsafe(32))"
$env:LORE_X_API_TOKENS = @{alice=$alice; bob=$bob} | ConvertTo-Json -Compress
$env:LORE_X_MCP_TOKEN = $alice
.venv/Scripts/python.exe -m uvicorn rpgagents.api:app --app-dir backend/rpgagents/src --host 127.0.0.1 --port 8000
```

Send `Authorization: Bearer <token>` on private HTTP routes. MCP binds one profile at startup. Rotate secrets by keeping the profile name and restarting both servers. Reusing an existing name grants access to that profile's history. The API and MCP must share configuration and storage. Missing or invalid credentials return HTTP 401 in configured mode. Empty or malformed token maps stop startup. The public health endpoint reports `auth_required` when configured.

`LORE_X_ORIGINS` accepts comma-separated additional HTTP(S) origins. Defaults allow HTTP loopback origins on ports 3000, 8000 and 8001. Origin checks supplement authentication. Use HTTPS for remote connections. Protect the database, backups, local runtime files and logs with filesystem permissions. Keep live SQLite files out of source control. This is static bearer authentication with operator-managed profiles. It provides neither individual account enrollment nor per-user quotas.

The SQLite migration assigns existing conversations to the local profile. They remain available in local mode. Token profiles see only their own conversations and messages. Indexed game documents remain shared by game. Unknown or foreign IDs return 404 in token mode. Local chat retains the previous new-conversation behavior for an unknown ID. Switching games requires a new chat. The API rejects a mismatch with 409 before a message or search.

## Conversation context and outcomes

The latest assistant turn can supply one subject of at most seven words and 80 characters from validated quoted evidence. For example, after a supported answer naming the Silver Key, “Where do I find it?” searches for “Where do I find Silver Key?”. The original user message is committed first and the assistant text and metadata commit together afterward. A failed turn can leave a user message. Retrying appends another turn. A dangling user turn, an unverified reply or a legacy message without metadata stops topic reuse. Ambiguous references can remain unresolved. The implementation sends no conversation transcript to search or verification.

`POST /ask?details=true` and `POST /chat?details=true` retain the string result or answer and expose these machine-readable fields.

| Field | Meaning |
|---|---|
| `outcome` | `answered` for full evidence coverage, `incomplete` for partial quotations, `abstained` for no supported quotation, `retrieval_failure` for search or index failure, `provider_unavailable` for verification failure |
| `route` | `cache`, `web` or `none` from the retrieval result |
| `retry_after_seconds` | Optional rounded-up provider cooldown at response time |

`GET /conversations/{id}/messages?details=true` returns stored outcomes and routes where available. It omits old retry intervals and private topic hints. Older clients still get their original fields. Source support alone cannot guarantee factual correctness.

## Resource limits

- `LORE_X_MAX_INFLIGHT` defaults to four concurrent HTTP searches, with a configurable range of 1–64. Saturation returns 503. A concurrent turn against an active conversation returns 409. Both include `Retry-After: 1`. To bound the number of lock files, IDs share 4,096 lock slots. A rare collision can also return a retryable 409.
- `LORE_X_RUNTIME_DIR` defaults to `.lore-x-runtime` under the repository root. Processes on one host must share this directory and use the same limits. An OS file lock serializes requests per provider key and model. Only the quota expiry, allowed response headers and error class persist. Waiting for a busy provider is capped at one second. The existing one-retry rule for explicit provider delays up to 30 seconds still applies. These limits do not coordinate separate hosts.
- Managed BM25 caches validated chunks and weighted term postings. A SQLite trigger updates the per-game generation for each committed document change. Missing registries fail closed. Cold searches, writes and large namespaces can still require a full read. Vector matches must pass revision, content and metadata checks independently. Use the document lifecycle commands for all updates.
- Set `RETRIEVAL_RERANK=1` to opt into the cached local cross-encoder. See the [current offline results](../README.md#verifiable-retrieval-and-document-lifecycle) for the CPU and ranking tradeoff.

## Concurrent retrieval experiment

On a Ryzen 5 4600H with 12 logical CPUs, Windows build 26300, Python 3.11.14 and Chroma 1.1.1, the runner indexed 50 synthetic documents with 1,000 chunks in one game. Each row below compares 50 timed queries after warmup, first rebuilding the postings on every search and then reusing them. Worker count means concurrent Python threads in a single process.

| Mode | Workers | Rebuild p50 / p95 ms | Reuse p50 / p95 ms | Rebuild / reuse queries per second |
|---|---:|---:|---:|---:|
| BM25 | 1 | 21.48 / 22.72 | 1.33 / 1.67 | 43.06 / 697.81 |
| BM25 | 4 | 134.08 / 216.29 | 5.17 / 6.92 | 27.76 / 730.18 |
| Hybrid | 1 | 28.18 / 62.23 | 6.36 / 8.03 | 25.72 / 151.92 |
| Hybrid | 4 | 136.43 / 225.88 | 11.38 / 29.46 | 26.50 / 264.40 |

All 200 warm rankings matched their paired rebuilds. Process RSS sampled after each batch ranged from 258.08 to 267.54 MiB. These are whole-process samples in one run. The experiment uses real SQLite and Chroma with a deterministic two-dimensional fixture embedding. It measures the retriever after registry initialization and excludes the browser, HTTP, neural inference, web search and answer verification. The rebuild column uses the same implementation with snapshot caching disabled. It is not a measurement of a previous commit.

Run from the repository root with dependencies installed and both neural models cached locally.

```powershell
$env:PYTHONPATH = 'backend/rpgagents/src'
$env:HF_HUB_OFFLINE = '1'
$env:OTEL_SDK_DISABLED = 'true'
.venv/Scripts/python.exe backend/rpgagents/tests/benchmark_search_load.py
.venv/Scripts/python.exe backend/rpgagents/tests/evaluate_offline_retrieval.py --output .tmp/remaining-offline.json --threads 2 --repeats 3
.venv/Scripts/python.exe -m unittest discover -s backend/rpgagents/tests -p 'test_*.py'
```
