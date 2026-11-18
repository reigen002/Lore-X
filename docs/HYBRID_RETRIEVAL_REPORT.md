# Verifiable hybrid retrieval: implementation and measured results

Validated 17–18 November 2026. Repository: `reigen002/Lore-X`.
The upgrade was first committed on `develop` as
`15c7243dad056a1816d22c74e84e334267acd529`. The user subsequently authorized
integration and push to `main` after verification; the integration checks are
recorded below. No deployment was performed.

## Main integration verification

Integrated the develop upgrade with actual main
`7dbb21f0b6cfbbe5d95155782dcf7494767ae79b` in an isolated worktree, preserving
uncommitted work in the original checkout. The integrated tree passed
**221 tests in 10.631 seconds, one opt-in live test skipped, zero failures**:

```powershell
$env:PYTHONPATH = "$PWD/backend/rpgagents/src"
$env:HF_HUB_OFFLINE = "1"
$env:TRANSFORMERS_OFFLINE = "1"
$env:OTEL_SDK_DISABLED = "true"
python -m unittest discover -s backend/rpgagents/tests -p 'test_*.py'
uv lock --check --offline
```

The offline lock check passed, resolving 211 packages. Main's safe JSON exception
responses, server-side tracebacks and SQLite connection cleanup are retained.
Endpoint response envelopes and conversation persistence remain covered by tests.
The previous formatter fixtures now exercise the structured evidence assessment
boundary: failed assessment returns a safe unavailable answer and never exposes
unchecked source snippets or private exception details.

The benchmarked retrieval modules, evaluator and fixture are unchanged from the
develop commit. The measurements below remain those of that recorded benchmark;
they were not remeasured during integration. No paid provider calls or production
data changes were needed for these checks.

## Baseline and attribution

The actual GitHub main commit inspected was
`7dbb21f0b6cfbbe5d95155782dcf7494767ae79b`. Its isolated source archive passed
**14 tests** in 1.701 seconds. `/ask` and `/chat` called `quick_search`; retrieval
used Chroma/SentenceTransformer vectors, five candidates, a distance cutoff of
0.45, web fallback and automatic source caching. A separate Groq formatter
processed snippets and returned snippets on a handled formatter error. Main had
no BM25 fusion, cross-encoder, durable document registry or MCP module.

The existing local `develop` checkout at `aefde42` contained substantial
uncommitted work. Its baseline was **178 tests run, one skipped, zero failures**
in 5.846 seconds. It already contained prototype BM25/RRF, local reranking,
evidence validation and provider reliability work. These were inspected and
extended; they are not attributed to main or claimed as entirely new work here.
[The baseline record](retrieval_baseline.json) preserves this distinction.

## Delivered architecture

| Responsibility | Implementation |
|---|---|
| Desired document state and vector application | `tools/document_index.py`: `DocumentIndex` |
| Canonical identity | Normalized game plus canonical source SHA-256; stable source IDs and positional chunk IDs |
| Lexical retrieval | Positive-IDF BM25 over current active registry chunks; k1=1.5, b=0.75 |
| Semantic retrieval | Chroma similarity, joined to the same active registry snapshot |
| Fusion | Deterministic, deduplicated RRF; sum of `1/(k + rank)`, ranks start at one |
| Optional ranking | Cached local CPU `cross-encoder/ms-marco-MiniLM-L6-v2`, bounded batch/length/candidates and timeout |
| Application adapter | `GameSearchTool`: existing validation, evidence assessment and web fallback |
| Maintenance | `python -m rpgagents.index_cli`: upsert, delete, refresh, reconcile, explicit legacy import |
| Evaluation | Authored graded fixture, local-only runner, auditable per-query results and native RSS |

The default managed retrieval limits are 30 semantic candidates, 30 lexical
candidates and 40 fused candidates; RRF k defaults to 60. Application reranking
defaults to a top-20 pool, can be disabled with `RETRIEVAL_RERANK=0`, and has a
five-second timeout including model loading. Original evidence text is retained.
Distances, BM25 scores, RRF scores and cross-encoder scores are ranking signals;
none is factual accuracy or calibrated confidence.

Namespace normalization is shared by ingestion, retrieval and CLI maintenance.
HTTP source identities normalize scheme/host/default ports and discard fragments,
while preserving case-sensitive paths and query versions. Other source identities
remain stripped literals. Both retrieval lanes reference the same registry chunk
identities and original source metadata. Missing, obsolete, deleted or
inconsistent vector records cannot add unregistered evidence to results.

## Lifecycle, failure model and recovery

1. Validate a bounded operation, derive canonical identity and content hash, then
   commit desired source/chunk state to SQLite.
2. A changed revision is pending and hidden from retrieval while Chroma is updated.
   Only chunks whose text changed are re-embedded. Metadata-only changes use
   metadata updates. Fully unchanged applied upserts do no vector work.
3. Remove obsolete chunks, then mark the desired revision applied. If any vector
   operation fails, desired state remains durable and pending for reconciliation.
4. Deletion commits a tombstone before touching vectors. Deleted rows are hidden
   even if vector deletion fails. Repeated deletion and refresh are idempotent.
5. Reconciliation prioritizes pending documents, rotates through applied records,
   repairs missing/stale rows, and scans a bounded page for managed orphan vectors.

This is **not** a transaction spanning SQLite and Chroma. Failure injection tests
exercise the gap between stores, including partial multi-batch writes, failed
deletions and interrupted repair. Registry corruption and loss fail closed;
`<registry>.initialized` and managed-vector identity checks prevent a missing or
wrong registry being treated as a healthy legacy store after restart. Even when
both the database and marker are missing, managed vector identities fail closed.
Back up the registry and marker; vector rows are not automatically promoted to a
replacement authoritative registry. Missing vectors alone do not disable lexical
retrieval from an intact applied registry.

Operation bounds include 100 documents by default, 1,000,000 input characters and
1000 chunks per document, 65,536 metadata characters, and 128 vector rows per
mutation batch. Refresh validates the complete input and its deletion budget
before mutation, then reports partial failures explicitly. Reconciliation may
require repeated calls for a large index or large corruption. Unknown rows lacking
game ownership are not claimed or deleted by a namespace.

There is one process-wide writer lock, **not a cross-process lease**. Use one
mutating backend process per registry/vector-store pair. BM25 statistics are
computed from the current namespace snapshot on every query; this avoids a
separately synchronized lexical store but costs O(N) time and memory. Large-corpus
latency and multiple-writer operation have not been established.

Legacy rows are preserved and explicitly identified as `legacy_unmanaged` in
diagnostics. Managed namespaces filter unmanaged rows out until explicitly
imported. Import skips managed, pending and tombstoned sources, so repeating it
cannot undo a correction or resurrect deleted content. Ordinary reads preserve an
existing managed source even when an old raw file remains on disk: implicit
raw-file ingestion discovers only unregistered sources, while upsert/refresh owns
changes to registered sources. Discovery rechecks ownership under the writer
lock, so a concurrent explicit update or tombstone wins. Directories above the
100-file auto-discovery limit skip discovery while ordinary retrieval keeps
working. Ordinary collection reads preserve an
existing collection's geometry and identity; they never delete and rebuild it to
switch distance metrics. For a vector rebuild, select a new empty Chroma directory
and reconcile from the existing registry in bounded passes. Arbitrary numerical
embedding corruption requires that rebuild; a text/metadata audit alone cannot
prove stored embeddings are numerically correct.

## Application compatibility and verification

`/ask` retains `game`, `query`, string `result` and `timestamp`; `/chat` retains
`conversation_id`, `game_name`, string `answer` and `timestamp`. Validation and
safe provider-failure behavior remain. Retrieval failures are identified with an
internal `stage: retrieval` diagnostic; provider assessment failures remain
separate and do not trigger unnecessary web searches. Incomplete evidence still
uses web fallback and normal cache ingestion.

The conversation database is separate from the document registry. Each message
still commits separately. A failed generation may leave a user message, retries
append messages, and chat turns remain non-atomic and non-idempotent. Connection
closure fixes preserve these semantics. No production cache or chat database was
modified by validation or evaluation.

Final workspace verification ran **247 tests in 11.503 seconds: zero failures or
errors, one opt-in live test skipped**. The suite uses disposable stores and
provider fixtures; it does not call paid APIs. Coverage includes update/shortened
content, unchanged and duplicate ingestion, metadata-only changes, stale/deleted
content, repeated refresh/import, empty indexes, namespaces, vector/registry
corruption, restart markers, partial failure, reranking disabled, model timeout,
provider outages, API envelopes and committed message history.

An isolated export of the exact staged source passed **207 tests in 10.425
seconds, zero failures/errors, one live test skipped**. Imports were verified to
resolve inside that export. The difference is 40 pre-existing experimental or
broader reliability tests left outside this scoped commit, not failed or disabled
tests. Required retrieval/API reliability dependencies are included; unrelated
MCP, frontend, experimental evaluation and live database changes remain untouched.

```powershell
.venv/Scripts/python.exe -m unittest discover -s backend/rpgagents/tests -p 'test_*.py'
.venv/Scripts/python.exe backend/rpgagents/tests/evaluate_offline_retrieval.py --validate-only
.venv/Scripts/python.exe backend/rpgagents/tests/evaluate_offline_retrieval.py --output docs/offline_retrieval_results.json --repeats 3 --threads 2
```

## Evaluation method

The checked-in corpus contains **64 original fictional documents, 64 chunks,
four game namespaces and 32 queries**. Each query has two positive canonical
document judgments: 64 positive qrels in total. Grades 1–3 represent partial,
supporting and direct relevance. Other same-namespace documents are judged
nonrelevant. Queries include proper names, paraphrases and scope-sensitive
distractors. The labels were authored with the fixture and were not independently
adjudicated. No quality settings or documents were tuned after seeing results.

Recall counts distinct documents with grade >=1. MRR uses the first positive rank.
NDCG uses gain `2^grade - 1` with logarithmic discount. Metrics are macro means
over all 32 queries. Chunks are deduplicated by document before scoring; invalid,
unknown, cross-game or no-positive judgments fail validation.

The main-vector comparison uses **L2 ranking before main's 0.45 routing cutoff**;
it is not a reproduction of web-routing or final-answer accuracy. Hybrid uses
cosine vectors, so this four-way comparison does not isolate geometry changes
from fusion. All modes retrieve the same fixture and use unchanged candidate
settings. Real locally cached embeddings are generated once through lifecycle
ingestion and serialized with their identities and hashes. Each measurement mode
builds its own fresh in-memory Chroma index from those identical vectors. Query
embeddings and cross-encoder scores use the actual local models, with no stub
fallback. Model/index construction and warmup are excluded from warm latency and
reported separately. Each query warms once and then runs three times, yielding
96 latency observations per mode.

Chroma 1.1.1 exposed small persisted-index reopening/partial-batch failures during
runner development. The final benchmark deliberately uses fresh ephemeral indexes
for measurement, while setup exercises real persistent lifecycle ingestion. It
does **not** establish persistent-store reopening performance or startup recovery
throughput. This measurement adjustment did not tune the fixture or ranking
parameters. Failed trials are not presented as completed measurements.

Each mode runs in a fresh process. Native RSS is sampled every 10 ms using Windows
PSAPI (Linux uses `/proc`), targeting the actual worker PID rather than Windows'
virtualenv launcher. RSS includes runtime, index and native model allocations,
excludes other child processes, and can miss brief peaks. Filesystem caches and
background activity are not controlled. These are descriptive local measurements,
not statistical-significance or production-load results.

## Actual measured results

| Retrieval mode | Recall@5 | Recall@10 | MRR@10 | NDCG@10 | Warm p50 ms | Warm p95 ms | Peak sampled RSS MiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| Main vector L2 | 1.0000 | 1.0000 | 1.0000 | 0.9680 | 15.71 | 17.27 | 565.10 |
| BM25 | 0.9219 | 0.9219 | 0.9271 | 0.8162 | 0.86 | 1.14 | 263.64 |
| Hybrid BM25 + cosine vectors | 1.0000 | 1.0000 | 0.9844 | 0.9099 | 17.64 | 19.60 | 567.02 |
| Hybrid + cross-encoder | 1.0000 | 1.0000 | 1.0000 | 0.9595 | 188.17 | 213.54 | 929.21 |

The complete [result artifact](offline_retrieval_results.json) records full
returned top-10 rankings, qrels, candidate identities, every latency observation,
model/source/dataset hashes, denominators, process IDs and configurations. Its
status is `complete`. Model or lane failures cause a failed benchmark, not a
substituted result.

Corpus embedding/lifecycle ingestion and serialization took **36.52 seconds**,
including **32.42 seconds** for the embedding loader/imports/manifest and model.
Per-mode index construction took **0.121–0.129 seconds**, excluded from warm
timings. The reranker's first real one-pair call including lazy model load took
**2.78 seconds**. Cold costs overlap shared imports and must not be added as
independent components.

These measurements exclude request-level tool construction, automatic source
discovery, web I/O and provider generation/verification. They are not end-to-end
API response-time measurements. The final run is timestamped 2026-11-18 in the
artifact; its dataset and benchmark-module hashes were checked against the final
working source.

Hardware: AMD Ryzen 5 4600H, six cores/12 logical CPUs; reported physical RAM
16,497,311,744 bytes (about 15.36 GiB). Windows build 26200; Python 3.11.14;
Chroma 1.1.1; sentence-transformers 5.2.0; transformers 4.46.3; PyTorch 2.9.1;
NumPy 2.4.0. CPU thread count was fixed to two where supported, seed 1729.
Snapshots were `all-MiniLM-L6-v2@1110a243fdf4706b3f48f1d95db1a4f5529b4d41` and
`ms-marco-MiniLM-L6-v2@233902d25c440f23af6f7d6e94d2946bac0bee0a`.

## Tradeoffs and supported claims

BM25 is much lighter on this fixture but misses some paraphrased relevance.
Hybrid recovers those misses yet ranks graded relevance worse than vector-only.
Cross-encoder reranking improves hybrid NDCG from 0.9099 to 0.9595 and restores
MRR to 1.0000, at substantially higher latency and memory. It still does not beat
the vector baseline's NDCG. This is evidence for keeping modes and optional
reranking configurable, not for claiming universal hybrid superiority.

Supported resume wording:

- Built a game-isolated BM25/vector retrieval system with configurable RRF and
  optional cached CPU cross-encoder reranking, preserving existing API envelopes.
- Implemented idempotent document upserts, content-hash change detection,
  metadata-only updates, tombstones and bounded SQLite/Chroma reconciliation with
  failure-injection tests instead of assuming cross-store transactions.
- Created a reproducible, local-only four-mode retrieval evaluation with graded
  judgments, Recall@5/10, MRR@10, NDCG@10, latency distributions and native RSS
  measurements on a 64-document/32-query authored fixture.

Unsupported claims include measured real-game factual accuracy, general relevance
improvement over vector search, production scalability, a cache-hit rate, or a
transactional/distributed indexing system. No cloud service or new dependency was
introduced for this upgrade.
