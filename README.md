# 🎮 RPG Gaming Assistant - Embeddable Game Sidebar

**An embeddable game sidebar powered by retrieval, web search, and source-backed evidence assessment.**

The **RPG Gaming Assistant** is a full-stack application with a resizable, toggleable sidebar UI for a browser or game overlay. It answers game-related questions using cached knowledge (ChromaDB), web search (Serper API + DuckDuckGo), and bounded evidence assessment (Groq). The backend returns validated source quotations and citations, with uncertainty when evidence or provider access is insufficient.

## Verifiable retrieval and document lifecycle

The managed pipeline separates ingestion, retrieval, fusion, ranking and answer
verification. Its SQLite document registry is separate from conversation history.
It records canonical game/source IDs, content hashes, desired/applied revisions
and tombstones. Chroma holds rebuildable chunk vectors with matching identities.
Both BM25 and vector candidates are authorized against active registry records,
then deduplicated through configurable Reciprocal Rank Fusion. An optional cached
CPU cross-encoder reranks a bounded candidate pool before evidence assessment.

Lore-X preserves the player's question for verification. The planner can add one
normalized search variant, ask for clarification when a subject is missing, or
use an optional constrained rewrite for descriptive questions. Clear questions
skip the rewrite. The default `LORE_X_QUERY_REWRITE=0` adds no model call.
If the cache lacks evidence, Lore-X searches the web, checks page quality,
confirms writes in Chroma and **retrieves again** before assessing the combined
evidence. A snippet can help with this request but cannot replace an indexed page.
See the [search loop, tracing and configuration](docs/SEARCH_RUNTIME.md#query-planning-and-recovery).

In the [December 27 local shorthand comparison](docs/SEARCH_RUNTIME.md#offline-shorthand-comparison),
the planner expanded three of 22 questions across nine games and 100 documents.
Both configurations scored 96.21% Recall@5, 100% Recall@10, 0.7273 MRR@10
and 0.8014 NDCG@10. This pilot measured document retrieval only. The
optional model rewrite and factual answer accuracy remain unevaluated.

New evidence assessments bind each supported requirement to an explicit answer
span in its cited source context. Nearby antecedent sentences are retained when
needed to name the answer; missing bindings trigger correction or an incomplete
answer. Previously cited support is prioritized in corrective rounds within the
existing passage/character limits, while refreshed URLs replace old evidence.
These checks strengthen grounding; they do not establish that a source claim is
true.

```mermaid
flowchart LR
    S[Source upsert / deletion] --> R[SQLite desired documents and chunks]
    R --> V[Apply revision to Chroma]
    V --> A[Check read-back before marking applied]
    Q[Game question] --> P[Original and at most one search variant]
    P --> B[BM25 over active registry records]
    P --> C[Chroma similarity]
    C --> F[Filter through active registry]
    B --> H[RRF and deduplication]
    F --> H
    H --> K[Optional bounded CPU reranking]
    K --> E[Existing source validation and evidence assessment]
    E --> W[Web fallback if evidence incomplete]
    W --> D[Check game, scope, quality and duplicates]
    D -->|Eligible articles| S
    A -->|Repeat search after publication| P
    D -->|Request-only evidence| K
```

SQLite and Chroma updates are **not atomic together**. Desired state commits
first; pending updates and tombstones are excluded from retrieval. A failed
vector update remains repairable with `reconcile`. Unchanged content is not
re-embedded; metadata-only changes use metadata updates. Reconciliation checks
missing/stale vector rows and performs a bounded rotating orphan scan. It can
also populate a fresh vector store from the durable registry. A file lock beside
the registry serializes lifecycle operations across local processes with a
10-second wait limit. Keep one backend process per embedded Chroma store.
The lock does not synchronize Chroma's in-memory state across different clients.
Back up the registry and its `.initialized` marker together.

New collections use cosine distance. Existing collections retain their original
geometry and are never silently replaced during reads. Legacy vectors remain
explicitly marked `legacy_unmanaged` in diagnostics until imported. Once a game
has managed registry state, unmanaged rows cannot contribute candidates. Repeated
legacy import cannot replace managed corrections or resurrect tombstones.
Implicit raw-file ingestion discovers only unregistered sources; edits to a
registered source require an explicit upsert/refresh. A leftover raw file cannot
undo a managed correction or deletion during an ordinary search.

Configuration:

| Variable | Default | Purpose |
|---|---:|---|
| `DOCUMENT_REGISTRY_PATH` | `<CHROMA_DB_PATH>.documents.sqlite3` | Shared application/CLI registry; relative overrides resolve from repository root |
| `RETRIEVAL_MODE` | `hybrid` | `vector` (`dense` alias), `bm25`, or `hybrid` |
| `RETRIEVAL_VECTOR_LIMIT` | `30` | Managed semantic candidate count |
| `RETRIEVAL_LEXICAL_LIMIT` | `30` | Managed lexical candidate count |
| `RETRIEVAL_FUSED_LIMIT` | `40` | Managed fused candidate bound |
| `RETRIEVAL_RRF_K` | `60` | Positive RRF rank constant |
| `RETRIEVAL_RERANK` | `0` | Set `1` to enable CPU cross-encoder reranking |
| `RETRIEVAL_RERANK_LIMIT` | `20` | Maximum assessed candidate pool sent to reranker |
| `RETRIEVAL_RERANK_TIMEOUT` | `5` | Seconds including local model load and inference |

Reranking uses `cross-encoder/ms-marco-MiniLM-L6-v2`, CPU execution and cached
local weights. A timeout cannot stop native inference; one process-wide worker
prevents queued model jobs, and managed retrieval retains its fused order when
ranking is unavailable. Managed BM25 reuses postings and validated rows keyed by
registry path, game and SQLite generation. Document changes invalidate the game
in the same transaction, including pending revisions and tombstones. Reads still
check SQLite before reuse. Each process retains up to four games with at most
10,000 chunks and 4 million text and metadata characters each. Larger games
rebuild on demand. Legacy collections still scan their unmanaged snapshot.

Maintenance commands use local cached embedding weights and make no generation
calls. `refresh` expects a JSON list of `source`, `text`, and optional scalar
`metadata` objects. Mutations are bounded (100 documents by default); partial
failures return a nonzero exit status with safe per-document diagnostics.

```powershell
# Set an isolated path for experiments; omit it only for intentional normal-store maintenance.
$env:CHROMA_DB_PATH = '.tmp/example-index'
$env:DOCUMENT_REGISTRY_PATH = '.tmp/example-index.documents.sqlite3'
.venv/Scripts/python.exe -m rpgagents.index_cli --game 'Fixture Game' upsert --source guide.txt --file guide.txt
.venv/Scripts/python.exe -m rpgagents.index_cli --game 'Fixture Game' delete --source guide.txt
.venv/Scripts/python.exe -m rpgagents.index_cli --game 'Fixture Game' refresh --manifest documents.json --max-documents 100 --delete-missing
.venv/Scripts/python.exe -m rpgagents.index_cli --game 'Fixture Game' reconcile --max-documents 100
.venv/Scripts/python.exe -m rpgagents.index_cli --game 'Fixture Game' import-legacy --max-documents 100 --dry-run
.venv/Scripts/python.exe -m rpgagents.index_cli --game 'Fixture Game' import-legacy --max-documents 100
```

For an intentional rebuild, select a **new empty** `--chroma` directory and pass
the existing `--registry` path to `reconcile`; repeat bounded passes until all
documents are checked. No production cache was changed during verification.

Offline evaluation uses 64 original fictional fixture documents across four
namespaces and 32 graded queries. It compares main's L2 vector ranking before its
0.45 web-routing cutoff, BM25, hybrid and hybrid plus the real cross-encoder. It
uses isolated stores, cached model weights, fixed seeds/CPU threads, repeated warm
queries and native process RSS. It makes no Groq, search-provider or download calls.

```powershell
.venv/Scripts/python.exe -m unittest discover -s backend/rpgagents/tests -p 'test_*.py'
.venv/Scripts/python.exe backend/rpgagents/tests/evaluate_offline_retrieval.py --validate-only
.venv/Scripts/python.exe backend/rpgagents/tests/evaluate_offline_retrieval.py --output docs/offline_retrieval_results.json --repeats 3 --threads 2
```

See the [technical report](docs/HYBRID_RETRIEVAL_REPORT.md) and
[auditable rankings, metrics and measurements](docs/offline_retrieval_results.json)
for exact verified results and limitations. Distances and reranker scores are
ranking signals, not factual accuracy or calibrated confidence. The authored
fixture and its judgments are not independent evidence of real-game answer quality.

The following results come from the December 16 offline rerun on 64 authored
documents, 32 queries, four games and three measured repetitions per query.
The linked historical report retains the previous build's timings. Run
`backend/rpgagents/tests/benchmark_search_load.py` for the separate
[concurrent retrieval comparison](docs/SEARCH_RUNTIME.md).

| Mode | Recall@5 / @10 | MRR@10 | NDCG@10 | Warm p50 / p95 ms | Sampled peak RSS MiB |
|---|---:|---:|---:|---:|---:|
| Main vector L2 | 1.0000 / 1.0000 | 1.0000 | 0.9680 | 16.15 / 17.70 | 567.81 |
| BM25 | 0.9219 / 0.9219 | 0.9271 | 0.8162 | 0.63 / 0.97 | 265.02 |
| Hybrid | 1.0000 / 1.0000 | 0.9844 | 0.9099 | 20.17 / 30.16 | 569.65 |
| Hybrid + reranker | 1.0000 / 1.0000 | 1.0000 | 0.9595 | 214.50 / 284.40 | 931.14 |

This is a 64-document/32-query authored fixture on a Ryzen 5 4600H with two CPU
threads per benchmark mode, not a production load test. Reranking improved hybrid
ranking here but did not exceed vector-only NDCG and cost substantially more CPU
latency and memory. Full hardware/model versions and cold costs are in the report.

## ✨ Key Features

*   **🎮 Embeddable Sidebar Widget**: Resizable, toggleable right-side panel with gaming aesthetic - works in any browser or game overlay.
*   **💬 Persistent Conversations**: SQLite chat history with game-name metadata and optional game filtering, retained across sessions.
*   **🧠 Hybrid Intelligence**:
    *   **Local First**: ChromaDB retrieves cached game data with local relevance reranking
    *   **Web Fallback**: Serper API + DuckDuckGo for non-cached queries
    *   **Auto-caching** stores eligible articles after checking the source and content.
*   **📖 Evidence Assessment**:
    *   **Model**: Groq `qwen/qwen3.8-27b` checks requested facts and conditions using structured output
    *   **Validation**: Each supported fact requires an exact quotation from an identified passage
    *   **Availability**: Provider errors return uncertainty; unchecked text is not used as a verified answer
*   **🔍 RAG Pipeline**:
    *   Semantic search with Sentence Transformers and cosine distance, followed by
        game/item/season validation and a local passage reranker
    *   Automatic indexing when web discovery returns eligible articles
    *   Stable source IDs support replacing cached source chunks without input-order duplicates

Earlier submission and freeze documents describe a previous snapshot. The managed
retrieval section and linked technical report above document this revision. No
broad accuracy, scalability, or production-readiness claim is made.

### Limited cache pilot observation

A saved 9 October 2026 Elden Ring Moonveil pilot contains one original request and two paraphrased requests about the same topic. The original used two web-search rounds and indexed 183 chunks; both paraphrases used cached evidence with zero web-search calls and unchanged chunk counts. Each paraphrase started from the original's snapshot. These are two correlated observations, not a general cache-hit rate or accuracy improvement. Human output-review fields were incomplete, and this historical pilot was not rerun for the freeze. The raw report is retained locally at `.tmp/retrieval_validation/20261009T070014Z_393f22/report.json`.

## 🚀 Quick Start

### Prerequisites

| Component | Requirement |
|-----------|------------|
| **Python** | 3.10–3.12; the verified environment uses 3.11.14 |
| **Groq API Key** | [Get here](https://console.groq.com/keys) |
| **Serper API Key** | [Get here](https://serper.dev/) |

### Installation & Setup

1. **Clone repository**
   ```bash
   git clone <your-repo>
   cd Lore-X
   ```

2. **Create virtual environment**
   ```bash
   python -m venv .venv
   .venv\Scripts\Activate.ps1  # Windows
   source .venv/bin/activate  # Mac/Linux
   ```

3. **Install dependencies from the repository root** (where `pyproject.toml` lives)
   ```bash
   python -m pip install -e .
   ```

   Alternatively, `uv sync --frozen` creates/synchronizes `.venv` from the root `uv.lock`. The offline tests below use the existing repository `.venv`; a clean dependency installation was not executed during the freeze.

4. **Configure API keys** (create `.env` in project root)
   ```env
   GROQ_API_KEY=your_key_here
   SERPER_API_KEY=your_key_here
   CHROMA_DB_PATH=./chroma_db
   ```

   API, CLI, and MCP share `<repository root>/chroma_db` by default. Relative
   `CHROMA_DB_PATH` overrides resolve from the repository root, regardless of
   the launch directory; absolute paths are also supported.

## 🎮 Running the Application

### **Terminal 1: Start Backend API**
```bash
python -m uvicorn rpgagents.api:app --app-dir backend/rpgagents/src --env-file .env --host 127.0.0.1 --port 8000
```
✅ Backend: **http://127.0.0.1:8000**  
📖 API Docs: **http://127.0.0.1:8000/docs**

### **Terminal 2: Start Frontend Server**
```bash
cd frontend
python -m http.server 3000
```
✅ Frontend: **http://localhost:3000**

### Usage
1. Open browser to `http://localhost:3000`
2. Enter game name (e.g., "Valorant", "Elden Ring")
3. Type your question
4. Read the returned answer or verification message

### Offline checks and MCP

From the repository root on Windows:

```powershell
.venv/Scripts/python.exe -m unittest discover -s backend/rpgagents/tests -p 'test_*.py'
```

The default suite uses deterministic fixtures and mocked providers. The live three-game class is opt-in and skipped by default. Tests use temporary stores; no paid query is needed. See the [technical report](docs/HYBRID_RETRIEVAL_REPORT.md) for exact baselines, final results and limitations.

After installing the package, start the MCP stdio server with `rpgagents-mcp` or `python -m rpgagents.mcp_server`. It loads the first existing `.env` at the repository root or `backend/rpgagents/`, in that order. `ask_game_question` shares the HTTP answer pipeline; `search_game_knowledge` returns assessed evidence context. Both use Groq assessment, and neither writes conversation messages. MCP behavior was tested through the in-process dispatcher; an external stdio session was not exercised.

### Conversations and access

Without `LORE_X_API_TOKENS`, only loopback clients with a local Host can access the shared
local history. Existing conversations stay with the local profile after the SQLite
migration. For separate profiles, configure `LORE_X_API_TOKENS` as a JSON object
mapping stable names to unique random bearer tokens. MCP selects one profile with `LORE_X_MCP_TOKEN`.
See [configuration and limits](docs/SEARCH_RUNTIME.md) before exposing the service.

Chat validates the owner and game before saving a message. A short follow-up
can use the previous fully supported answer's subject. The original wording
stays in history. `/ask` stays independent of conversation history.

### Request and failure contract

Required game names, questions, and chat messages are stripped of surrounding whitespace and must contain at least one character. HTTP rejects missing, incompatible, or blank required fields with 422 before search or persistence. MCP also validates its required query and conversation-ID text.

`/ask` and `/chat` preserve their original envelopes by default. Add `?details=true`
to request `outcome`, `route` and any available `retry_after_seconds`. HTTP 200 can
carry `answered`, `incomplete`, `abstained`, `retrieval_failure` or
`provider_unavailable`.
Unhandled exceptions still return safe HTTP 500 messages. The API returns 409
for game mismatches or a busy conversation and 503 for exhausted search slots.

Chat writes commit separately: failed generation can leave a user message, and retries append messages. Conversation writes are not idempotent and whole turns are not atomic. `/health` is a static liveness response, not a dependency-readiness check.

## 🏗️ Architecture

```
┌──────────────────────────────────────────────────┐
│        Frontend (Port 3000)                       │
│  HTML/CSS/JS Sidebar + LocalStorage State        │
└────────────────┬─────────────────────────────────┘
                 │ HTTP POST /chat
                 ↓
┌──────────────────────────────────────────────────┐
│      Backend (Port 8001 - FastAPI)               │
├──────────────────────────────────────────────────┤
│                                                   │
│   GameSearchTool.search()                        │
│   ├─ Chroma + BM25 + optional local reranking    │
│   ├─ Groq assesses complete question coverage   │
│   └─ Web search, publish, retrieve, reassess     │
│       ↓                                           │
│   Validated quotations + citations, or uncertainty│
│       ↓                                           │
│   Conversation Store (SQLite)                    │
│       ↓                                           │
│   Response + ID                                  │
└──────────────────────────────────────────────────┘
                 ↑
      ← JSON Response
                 │
        ┌────────┴──────────┐
        ↓                   ↓
   Frontend Updates    ChromaDB Indexes
   Message List        Web Results
```

## 🪟 Embeddable Widget Behavior

* **Sidebar Toggle**: Click button or press `Ctrl+K` to open/close
* **Game Selection**: Set game name at top
* **Conversation History**: Persists in SQLite with game-name metadata
* **Message Storage**: User + Assistant messages stored with timestamps
* **Auto-Save** stores panel preferences locally. Private drafts and tokens stay in memory.
* **Responsive**: Adjusts width (min 280px, max 600px) via drag


## ⚙️ Configuration

### Cache Retrieval
- ChromaDB returns up to 30 candidates; cosine distance does not decide acceptance.
- Game, platform/mode, named subject, acquisition intent, season, and freshness checks run before a
  local `cross-encoder/ms-marco-MiniLM-L6-v2` reranker. Scores order candidates;
  they do not certify answer completeness.
- A diverse pool of up to 12 passages receives a structured evidence assessment.
  Every requested fact and condition must be supported before cache reuse.
  Incomplete cache evidence triggers web search and the same assessment contract.
- Discovery builds searches from intent, game, explicit constraints and any
  missing requirement. Optional [source hints](backend/rpgagents/src/rpgagents/tools/source_catalog.json)
  can suggest a site or a same-origin guide directory. Games without entries
  use the same pipeline. Set `LORE_X_SOURCE_HINTS=0` to skip seeded lookups.
- `CACHE_FRESHNESS_TTL_SECONDS=3600` controls reuse for time-sensitive questions.
  Recently retrieved trusted sources can be reused without publication dates.
  Known source dates still must be within 90 days; retrieval time does not prove latest status.
  Explicit current/latest requests also require evidence establishing current status.
- When enabled, the reranker uses locally cached weights and stays loaded per backend process.
  Managed results retain fused ordering on failure. A legacy cache reranker failure triggers web refresh.

Implementation: [game_search_tool.py](backend/rpgagents/src/rpgagents/tools/game_search_tool.py)

### Response Format
The API renders assessed source quotations with mapped citations. Partial answers
include uncertainty; there is no additional generative formatting call.
See [answer_evidence.py](backend/rpgagents/src/rpgagents/tools/answer_evidence.py).

The separate CrewAI CLI path retains its [task configuration](backend/rpgagents/src/rpgagents/config/tasks.yaml).

### LLM Temperature
The API evidence assessor uses temperature `0`. The separate CrewAI CLI settings
are defined in [crew.py](backend/rpgagents/src/rpgagents/crew.py).

## 📂 Project Structure

```
Lore-X/
├── README.md (this file)
├── .env (API keys configuration)
├── .venv/ (Python virtual environment)
├── pyproject.toml (package metadata and dependencies)
├── uv.lock (locked environment)
├── chroma_db/ (shared ChromaDB cache for API, CLI, and MCP)
│
├── frontend/
│   ├── index.html          (sidebar UI)
│   ├── styles.css          (gaming aesthetic theme)
│   ├── script.js           (interactivity + API integration)
│   └── README.md           (frontend docs)
│
└── backend/
    ├── knowledge/
    │   └── conversations.sqlite3          (message history)
    └── rpgagents/
        ├── README.md       (backend-specific docs)
        │
        ├── output/                        (generated guides)
        │
        └── src/rpgagents/
            ├── main.py                    (CLI + API startup)
            ├── api.py                     (FastAPI endpoints)
            ├── crew.py                    (CrewAI agents)
            ├── chroma_path.py             (shared cache path resolver)
            ├── conversation_store.py      (SQLite storage)
            ├── input_validation.py        (shared required-text validation)
            │
            ├── config/
            │   ├── agents.yaml            (agent definitions)
            │   └── tasks.yaml             (task definitions)
            │
            └── tools/
                ├── game_search_tool.py    (cache/web retrieval + assessment routing)
                ├── answer_evidence.py     (structured assessment + quotation rendering)
                └── web_search_tool.py     (Serper + DuckDuckGo)
```

## ✍️ Author

*   **Reigen002** - *Initial work* - [GitHub Profile](https://github.com/reigen002)

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

Copyright (c) 2026 Reigen002. All rights reserved.
