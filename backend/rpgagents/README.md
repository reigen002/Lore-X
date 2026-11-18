# 🎮 Backend - RPG Gaming Assistant API

**FastAPI backend with CrewAI multi-agent system, ChromaDB RAG, and smart rate limit fallback.**

For the managed BM25/vector pipeline, incremental document lifecycle, optional
reranker and verified results, see the [root README](../../README.md) and
[technical report](../../docs/HYBRID_RETRIEVAL_REPORT.md).

Core backend service that powers the game assistant sidebar widget. Handles intelligent search routing, conversation persistence, and seamless LLM fallback when API quotas are exhausted.

## ✨ Key Features

*   **FastAPI REST API**: 7 endpoints for chat, conversations, and widget serving
*   **🧠 Intelligent Query Routing**:
  *   **API `/chat` path**: ChromaDB retrieval, trusted web fallback, and bounded Groq evidence assessment
    *   **Fallback**: Uncertainty if evidence assessment is unavailable
    *   **CLI agent path**: Full CrewAI execution through `main.py`
*   **Hybrid Search Engine**:
    *   **ChromaDB RAG**: Semantic search and local reranking of cached game data
    *   **Web Search**: Serper API + DuckDuckGo for non-cached queries
    *   **Auto-Indexing**: Web results automatically cached for future queries
    *   **Relevance Checks**: Game/item/season validation plus passage reranking
*   **Persistent Conversations**:
    *   SQLite database with game-level separation
    *   Message history with timestamps
    *   Indexed queries for fast retrieval
*   **Multi-Agent Workflow**:
    *   **Researcher Agent**: Searches and gathers information
    *   **Game Expert Agent**: Formats answers to 1-3 sentences max

## 🚀 Quick Start

### Prerequisites
| Component | Version |
|-----------|---------|
| **Python** | 3.10+ |
| **Groq API Key** | [Get here](https://console.groq.com/keys) |
| **Serper API Key** | [Get here](https://serper.dev/) |

### Installation

1. **Install dependencies** (in this directory)
   ```bash
   pip install -e .
   ```

2. **Configure API keys** (create `.env` in project root)
   ```env
  GROQ_API_KEY=your_key_here
   SERPER_API_KEY=your_key_here
   CHROMA_DB_PATH=./chroma_db
   ```

   API, CLI, and MCP share `<repository root>/chroma_db` by default. Relative
   `CHROMA_DB_PATH` overrides resolve from the repository root, regardless of
   the launch directory; absolute paths are also supported.

### Run Backend

```bash
# Option 1: Start API server from the repository root (recommended for widget)
python -m uvicorn rpgagents.api:app --app-dir backend/rpgagents/src --host 127.0.0.1 --port 8000

# Option 2: Start API server from this directory
python -m uvicorn rpgagents.api:app --app-dir src --host 127.0.0.1 --port 8000

# Option 3: Interactive CLI
python -m rpgagents.main
```

✅ API running on: **http://127.0.0.1:8000**
📖 OpenAPI docs: **http://127.0.0.1:8000/docs**

## 📡 API Endpoints

### Chat Endpoint (Main)
```
POST /chat

Request:
{
  "game_name": "Valorant",
  "message": "best agent for beginners?",
  "conversation_id": "optional-uuid"  # Auto-generated if omitted
}

Response:
{
  "conversation_id": "550e8400-e29b-41d4-a716-446655440000",
  "game_name": "Valorant",
  "answer": "Phoenix, Sage, and Brimstone are great for beginners...",
  "timestamp": "2026-05-02T12:34:56.789Z"
}
```

### Conversation Management

```
POST /conversations
Create new conversation

GET /conversations?game_name=Valorant
List conversations by game

GET /conversations/{conversation_id}
Get single conversation details

GET /conversations/{conversation_id}/messages
Fetch all messages in conversation
```

### Widget
```
GET /widget
Serves embeddable HTML sidebar UI
```

## 🧠 Query Processing Pipeline

### Flow Diagram
```
POST /chat
    ↓
quick_search(game_name, query)
    ├─ GameSearchTool → ChromaDB or trusted web fallback
    ├─ Auto-index only relevant gaming results
    ├─ Groq assesses evidence; render source quotations
    └─ Return uncertainty if assessment fails

    ↓
ConversationStore.add_message()
    ├─ Store user message
    └─ Store assistant response

    ↓
Response to client
    └─ conversation_id, answer, timestamp
```

### Search Strategy

**Scenario 1: First Query (No Cache)**
```
Query: "best Valorant agent for beginners?"
  ↓
quick_search() → rag_then_format()
  ├─ GameSearchTool searches ChromaDB → not found
  └─ Fallback to web search
     └─ Serper API returns 10 results
        └─ Results indexed in ChromaDB ✅
  ↓
Assess evidence and render validated quotations
  ↓
Response sent + stored in SQLite
```

**Scenario 2: Cached Query**
```
Query: "Valorant agents for new players?"
  ↓
quick_search() → rag_then_format()
  ├─ ChromaDB retrieves up to 30 candidates
  │  Validate game/item/season/freshness, then rerank passages locally
  └─ No web search needed
  ↓
Groq assesses cached evidence; render validated quotations
  ↓
Response sent (0 web-search calls; 1 Groq evidence assessment)
```

**Scenario 3: Rate Limit Hit**
```
Query: "Elden Ring build?"
  ↓
crew_search() attempts → Groq rate limit exceeded ❌
  └─ Catches "429" or "RESOURCE_EXHAUSTED"
  ↓
Fallback: direct_search() [no LLM]
  └─ Returns raw search results
  ↓
Response continues working ✅ (graceful degradation)
```

## 🏗️ Architecture

### Directory Structure
```
src/rpgagents/
├── main.py                    # Entry point, CLI, API startup
├── api.py                     # FastAPI app, 7 endpoints
├── crew.py                    # CrewAI agents definition
├── conversation_store.py      # SQLite conversation storage
│
├── config/
│   ├── agents.yaml            # Agent personality/roles
│   └── tasks.yaml             # Task descriptions/outputs
│
└── tools/
    ├── game_search_tool.py    # RAG search + fallback logic
    └── web_search_tool.py     # Serper API + DuckDuckGo
```

### Database Schema

#### conversations table
```sql
CREATE TABLE conversations (
    id TEXT PRIMARY KEY,
    game_name TEXT NOT NULL,
    title TEXT,
    created_at TIMESTAMP,
    updated_at TIMESTAMP
)
CREATE INDEX idx_game_name ON conversations(game_name)
```

#### messages table
```sql
CREATE TABLE messages (
    id TEXT PRIMARY KEY,
    conversation_id TEXT FOREIGN KEY,
    role TEXT,  -- 'user' or 'assistant'
    content TEXT,
    created_at TIMESTAMP
)
CREATE INDEX idx_conversation ON messages(conversation_id)
```

Location: `knowledge/conversations.sqlite3`

### ChromaDB Structure

**Location**: `<repository root>/chroma_db/` (shared by API, CLI, and MCP)

**Collections**: One per game
- `game_valorant`
- `game_hollow_knight`
- `game_elden_ring`
- etc.

**Documents**: Web search results, indexed automatically
- **Metadata**: game ID, source URL/title, retrieval time, and available publication/update dates and season
- **Embedding**: Sentence Transformers (all-MiniLM-L6-v2)
- **Distance metric**: Cosine distance (`hnsw:space=cosine`)
- **Candidate count**: Up to 30, followed by validation, local ranking and up to 12 assessed passages

## ⚙️ Configuration

### Cache Relevance and Freshness

`GameSearchTool.search()` returns a structured retrieval result. Chroma retrieves up to 30 chunks; metadata and scope checks precede local cross-encoder ranking. Up to 12 diverse passages reach the Groq evidence assessor. Relevance scores order passages; every requested fact and condition must be supported before the result can use the cache route.

The same contract assesses cached and web evidence. Unknown citations, invented quotations, malformed provider output, missing facts and conflicting requirements prevent complete cache acceptance. Open-ended latest/current requests additionally require evidenced current status. Explicit historical versions/dates do not need proof that they remain the latest.

Incomplete cached evidence triggers one web-search invocation, then one assessment of fresh plus compatible cached passages. There are at most two assessment calls per request. Web search itself may perform several prepared queries and fetch up to six pages. Extraction preserves short facts, lists, infobox fields and labeled table rows, including row/column spans. Source metadata records full pages, snippets or mixed content. Ranking precedes the 12,000-character page budget.

The cache and live assessment use identical passage units. Stable source IDs avoid duplicates caused by input order. Refresh removes obsolete source chunks only after a successful replacement upsert; replaced source text is excluded from the final assessment.

Existing game/item/platform/mode/season/source checks remain. `CACHE_FRESHNESS_TTL_SECONDS` defaults to 3600 for time-sensitive reuse; known source dates must be valid and within 90 days. Recent retrieval alone does not prove latest status. Stable questions can reuse undated legacy evidence. Maintained wikis and official sites are preferred while other relevant sources remain eligible.

`rag_then_format()` now renders only validated source quotations and attached citations. A partial answer states its limits; assessment/provider failures return uncertainty. The API no longer makes a separate generative formatting call or returns unchecked snippets on assessor failure.

### Response Format
The HTTP API renders validated source quotations with mapped source URLs and explicit uncertainty when evidence is partial. CrewAI CLI tasks use the separate [config/tasks.yaml](src/rpgagents/config/tasks.yaml) response instructions.

### LLM Settings
The API evidence assessor lives in [answer_evidence.py](src/rpgagents/tools/answer_evidence.py): model `qwen/qwen3.8-27b`, temperature 0, 4096 maximum output tokens, 35-second timeout and no SDK retries. The following settings apply to the separate CrewAI CLI loop:
**File**: [crew.py](src/rpgagents/crew.py)
**Temperature**: 0.3 (more deterministic, less creative)
**Model**: `groq/qwen/qwen3.8-27b`
**Max Tokens**: None (default)

### Web Search
**Primary**: Serper API (google.serper.dev)
**Fallback**: DuckDuckGo (ddgs package)
**Filters**:
- Language: English only
- Domains: Maintained game wikis, official publishers and relevant independent guides
- Blocks: Non-English sites (baidu.com, qq.com, etc.)

## 🔄 Error Handling

### Rate Limit (429)
An evidence-assessment rate limit never authorizes a cache hit. Cached assessment failures trigger the bounded web fallback, and unavailable final assessment returns uncertainty. The separate `crew_search()` CLI path retains its direct-search fallback; direct search now also assesses evidence.

### No Results
**Behavior**:
1. ChromaDB search → No complete supported evidence
2. Falls back to web search
3. Caches new results
4. Retries with cache on future queries

### Network Errors
**Behavior**:
- Serper API down → Falls back to DuckDuckGo
- DuckDuckGo also down → Returns cached results only
- Returns error message to client if no fallback available

## 📊 Technologies

| Component | Technology | Purpose |
|-----------|-----------|---------|
| **API** | FastAPI 0.104+ | REST endpoints |
| **Server** | Uvicorn | ASGI server |
| **RAG** | ChromaDB | Semantic search |
| **Embeddings** | Sentence Transformers | Vector generation |
| **Search** | Serper API + DuckDuckGo | Web search |
| **Web Scraping** | BeautifulSoup4 | Extract search results |
| **LLM** | Groq qwen/qwen3.8-27b | Evidence assessment |
| **Agents** | CrewAI | Multi-agent orchestration |
| **Database** | SQLite | Message storage |
| **Task Queue** | Optional: Celery/Redis | Async processing |

## 🧪 Testing

### Test Chat Endpoint
```bash
curl -X POST http://127.0.0.1:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"game_name":"Valorant","message":"best agent for beginners?"}'
```

### Test Caching
1. Query 1: "Valorant agent tips" → uses web search
2. Query 2: Same query again → assess sufficient cached evidence without web search
3. Check logs for `"Local Source"` vs `"Web Index"`

### Test Rate Limit Fallback
1. Make enough queries to hit your Groq rate limit
2. Next query should return results (no error)
3. Check logs for `"Fallback: direct_search()"`

### Check Database
```bash
sqlite3 knowledge/conversations.sqlite3
sqlite> SELECT * FROM conversations;
sqlite> SELECT * FROM messages;
```

### Monitor ChromaDB
```python
from chromadb import Client
client = Client()
collection = client.get_collection("game_valorant")
print(f"Documents in collection: {collection.count()}")
```

## 🚀 Production Deployment

### Optimizations
1. **Disable reload**: Remove `reload=True` in main.py
2. **Use Gunicorn**: `gunicorn src.rpgagents.api:app --workers 4`
3. **Environment Variables**: Use `python-dotenv` (already integrated)
4. **Database**: Consider migrating from SQLite to PostgreSQL for multi-user
5. **Caching**: Add Redis for query result caching

### Security
1. Enable CORS only for trusted domains
2. Add API key authentication for `/chat` endpoint
3. Rate limit endpoints (FastAPI middleware)
4. Validate input length (prevent injection)
5. Use HTTPS in production

### Scaling
1. Implement request queuing (Celery + Redis)
2. Shard ChromaDB collections by game/region
3. Cache Groq responses in Redis
4. Use connection pooling for SQLite → PostgreSQL
5. Monitor API quota usage

## 📝 Known Limitations

1. **ChromaDB Size**: In-memory by default, grows with cached queries
   - Solution: Implement periodic cleanup or use persistent backend

2. **Groq Rate Limits**: Vary by plan and model
  - Solution: Automatic fallback works ✅ or upgrade tier

3. **Serper Quota**: Limited free tier calls
   - Solution: Prioritize cached searches, upgrade if needed

4. **SQLite Concurrency**: Not ideal for multi-user
   - Solution: Use PostgreSQL in production

## 🔧 Troubleshooting

### "Cannot find module rpgagents"
```bash
cd backend/rpgagents
pip install -e . --force-reinstall --no-deps
```

### "429 RESOURCE_EXHAUSTED"
- ✅ Expected - system auto-falls back
- Check logs for confirmation
- Upgrade API tier if frequently hitting limit

### "No results found"
1. Verify ChromaDB is initialized: `ls chroma_db/`
2. Inspect metadata filters, selected passages and missing/conflicting assessment requirements
3. Try web search with: `SERPER_API_KEY` set

### "API won't start"
1. Verify port 8000 is free: `lsof -i :8000`
2. Check Python version: `python --version` (need 3.10+)
3. Verify dependencies: `pip list | grep fastapi`

## Live cache reuse tests

From the repository root, run:

```powershell
.venv/Scripts/python.exe backend/rpgagents/tests/test_live_cache_reuse.py --live
```

This opt-in suite loads `backend/rpgagents/.env` and clears only
`game_gta_vice_city`, `game_valorant`, and `game_red_dead_redemption_2` in the
configured shared Chroma directory. It leaves the newly indexed evidence in
those collections after the run. It requires real Serper and Groq credentials
and network access; normal unittest discovery skips it.

For each game it posts an original question and a paraphrase to the real
`api.py` `/ask` endpoint through FastAPI's `TestClient`. It checks the initial
web search, subsequent cache hit with zero web-search calls, real reranker
execution, unchanged chunks on reuse, expected facts in both retrieved context
and formatted answers, and citations grounded in that context. Wrappers observe
the real implementations without substituting responses or model scores.

The questions cover Vice City's PC health cheat, Valorant's full/half Spike
defuse times, and the white Arabian's story-mode location in RDR2. Expected facts
and independent reference URLs are recorded with each case. These are focused
factual checks, not a comprehensive correctness evaluation of every sentence.

The JSON report at `.tmp/multi_game_cache_reuse.json` includes both answers,
retrieved passages, reranker scores, source metadata, cache counts, timings,
individual checks, and whether unrelated collections remained unchanged.
Use `--report <path>` to retain a separate report for another run.

## Broader retrieval validation

An additional opt-in suite covers eight games with 24 scenarios, 72 real backend
requests, and 12 controlled cache probes. It uses a fresh evaluation directory
and preserves the configured production cache. Each paraphrase starts from the
original request's indexed snapshot. See the [protocol and commands](../../docs/RETRIEVAL_VALIDATION.md)
for case definitions, scoring limits, isolation, and full-answer review.

```powershell
.venv/Scripts/python.exe backend/rpgagents/tests/evaluate_retrieval.py --live
```

## 📄 License

MIT License - See [LICENSE](../../LICENSE) file
