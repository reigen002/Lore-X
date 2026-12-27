# Lore-X: full user request flow

Source snapshot: 2026-10-08. This describes the current working tree, including uncommitted changes. It is a source-level trace, not a live deployment test. Paths below are relative to the repository root.

## 1. Main browser request flow

The main user journey is a synchronous request from a static sidebar to FastAPI. Retrieval uses local embeddings and web search; Groq assesses evidence; the backend renders validated quotations. The HTTP request remains open until the answer is ready.

```mermaid
flowchart TD
    A[Open frontend/index.html] --> B[Initialize sidebar and restore localStorage]
    B --> C[Enter game name and question]
    C --> D{Both trimmed inputs present?}
    D -- No --> E[Show validation error and focus missing field]
    D -- Yes --> F[Show user message; disable Send Query]
    F --> G[POST localhost:8000/chat]
    G --> H[FastAPI validates request]
    H --> I[Reuse existing conversation ID or create UUID]
    I --> J[Persist user message in SQLite]
    J --> K[quick_search → rag_then_format]
    K --> L[GameSearchTool: local cache or web retrieval]
    L --> M[Assess evidence; validate source quotations]
    M --> P[Render supported facts or uncertainty]
    P --> R[Persist assistant message in SQLite]
    R --> S[Return conversation ID, game, answer, timestamp]
    S --> T[Save conversation ID in localStorage]
    T --> U[Append answer as plain text; scroll to latest]
    U --> V[Clear query; show Ready; enable Send Query]
    G -- Network or HTTP failure --> W[Show error; keep query and visible user message]
    W --> X[Enable Send Query]
```

### Browser startup and submission

1. `frontend/index.html` loads `styles.css` and `script.js`. On `DOMContentLoaded`, the script creates `window.gameAssistant`.
2. The sidebar attaches submit, toggle, close, resize, and keyboard listeners. Ctrl/Cmd+K toggles it; Escape closes it.
3. It reads `gameAssistantState` from localStorage and restores visibility, width, game name, draft query, and conversation ID. No saved message history is fetched.
4. The player enters a game name and question. `handleFormSubmit()` trims both and rejects either when empty.
5. `submitQuery()` sets “Sending query...”, disables the submit button, and immediately appends the player's question to the visible results.
6. `submitToBackend()` sends JSON to the hardcoded API base `http://localhost:8000`.

Example request:

```http
POST /chat
Content-Type: application/json
```

```json
{
  "game_name": "Hollow Knight",
  "message": "Where can I find the Mantis Claw?",
  "conversation_id": null
}
```

Subsequent requests send the last returned conversation ID.

### API handling and persistence

1. FastAPI parses `ChatRequest`: required `game_name` and `message` text, plus an optional `conversation_id`. The shared required-text schema strips surrounding whitespace and requires at least one character. Missing fields, incompatible types, empty strings and whitespace-only strings return HTTP 422 before search or persistence. `/ask` and conversation creation use the same required-text rule.
2. The API reserves a bounded search slot, creates or looks up the conversation for the authenticated profile, checks the game and acquires the conversation lock.
3. It reads the last supported topic if present, then writes the original user message and updates the conversation timestamp.
4. `search_answer` uses the resolved query for retrieval and source verification.
5. The assistant message, outcome, route and optional topic are committed together.
6. The endpoint returns the original fields plus any requested details.

Example response with details enabled

```json
{
  "conversation_id": "<conversation-uuid>",
  "game_name": "Hollow Knight",
  "answer": "<answer text with source citations>",
  "outcome": "answered",
  "route": "cache",
  "timestamp": "<ISO timestamp>"
}
```

SQLite defaults to `backend/knowledge/conversations.sqlite3`. Conversations and individual messages have UUIDs and timestamps. Message inserts commit separately, so a failed request can leave a user message without a corresponding assistant message. Retrying with the same conversation ID appends messages; writes are not idempotent and a whole chat turn is not atomic. Store transaction scopes close their connections after success or failure.

Default clients retain the string response contract. Detailed clients can distinguish full support, partial support, abstention, retrieval failure and verification failure even when HTTP returns 200. Unexpected errors return a safe 500 with diagnostics retained in server logs.

### Browser response handling

The browser saves the returned conversation ID, appends `answer` using `textContent`, and scrolls to the newest result. Markdown and source links appear as plain text. On success it clears the question, focuses the question field, and sets “Ready”. The button is reenabled in `finally`, for both success and failure.

The save triggered by receiving the conversation ID happens before the successful question field is cleared. The cleared draft is not immediately saved, so a reload can restore the previous question. Also, `restoreState()` calls open/close methods that save state before restoration is complete; localStorage can temporarily contain default values.

## 2. Retrieval and cache flow

```mermaid
flowchart TD
    A[GameSearchTool.search] --> B[Plan search variants within one request deadline]
    B -->|Unresolved subject| X[Ask for clarification]
    B -->|Searchable| C[Retrieve and fuse per game and variant]
    C --> P[Expand compatible adjacent source-section context]
    P --> D[Validate metadata, identity, scope and freshness]
    D --> E[Optionally rerank and retain up to 12 diverse passages]
    E --> F[Groq assesses all requested facts and conditions]
    F --> G{Complete and source quotations valid?}
    G -- Yes --> H[Return structured cache result]
    F -->|Assessor error| U[Verification unavailable; stop]
    G -- No --> I[Initial WebSearchTool.search invocation]
    I --> J[Validate and deduplicate web results]
    J -->|Articles| R[Publish, check read-back, rerun retrieval]
    R --> K[Combine fresh evidence with compatible cached evidence]
    J -->|Temporary evidence| K
    K --> L[Apply the same evidence assessment]
    L -->|Complete or no correction possible| M[Render supported quotations or uncertainty]
    L -->|Missing fact; correction budget remains| T[One targeted search retaining original question]
    T --> I
    L -->|Assessor error| U
```

The search tool normalizes the game ID, discovers unmanaged local TXT files and opens Chroma with `all-MiniLM-L6-v2` embeddings. Existing collections keep their original distance geometry.

For managed records, vector retrieval and BM25 each select up to 30 candidates from a common active registry snapshot. SQLite generations invalidate cached postings as documents change. Reciprocal rank fusion deduplicates and retains up to 40 candidates. The optional CPU cross-encoder can reorder passages before selection. The assessor receives up to 12 passages and 12,000 text characters. Managed results keep their fused order on reranker failure. Legacy collections can expand compatible adjacent chunks.

Game, platform/mode, named subject, acquisition intent and explicit season checks remain before assessment. Blocked domains are excluded; known gaming and official sources are preferred, and other HTTP sources must identify the game. Local filenames are eligible. For time-sensitive requests, cached passages need recent retrieval under `CACHE_FRESHNESS_TTL_SECONDS` (default 3600), release/season evidence, and valid source dates within 90 days when known. Trusted sources can have unknown source dates during the TTL. Older seasons are excluded when a newer season exists among eligible passages. None of these checks establishes latest status by itself.

The assessor sees text, source, title and metadata. It identifies every requested fact and condition, marking each supported, missing or conflicting. Requirements must retain their requested subject; an ingredient's recipe cannot answer where the final item is crafted. Local validation rejects malformed structured output, empty requirements, unknown passage IDs and invented quotations. A narrow unresolved-subject snippet check can downgrade supported evidence to missing. Cache reuse requires a complete verdict, supported requirements and, for open-ended current/latest questions, evidence of current status. Dated historical questions do not need proof that their release remains the latest.

On insufficient cache support without an assessor error, the tool invokes an initial web search. That invocation can make several prepared search queries and bounded page fetches. One further round can target an explicit missing requirement while retaining the full original question; conflict or assessor error stops correction. Fresh results preserve headings and source section membership for indexing and assessment. IDs depend on source and source-local chunk position rather than other documents' order. Obsolete source chunks are deleted only after replacement upserts succeed. Older text from a refreshed source is excluded from the final evidence pool. Compatible evidence from other cached sources can fill missing facts.

At most one cache assessment and two post-search assessments occur under the default two-round budget. Empty or unchanged evidence skips assessment. Assessor errors stop further search and return verification unavailability. `search()` returns `RetrievalResult` and CrewAI's `_run()` retains a string context interface. See the [planner, trace and budget settings](SEARCH_RUNTIME.md#query-planning-and-recovery) for the optional single rewrite before retrieval.

## 3. Web search provider and extraction flow

```mermaid
flowchart TD
    A[Prepare wiki, guide, neutral freshness or item-unlock queries] --> B[Try Serper for current query]
    B --> C[Filter language, relevance and source; rank freshness hints]
    C --> D{Trusted Serper candidates?}
    D -- Yes --> J
    D -- No --> E[Try DuckDuckGo library]
    E -- Empty results or exception --> F[Scrape DuckDuckGo HTML]
    E --> G[Filter and accumulate results]
    F --> G
    G --> J{More prepared queries?}
    J -- Yes --> B
    J -- No --> K{Any accumulated results?}
    K -- No --> L[Try broader DuckDuckGo query]
    K -- Yes --> M[Rank pooled candidates; deduplicate; take up to 6]
    L --> M
    M --> N[Fetch page dates and article content]
    N --> O[Use extracted content or retain search snippet]
    O --> P[Return usable title, href, content dictionaries]
```

1. The planner classifies intent and constructs at most four prepared searches per round. Procedures emphasize tutorials, locations emphasize place names and strategies emphasize tactics. Compound questions can add focused searches. Freshness queries start with neutral terms and may use a requested or observed season to narrow discovery. A discovered season never establishes current status. A domain with repeated citations in the same game or a catalog entry can suggest one site search. For a single procedural question, an optional directory hint can supply an unambiguous same-origin article before general discovery. Every article goes through the same admission and evidence checks.
2. Serper is tried first for each prepared query. Without `SERPER_API_KEY`, it returns no results and DuckDuckGo is used. Serper requests up to ten US/English results with a ten-second request timeout.
3. DuckDuckGo uses `ddgs` if importable, otherwise `duckduckgo_search`. Empty provider results or exceptions trigger an HTML scraping fallback. A nonempty provider result list that is entirely removed by filtering does not itself trigger that HTML fallback.
4. Candidate filtering checks language, query-term overlap, and game/source relevance. Topic terms and direct topic titles receive higher scores than temporal words. Item questions prefer acquisition/reward evidence in snippets and titles, with trusted sources prioritized among equally qualified candidates. Boosting/leveling-service titles are excluded from item discovery in both web and cache validation. Explicit service questions bypass the item-discovery classification. Update/release hints improve ranking; missing year or latest keywords do not prevent page fetching. A broad page title is allowed when its content can answer the question.
5. Gaming and official publisher domains are preferred. Some other unblocked sources can contribute results if their text identifies the game. All prepared queries run before selecting pages: an apparently sufficient search snippet may lead to an inaccessible or unsuitable article. This increases provider work on cache misses but avoids stopping at the first plausible summary. If nothing accumulates, a broader English wiki/guide query runs.
6. All accumulated candidates are ranked together before URL deduplication and the fetch limit. Explicit platform/mode conflicts are rejected; fewer missing question parts improve rank. Duplicate URLs retain their strongest ranked snippet. Up to six candidates are fetched with a ten-second timeout per page.
7. Before removing scripts, BeautifulSoup reads publication/update dates from article metadata, JSON-LD, and article time elements. Article text is cleaned into complete heading-aware passages, ranked by named subject, coverage hints, and topic terms before applying a 12,000-character budget. This retains relevant sections that occur late in a page. Spaces between inline HTML elements preserve item names and unlock requirements. Extracted text replaces the search snippet when it exceeds 50 characters and passes the language heuristic; a compound-question snippet is also retained when it covers more question parts. Failed page fetches, including logged HTTP 403 responses, or unsuitable extraction retain a usable snippet with no invented source date.
8. Content must exceed 50 characters, pass language/source/scope checks, and contain question-topic evidence. New-item questions also require acquisition/reward evidence. Up to six fetched results are returned, prioritizing coverage hints; time-sensitive results prefer newer source dates. Search-level exceptions return an empty result list. Final passage acceptance still happens in `GameSearchTool`, using the same checks as cache reuse.

Accepted fresh sources remain eligible when cached under the same validation rules. Publication age and cache age apply to time-sensitive requests; stable questions can reuse undated legacy chunks. Source dates and season context do not independently establish which season is current.

## 4. Answer rendering and fallbacks

The API calls `search_answer()` and the CLI compatibility function `quick_search()` returns its text. `GameSearchTool.search()` provides the assessment. The renderer uses validated quotations and application-mapped citations, with no additional generative paraphrase.

The evidence assessor uses Groq model `qwen/qwen3.8-27b` with temperature 0, a maximum of 4,096 output tokens, a 35-second timeout and no SDK retries. Calls sharing a credential, model and runtime directory serialize across local workers. A sanitized cooldown record survives process restarts. The provider wait limit is one second. The quota applies across these workers and does not cover separate hosts.

Each assessment uses JSON-object mode directly, avoiding the observed strict-schema rejection and subsequent quota-consuming recovery attempt. A provider HTTP 429 with an explicit cooldown of at most 30 seconds permits one wait and retry with identical evidence; there are at most two provider attempts per assessment, each with a 35-second timeout. Other errors, longer waits, unknown delays and repeated rate limits are returned without further retries. Rate-limit and cooldown responses explain the limit and display the available retry timing.

Incomplete evidence produces a qualified partial answer when supported facts exist. Missing current/latest support receives an explicit qualifier. Provider, parsing or citation-validation failures produce an uncertainty response without exposing unchecked passages. No evidence also produces uncertainty. API request/response envelopes and conversation persistence remain compatible.

Search initialization failures become retrieval failures without a second search. Web transport outages and successful searches with no support produce distinct outcomes. A provider failure during assessment stops correction.

## 5. Conversation behavior on later requests

```mermaid
sequenceDiagram
    participant User
    participant Browser
    participant API
    participant SQLite
    participant Search as Retrieval + evidence rendering
    User->>Browser: Submit next question
    Browser->>API: POST /chat with saved conversation_id
    API->>SQLite: Check owner and game, read last topic and save original message
    API->>Search: Game and resolved query
    Search-->>API: Answer
    API->>SQLite: Save assistant message
    API-->>Browser: Answer + same conversation_id
    Browser-->>User: Display answer
```

Only a short entity grounded in the immediately preceding complete answer can resolve a clear reference. For example, “Where is it?” can become “Where is Silver Key?”. Failed, ambiguous and unsupported turns cannot supply a new subject. The raw transcript stays outside retrieval.

Changing games clears the active chat ID. The store also checks the original game before permitting an append. History and New chat provide explicit controls for restoring or starting conversations.

## 6. Other entry points

### HTTP API

| Route | Request/use | Result and persistence |
| --- | --- | --- |
| `POST /chat` | `game_name`, `message`, optional `conversation_id` | Retrieval + evidence rendering; saves user and assistant messages |
| `POST /ask` | `game_name`, `query` | Same `quick_search()` answer pipeline; returns `game`, `query`, `result`, `timestamp`; no conversation writes |
| `POST /conversations` | `game_name`, optional `title` | Creates a new conversation; request has no existing-ID field |
| `GET /conversations` | Optional `game_name` query parameter | Lists conversations by latest update; game filter is case insensitive |
| `GET /conversations/{id}` | Conversation ID | Returns metadata or HTTP 404 |
| `GET /conversations/{id}/messages` | Conversation ID | Returns messages in chronological order or HTTP 404 |
| `GET /health` | Health metadata | Static online/model/version response; does not probe dependencies |
| `GET /widget` | Embedded widget file | Looks for `src/rpgagents/static/game_slidebar.html`; that file is absent from the inspected working tree, so the route returns HTTP 404 |
| `GET /` | API root | Redirects to `/docs` |

FastAPI exposes its generated documentation at `/docs` and `/redoc`. CORS is configured with wildcard origins, methods, and headers, with credentials enabled. No authentication, user accounts, ownership checks, or request rate limiter is implemented in these endpoints.

### MCP client flow

An MCP client invokes the FastMCP server through the `rpgagents-mcp` entry point or `main.py mcp`; it does not send requests through FastAPI.

| MCP capability | Flow |
| --- | --- |
| `search_game_knowledge(game_name, query)` | Direct `GameSearchTool` retrieval and evidence assessment, no separate formatting call |
| `ask_game_question(game_name, query)` | `quick_search()` retrieval + evidence rendering |
| `list_cached_games()` | Reads `game_*` ChromaDB collection names |
| `list_game_conversations(game_name)` | Reads SQLite conversation metadata as JSON |
| `get_conversation_messages(conversation_id)` | Reads SQLite metadata/messages; unknown ID returns JSON error text |
| `resource://rpg-assistant/info` | Returns server metadata, cached game names, and configured ChromaDB path |

Neither MCP search tool writes conversation messages. The formatted MCP tool shares the answer pipeline with `/chat`, but not its persistence wrapper. The server loads environment configuration and initializes its conversation store during module loading.

### Interactive CLI and CrewAI flow

The `rpgagents` and `run_crew` scripts call `main.run()`:

```mermaid
flowchart LR
    A[Enter game and question in terminal] --> B[Validate inputs]
    B --> C[Rpgagents.crew kickoff]
    C --> D[Researcher with GameSearchTool]
    D --> E[Research task result]
    E --> F[Game expert receives research context]
    F --> G[Reporting task answer]
    G --> H[Print guide and write timestamped Markdown file]
```

This separate path uses two sequential CrewAI agents with the configured Groq LLM (`groq/qwen/qwen3.8-27b`, temperature 0.3). The researcher has `GameSearchTool`; the game expert has no search tool. Researcher and expert iteration limits are 15 and 5. Crew memory and CrewAI cache are disabled; ChromaDB retrieval caching still applies.

The guide is saved to `backend/rpgagents/output/guide_<game>_<timestamp>.md`. CLI failures print an error and return failure. Unlike the web path, this is an agent loop and can involve multiple LLM calls.

`train()` and `replay()` operate on the crew. The current `test()` function calls `quick_search()` for three sample questions. A separate `crew_search()` helper has rate-limit fallback to direct retrieval but has no callers in the inspected source; its docstring does not match actual command wiring. The `run_with_trigger` console entry points to a function that is absent from `main.py`.

### Background worker

`worker.py` defines a Celery task, `run_crew_task`, using Redis as broker and result backend. If invoked separately, it reports `PROGRESS`, runs the CrewAI pipeline, then returns game/query/result data; exceptions mark failure. The current HTTP API does not dispatch this task, and the sidebar has no job polling flow.

## 7. Runtime boundaries

- The intended local setup serves the static frontend on port 3000 and FastAPI on port 8000. `main.start_all()` launches both subprocesses and attempts to open the browser.
- The browser always targets localhost:8000, regardless of where its static files are hosted.
- `start_all()` prints configurable backend host/port values but launches `main.py api` without forwarding those values; that child uses the API defaults.
- SQLite has a source-relative default path. ChromaDB uses one repository-root default path across API, CLI, and MCP regardless of the working directory. A `CHROMA_DB_PATH` override should have the same value in each process to share a custom cache.
- Local TXT ingestion is optional; web search supplies documents when the cache has no usable answer.
- The main request path has no dependency on Redis or Celery.

## 8. Source map

| Stage | Source anchor |
| --- | --- |
| Sidebar submission and rendering | `frontend/script.js`: `handleFormSubmit`, `submitQuery`, `addResultItem`, `submitToBackend` |
| Browser persistence | `frontend/script.js`: `saveState`, `restoreState` |
| HTTP request models and handlers | `backend/rpgagents/src/rpgagents/api.py`: `ChatRequest`, `chat`, `ask_question` |
| Retrieval and evidence rendering | `backend/rpgagents/src/rpgagents/main.py`: `quick_search`, `rag_then_format`, `direct_search` |
| Cache validation, local ingestion, indexing | `backend/rpgagents/src/rpgagents/tools/game_search_tool.py`: `search`, `_candidate_passages`, `_run`, `_get_collection`, `_ingest_local_files`, `index_documents` |
| Shared ChromaDB path | `backend/rpgagents/src/rpgagents/chroma_path.py`: `get_chroma_db_path` |
| Search providers and page extraction | `backend/rpgagents/src/rpgagents/tools/web_search_tool.py`: `search`, `_search_with_serper`, `_search_with_duckduckgo`, `_extract_wiki_content` |
| Conversation database | `backend/rpgagents/src/rpgagents/conversation_store.py`: `ConversationStore` |
| MCP tools | `backend/rpgagents/src/rpgagents/mcp_server.py` |
| Crew agents and tasks | `backend/rpgagents/src/rpgagents/crew.py`, `config/agents.yaml`, `config/tasks.yaml` |
| Optional worker | `backend/rpgagents/src/rpgagents/worker.py` |
| Console entry points | `pyproject.toml`: `[project.scripts]` |

Verification scope: routes, function calls, fallback branches, source paths and entry points were checked against current files. The retrieval integration was exercised by 82 offline tests, 12 real-provider controls and the frozen 72-request benchmark in isolated databases. See RETRIEVAL_ACCURACY_RESULTS_2026-10-08.md for results and provider limitations. Browser behavior remains a source-level trace.
