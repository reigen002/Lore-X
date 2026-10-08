# Lore-X: reliable evidence, player memory, and bounded assistance

Status: approved direction, with retrieval accuracy implemented first. The user's request on 2026-10-07 authorizes documenting this approach and starting with the retrieval accuracy task. Player memory and agent decisions below are the next stages, not features already delivered.

## Product purpose

Help a player decide what to do next using trustworthy game evidence, their actual progress, and their spoiler preferences. Success requires a useful experience as well as factual accuracy. A fast cache and a conversational interface alone do not establish a reason to choose Lore-X over search.

The first product experiment should focus on one game and spoiler-controlled guidance. Compare time to a correct next action, unwanted spoilers, repeated explanations, and voluntary repeat usage with players' usual search/wiki workflow. Broader game support follows evidence that this experience is useful.

## Three stages

| Stage | Responsibility | Status in this task |
| --- | --- | --- |
| Reliable evidence | Retrieve, assess coverage, bind facts to their sources, and decline unsupported answers | Implement now |
| Context-aware retrieval | Use explicit player progress, inventory, platform/version, preferences, and relevant conversation context | Document contract; implement next |
| Bounded agent decisions | Choose between clarifying, retrieving, and suggesting a next step; replan after player confirmation | Document contract; implement after memory validation |

The current `/chat` endpoint stores messages but sends only the current game and message to retrieval. Storing history is not yet contextual reasoning. The new direction preserves retrieval as the evidence source and adds explicit state and bounded decisions incrementally.

```mermaid
flowchart TD
    Q[Player message] --> S[Known player state and relevant history]
    S --> D{Next decision}
    D -->|Missing essential player fact| C[Ask one clarification]
    D -->|Evidence needed| R[Retrieve cached passages]
    R --> V[Check requested facts, identity, conditions, scope and support]
    V -->|Incomplete or conflicting| W[Bounded web search and extraction]
    W --> V2[Apply the same evidence assessment]
    V -->|Complete| A[Answer from supported evidence]
    V2 -->|Complete or useful partial support| A
    V2 -->|Insufficient support| U[Explain uncertainty]
    A --> P[Player confirms progress or corrects state]
    P --> S
```

## Architectural choices

| Approach | Tradeoff |
| --- | --- |
| Keep adding query-specific regex rules | Cheap locally, but already misses arbitrary compound questions and entity relationships |
| Evidence assessment followed by explicit memory and bounded decisions | Recommended: independently testable stages, source traceability, limited provider calls |
| General autonomous agent now | More tool calls and harder failure attribution before the evidence and state foundations are reliable |

Use the existing FastAPI, Chroma, SQLite, local models, and Groq dependencies. No new agent framework or second vector database is needed.

## Stage 1: retrieval accuracy

The baseline eight-game run produced 31/66 correct and complete answerable responses and 13/29 correct cached answers. These are development/regression data, not a held-out proof of future performance. See [the baseline report](BROAD_RETRIEVAL_VALIDATION_RESULTS.md).

### Evidence contract

Return a structured retrieval result internally while retaining the existing string interface for CrewAI tools. A result records its route, bounded source passages, the assessment, supported source quotations, and missing or conflicting requirements. The API renders that result without a second unconstrained paraphrasing pass.

The assessor decomposes the full question into atomic requirements and checks them jointly against the passages. It must distinguish the requested item from alternatives, required quantities from unrelated numbers, and conditions such as with/without a kit. A quote naming an item only to deny applicability is not support. Missing table headers, unresolved pronouns, truncated lists, contradictory sources, and insufficient version/date context must be treated conservatively.

The assessor uses Groq structured output with the existing model. Every supported requirement must cite a supplied passage ID and a quotation present in that passage. Local validation rejects malformed responses, unknown passage IDs, invented quotes, empty requirements, and inconsistent completeness claims. Schema compliance and exact quotation checks establish structure and provenance, not source truth or infallible semantic judgment. Real-provider controls and reviewed answers must measure those remaining risks.

For this first implementation, the final answer consists of the assessed source quotations and programmatically attached citations, with explicit missing-information or freshness qualifiers. This intentionally favors faithful evidence over fluent additional claims. Later contextual synthesis must retain claim-to-source validation before it can replace this conservative renderer.

### Retrieval and web behavior

1. Apply game, explicit scope, and freshness metadata checks before assessing candidates.
2. Use embeddings and the cross-encoder to find and order a bounded pool of complementary passages. A raw relevance score is not an answerability probability. Avoid rejecting a correct paraphrase solely for falling below the old score cutoff.
3. Assess the entire candidate pool. A complete cache assessment returns without search. An incomplete cache assessment triggers one bounded web-search invocation; useful compatible cached evidence may be retained for the final assessment.
4. Extract complete paragraphs, lists, and labeled table rows. Preserve headings and do not truncate away a fact after ranking it. Record whether a source is a full page or a fallback search snippet.
5. Prefer discoverable game documentation and maintained wikis while preserving source diversity. Do not hardcode benchmark answers or infer correctness solely from a domain.
6. Apply the same assessment to web results. Return a qualified partial answer or abstention when support remains insufficient. Provider or parsing failures fail closed instead of returning unchecked prose as an answer.

There is at most one cache assessment and one post-search assessment per request. Cached answerability remains query-specific; no global `verified=true` flag makes a passage universally safe. Search and model calls remain observable in evaluation traces. Source refresh should replace obsolete chunks for that source, and IDs must be stable across input ordering.

### Freshness

Keep the existing configurable retrieval TTL and source-age checks. Retain source dates, season, game, and content kind with chunks. Fetching a page today does not prove its content describes the current release. The assessment must distinguish a dated/versioned historical question from an open-ended latest-status request. When current status is unestablished, say so explicitly and do not present an older item as current.

### Acceptance targets

| Measure | Target to establish on unseen topics |
| --- | ---: |
| Correct, complete answers on answerable questions | 85–90% |
| Correct, complete answers among actual cache hits | At least 90% |
| Correct answers reused when fresh sufficient evidence already exists | 80–90% |

These are goals, not promises from the design. Abstention on an answerable question remains an accuracy miss. Report source faithfulness separately from factual correctness. Keep paraphrases of a topic together when separating development and evaluation sets, and report uncertainty over independent topics rather than treating paraphrases as independent samples.

## Stage 2: explicit player memory

Store state per conversation and game/save identity in the existing SQLite store, never in shared per-game Chroma collections. Suggested fields are game/version/platform, current area or chapter, player-confirmed completed objectives and owned items, current goal, spoiler preference, and recent unsuccessful attempts. Unknown values stay unknown.

Each state fact needs provenance: player statement or supported integration, message/reference ID, and update time. Record tentative interpretations separately and clarify when they affect advice. A question about acquiring an item does not establish ownership. An assistant's instruction does not establish completion. Corrections supersede earlier state explicitly; changing games or saves must not leak old progress into a new run.

Use recent relevant user messages to resolve follow-ups, with explicit limits on history length. Treat previous assistant answers as potentially fallible rather than verified facts. Give users a way to inspect, correct, and clear state. Initially rely on player confirmations; automatic observation requires a separately designed game/save/screenshot integration.

Spoiler preference controls what may be disclosed: hint first, progressively more detail only on request, and respect the player's declared progress boundary. A prompt alone is not a guaranteed spoiler boundary; evaluate actual outputs against reviewed spoiler cases before promising this feature.

## Stage 3: bounded decisions

Allow only three actions initially: request essential clarification, retrieve supporting game evidence, or provide the next supported step. Cap retrieval attempts and stop with uncertainty when evidence is insufficient. No automatic gameplay actions, purchases, file modifications, or open-ended tool loops are part of this design.

Example: a player wants an item but has not reached its region. Retrieve prerequisites, compare them with known progress, ask about one missing prerequisite if needed, suggest an achievable spoiler-appropriate step, then wait for player confirmation before updating progress.

Test state transitions independently of retrieval. Include corrections, ambiguous completion messages, new saves, changes of game, spoiler boundaries, unavailable tools, and contradictory sources. Evaluate whether guidance is useful with real players before widening autonomy.

## Delivery sequence and limitations

Implement evidence assessment and preservation first, then rerun the frozen regression suite in isolated caches. Preserve the original report and record changes in provider calls and latency. A later independently chosen topic set is needed to substantiate the accuracy targets. Source errors, inaccessible pages, correlated model mistakes, and ambiguous user state remain risks to measure.

Only after this foundation is measured should player memory and agent decisions be connected. The current task deliberately does not add speculative automatic game observation or silently infer player progress.

Implementation details: [retrieval accuracy plan](superpowers/plans/2026-10-07-retrieval-accuracy.md). Groq documents schema-constrained responses for the currently configured model in its [structured-output reference](https://console.groq.com/docs/structured-outputs); schema validity does not guarantee a correct evidence judgment.
