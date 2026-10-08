# Live backend cache reuse results

**Latest verification: all three game pairs passed on 2026-10-07.** Each first
request used web search from an empty collection; every paraphrase reused cached
evidence with zero web-search calls. See [implementation verification](#implementation-verification-2026-10-07).

## Baseline

Baseline run: 2026-10-06, 16:52–16:53 UTC. Three games, two `/ask` requests per game.

**One of three cases passed all factual and routing checks.** All first requests
used web search. Two of three paraphrases reused Chroma without web search, but
one of those cache hits returned an incomplete answer.

## Method and reproducibility

```powershell
.venv/Scripts/python.exe backend/rpgagents/tests/test_live_cache_reuse.py --live
```

The [suite](../backend/rpgagents/tests/test_live_cache_reuse.py) loads
`backend/rpgagents/.env`, uses the configured shared Chroma path, and calls the
real FastAPI `/ask` route through `TestClient`. Search, embedding, reranking,
indexing, and Groq formatting all run normally. Wrappers only record calls and
outputs; no search results, model scores, or answers are mocked.

Only these target collections are cleared before the requests:

- `game_gta_vice_city`
- `game_valorant`
- `game_red_dead_redemption_2`

Each had zero chunks at the start of this run. Other collections' document IDs,
text, and metadata were unchanged. The tested collections retain the indexed
evidence after the run. Normal unittest discovery skips this live suite.

Full answers, context, indexed chunks from the first request, scores, logs,
individual checks, and timings: [JSON report](../.tmp/multi_game_cache_reuse.json).

## Results

| Game | First web calls | Paraphrase web calls | Paraphrase cache hit | Chunks: empty → first → paraphrase | Factual outcome |
|---|---:|---:|---|---|---|
| GTA Vice City | 1 | 0 | Yes | 0 → 6 → 6 | Both answers correctly gave ASPIRINE |
| Valorant | 1 | 0 | Yes | 0 → 3 → 3 | Both gave 7 seconds but omitted the requested halfway timing |
| Red Dead Redemption 2 | 1 | 1 | No | 0 → 5 → 11 | Neither answer provided the requested location |

“Web calls” counts invocations of `WebSearchTool.search`, not individual HTTP
requests made inside it. All six responses were HTTP 200 and used Groq
formatting; no formatter fallback or API rate-limit failure was observed.

| Game | First request | Paraphrase |
|---|---:|---:|
| GTA Vice City | 33.19 s | 3.08 s |
| Valorant | 4.31 s | 0.61 s |
| Red Dead Redemption 2 | 6.06 s | 9.11 s |

Times include model initialization when it occurs, so this is not a controlled
latency benchmark. The execution order was Vice City, RDR2, then Valorant.

## Questions and answer checks

### GTA Vice City

First: “What is the PC cheat code for full health?”

Paraphrase: “Which cheat restores all my health in the PC version?”

Both contexts and both answers included `ASPIRINE`, consistent with the
[independent cheat reference](https://www.gtabase.com/gta-vice-city/gta-vice-city-cheats-pc-definitive-edition).
The second answer cited the cached PC cheat page. No chunks changed on reuse.

The retrieval set still mixed platforms: it accepted PS2 and Nintendo Switch
cheat pages alongside the PC page. Their reranker scores were 3.776 and 3.585,
above the PC source's 3.489. The formatter selected the correct PC code in this
run. Passing the core-fact check does not establish that every retrieved passage
was appropriate for the requested platform.

### Valorant

First: “How many seconds does it take to fully defuse the Spike, and when is the halfway checkpoint?”

Paraphrase: “What is the total Spike defusal time and how long until half the defuse is saved?”

Expected: seven seconds total and a saved checkpoint after 3.5 seconds,
confirmed by the [timing reference](https://www.gamerevolution.com/guides/655332-valorant-how-long-take-defuse-spike).

The first search indexed three snippets. Page fetches returned HTTP 403, so
search snippets supplied the evidence. The Spike snippet mentioned seven
seconds but did not include 3.5 seconds. The other two results concerned Spike
Rush and a match result.

The paraphrase accepted the Spike passage at **4.090**, rejecting the unrelated
passages at **−0.157** and **−1.599**. Cache routing worked, but the accepted
passage covered only part of the question. Both answers explicitly said the
halfway timing was unavailable. The suite correctly failed four checks: that
fact was missing from both contexts and both answers.

### Red Dead Redemption 2

First: “Where can I find the wild white Arabian horse in story mode?”

Paraphrase: “In the single-player campaign, where does the white Arabian spawn in the wild?”

Expected: the white Arabian near Lake Isabella in story mode, confirmed by the
[horse reference](https://www.gtabase.com/red-dead-redemption-2/horses/white-arabian-horse).

The first search indexed five chunks, including an IGN passage with Lake
Isabella and Grizzlies West. However, the context sent to Groq contained only
the page introduction and a different snippet about the horse's sex. The
300-character snippet selection selected early query-term mentions, excluding
the location later in the source. The formatter correctly declined to invent
the missing location.

On the paraphrase, the cached IGN passage containing the answer was among the
reranked candidates, but scored **0.252**, below the **3.0** acceptance cutoff.
The highest score, **2.672**, belonged to the non-answering snippet about the
horse spawning as a mare. No candidate passed, so another web search ran.
Its returned context again omitted the location, and the collection grew to
11 chunks. Growth alone does not establish that all additional chunks were
duplicates.

Six checks failed: cache reuse, unchanged chunks, and the location in both
contexts and both answers. This is a reproducible case to use when evaluating
snippet selection and reranker calibration. Lowering the threshold alone
would also admit the higher-scoring passage that does not answer the question.

## Interpretation

The reranker improves reuse but does not guarantee complete, correctly scoped
evidence. This run exposed three distinct gaps: platform matching, coverage of
all parts of a question, and preservation/ranking of answer-bearing passages.
The test's regex checks verify selected known facts and citation grounding;
the qualitative observations above come from reviewing the saved passages and
answers. They are not a comprehensive semantic correctness metric.

The live command exited with failure: **3 cases, 10 failed subchecks across 2
cases**. The existing backend suite separately ran **28 tests successfully**;
the new live class was skipped during that offline run. `git diff --check`
also passed. Production retrieval behavior was not modified during this testing
task.

## Controlled diagnosis replay

The saved passages were replayed through the existing local model, with no web
search, Groq calls, or Chroma writes. The reranker reproduced every captured
RDR2 candidate score exactly. Historical baseline probe: `.tmp/diagnose_cache_evidence.py`
(uses the old snippet helper, removed by the implementation below);
results: [cache_evidence_diagnosis.json](../.tmp/cache_evidence_diagnosis.json).

| Controlled input change | Score for the passage containing Lake Isabella |
|---|---:|
| Saved paraphrase and original passage | 0.252 |
| Original question, same passage | 4.096 |
| Same paraphrase, navigation removed while keeping the topic heading and article prose | 3.183 |
| Same paraphrase, only the location sentence retained | −10.433 |

These isolate sensitivity to wording and navigation clutter. The baseline input
was 259 tokens, below the model's 512-token limit: model-input truncation did
not explain this miss. The isolated location sentence refers to “this special
horse,” so it loses the named subject; extracting a bare answer sentence is not
necessarily sufficient either.

Replaying the actual snippet helper confirmed a separate loss of information:
Lake Isabella appears at character offset 1365 in the fetched document and 683
in the cached answer-bearing chunk. The baseline 300-character window omits it
in both cases. Thus accepting the existing chunk alone would still omit the
location from the model's context.

For Valorant, none of the stored chunks contained the halfway timing, yet the
partial-answer passage scored 4.090 and was accepted. This confirms that the
baseline relevance gate did not establish coverage of every requested fact.

These are diagnostics of the captured cases, not validation of a fix or a
general model benchmark. The next evaluation should preserve named subjects
and answer-bearing paragraphs, check coverage of compound questions, and
calibrate acceptance across paraphrases and misleading near-matches.

## Implementation verification: 2026-10-07

Final run: **08:24:39–08:26:41 UTC**, using the same six questions and real
`/ask` backend path. All **3 cases passed**, exit code 0. Full evidence:
[multi_game_cache_reuse_completed.json](../.tmp/multi_game_cache_reuse_completed.json).

| Game | Verified fact in both contexts and answers | First request | Paraphrase | Chunks after first → second |
|---|---|---|---|---:|
| GTA Vice City | PC full-health code `ASPIRINE` | Web, 49.54 s | Cache, 2.95 s; 0 web calls | 81 → 81 |
| Valorant | Full defuse 7 seconds; halfway checkpoint 3.5 seconds | Web, 32.56 s | Cache, 4.60 s; 0 web calls | 37 → 37 |
| Red Dead Redemption 2 | White Arabian at Lake Isabella in story mode | Web, 29.55 s | Cache, 1.83 s; 0 web calls | 24 → 24 |

All six requests returned HTTP 200 and used Groq formatting. Citations were
present in their retrieved contexts. Only the three named collections were reset;
fingerprints confirmed unrelated collections were unchanged. The three collections
remain populated with the new evidence. Times include model initialization,
provider/fetch latency, and formatting; these are observations, not a benchmark.

### Changes

- Complete heading-aware passages are now both scored and returned. The old
  300-character excerpt step no longer discards the accepted answer sentence.
  Indexing also respects passage windows; article extraction ranks relevant
  windows before applying its 12,000-character budget.
- Cache and fresh responses share passage selection. Explicit compound questions
  require coverage of every part. Duration/checkpoint/location checks reject
  obvious partial answers, including a planting timer used as a defuse timer or
  saved checkpoint progress used as total duration.
- Explicit platform/mode mismatches and recognized named-subject mismatches are
  rejected before selection. PC questions reject console-button sequences even
  when the platform label is missing.
- Web search pools all bounded prepared queries before fetching up to six pages.
  Compound questions add focused follow-up searches carrying their subject.
  Apparent snippet coverage no longer stops search before page fetches reveal
  inaccessible or unsuitable content. Missing final evidence is explicitly
  reported to the formatter.
- Per-part reranking preserves the full original question as context. The model,
  raw-score threshold **3.0**, and freshness safeguards remain unchanged; no extra
  Groq call or dependency was added.

### Further failures found during implementation

Intermediate live runs are retained in `.tmp/multi_game_cache_reuse_after.json`,
`.tmp/multi_game_cache_reuse_fixed.json`, `.tmp/multi_game_cache_reuse_final.json`,
and `.tmp/multi_game_cache_reuse_verified.json`. Despite their filenames, these
are intermediate failing runs. They exposed late article-section loss, premature
search termination, unrelated timer acceptance, and context loss when splitting
compound questions.

A controlled Valorant replay measured the same complete passage at **1.469**
for the isolated "total Spike defusal time" clause, **4.249** for the whole
paraphrase, and **3.341** with the whole paraphrase plus the focused clause.
This justified preserving context instead of lowering the acceptance threshold.
The replay also retained unrelated timing passages for comparison:
[compound_reranking_probe.json](../.tmp/compound_reranking_probe.json).
This is a captured-case calibration, not a general model benchmark.

The suite's White Arabian fact matcher now also recognizes the synonymous
"White Wild Arabian" wording used by some guides. The questions and required
location/timing/code facts were not changed. The final run used "White Arabian"
in both answers and contexts.

### Regression coverage and limits

The backend offline suite completed **45 tests, with one opt-in live class
skipped**, exit code 0. Seventeen new regressions cover passage preservation,
compound coverage, explicit platform/mode conflicts, named subjects, continued
web searching, unrelated timers, and compound-query context. Existing reranking
and time-sensitive Rocket League checks continue to pass. `git diff --check`
also passed.

Coverage and subject recognition are deliberately conservative heuristics for
recognized constructions, not general entailment or universal correctness
guarantees. Web results and model scores can vary; the three game pairs verify
these specific facts. Cache misses now do more provider work and can index more
passages. Cache hits still make no web-search calls. Existing source/position
chunk IDs are unchanged, so this change does not solve every possible duplication
case across repeated web refreshes.
