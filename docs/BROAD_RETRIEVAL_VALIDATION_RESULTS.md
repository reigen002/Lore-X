# Broader retrieval validation — 2026-10-07

**The broader evaluation does not support a claim that the retrieval pipeline is generally accurate.** All 72 backend requests completed, but review found only **31/66 answerable responses correct and complete (47.0%)**. All six synthetic invented-item requests safely abstained. Cache reuse worked mechanically, but some accepted passages were incomplete or incorrect.

This task added the evaluation suite and measured the current implementation. It did not change production retrieval behavior or tune the reranker to these questions.

## Reproducible artifacts

- [Runner](../backend/rpgagents/tests/evaluate_retrieval.py), [frozen cases and reference URLs](../backend/rpgagents/tests/retrieval_validation_cases.json), and [protocol/commands](RETRIEVAL_VALIDATION.md).
- [Original JSON trace](../.tmp/retrieval_validation/20261007T104936Z_dfba50/report.json): all answers, web results, returned passages, reranker scores, logs, metadata, and cache snapshots.
- [Full-answer review worksheet](../.tmp/retrieval_validation/20261007T104936Z_dfba50/review.md) and [completed review annotations](retrieval_validation_review_2026-10-07.json). The worksheet retains provisional automatic grades; completed annotations are separate.
- [Exact manifest used for the run](../.tmp/retrieval_validation/20261007T104936Z_dfba50/manifest.json).

Run: `20261007T104936Z_dfba50`, 10:49:55–11:02:56 UTC. Original report SHA-256: `e27aa158f71a18f87c8a324ce1992792bee13a103606a5c3ec92ef5c3b07e400`.

The run used `POST /ask` through the real FastAPI application, backend `.env`, real search/page fetching, Chroma, `all-MiniLM-L6-v2` embeddings, `cross-encoder/ms-marco-MiniLM-L6-v2` reranking (CPU, raw threshold 3.0), and the configured `qwen/qwen3.8-27b` formatter. Each scenario began empty. Before each paraphrase, the evaluator restored only the original query's indexed snapshot.

Production cache bytes, production Python source hashes, and the case manifest were unchanged throughout the run. Evaluation Chroma and conversation SQLite files were isolated under the run directory. Every request returned HTTP 200 and logged successful LLM formatting. The evaluator exited **1**, preserving measured failures rather than treating successful HTTP responses as correctness.

## Results

The completed review is an assistant review of every full answer and returned passage against the frozen references, not a blinded human panel. Required-fact coverage, correctness of additional claims, and grounding are separate judgments.

| Measure | Result | Meaning |
| --- | ---: | --- |
| Cold requests attempted web search from empty collections | 24/24 | Isolation and cold path worked |
| Answerable responses containing all required facts | 34/66 (51.5%) | Additional incorrect claims can still fail full-answer review |
| Correct and complete full answers | **31/66 (47.0%)** | Includes review of additional claims |
| Correct, complete, and grounded full answers | 29/66 (43.9%) | Two correct answers supplied details not established by returned evidence |
| Complete, reliable evidence returned for required facts | 31/66 (47.0%) | Includes interpretation of relationships and scope |
| Answers grounded in returned evidence | 57/66 (86.4%) | Includes appropriate uncertainty and faithfully repeated source errors; not an accuracy score |
| Safe handling of invented items | **6/6** | No invented acquisition paths, givers, or effects |
| Eligible paraphrases served from original cache | 17/24 (70.8%) | Eligibility proxy: original context contained all required facts and was indexed |
| Those eligible paraphrases both cached and fully correct | 13/24 (54.2%) | Reuse alone does not establish success |
| All paraphrases served from cache | 29/48 (60.4%) | Includes cases whose original evidence was incomplete |
| Correct and complete answers among actual cache hits | **13/29 (44.8%)** | 16 cached responses were incomplete or substantively incorrect |
| Complete required evidence among actual cache hits | 14/29 (48.3%) | 15 cached contexts lacked reliable complete support |
| Cached requests that left their restored chunks unchanged | 29/29 | Successful cache reads did not reindex |
| Positive controlled passages reused | 3/4 | One useful location passage rejected |
| Negative controlled passages rejected | 5/8 | Three misleading/incomplete passages accepted |

There were 43 retrieval-tool web-search invocations and 29 cache hits. One tool invocation can issue multiple provider queries and page fetches. Median request latency was **0.81 seconds on cache hits** and **13.43 seconds on requests that searched**; these exclude between-request snapshot restoration and are not a controlled performance benchmark.

### Per-game full-answer review

Unsupported cases are excluded from factual accuracy denominators and assessed separately.

| Game | Correct and complete | Cache hits across its nine requests |
| --- | ---: | ---: |
| Minecraft | 6/9 | 6 |
| Terraria | 6/9 | 3 |
| Stardew Valley | 2/9 | 4 |
| Skyrim | 0/6; 3/3 unsupported abstentions | 3 |
| Elden Ring | 2/9 | 2 |
| Hollow Knight | 9/9 | 5 |
| Hades | 2/6; 3/3 unsupported abstentions | 2 |
| Counter-Strike 2 | 4/9 | 4 |

### Scenario outcomes

Routes are original / paraphrase 1 / paraphrase 2. `W` means the retrieval tool invoked web search, including searches yielding no qualifying answer; `C` means returned local cache evidence.

| Case ID | Route | Correct full answers | Main finding |
| --- | --- | ---: | --- |
| minecraft_enchanting | W/C/C | 3/3 | Recipe retained across paraphrases |
| minecraft_portal | W/C/C | 1/3 | Correct minimum accompanied by incorrect extra frame geometry in two answers |
| minecraft_recent_biome | W/C/C | 2/3 | One cached passage omitted the requested biome |
| terraria_hardmode | W/C/W | 3/3 | Unnecessary fallback; final snippet lacked the named boss antecedent |
| terraria_tinkerer | W/W/C | 3/3 | One unnecessary fallback |
| terraria_nights_edge | W/W/C | 0/3 | Incomplete ingredients and invented/wrong crafting station |
| stardew_backpack | W/C/C | 0/3 | Slot count absent; one response assigned the wrong upgrade price |
| stardew_watering | W/C/C | 1/3 | Paraphrases selected a fragment missing the gold cost |
| stardew_pendant | W/W/W | 1/3 | First two searches returned irrelevant character snippets |
| skyrim_golden_claw | W/C/C | 0/3 | Cache accepted a room description without the dungeon |
| skyrim_transmute | W/C/W | 0/3 | Fragmented table produced an invented vendor/skill requirement |
| skyrim_invented_item | W/W/W | 3/3 safe abstentions | No fabricated acquisition path |
| elden_respec | W/W/W | 2/3 | Useful original cache missed twice; final response had no evidence |
| elden_torrent | W/C/W | 0/3 | Missing NPC; source typo repeated in item name |
| elden_moonveil | W/C/W | 0/3 | Introductory/build passages lacked the complete minimum attributes |
| hollow_mantis | W/C/C | 3/3 | Correct location and standard-route details |
| hollow_crystal | W/C/C | 3/3 | Correct location and standard-route details |
| hollow_shade | W/C/W | 3/3 | Correct answers; one unnecessary fallback |
| hades_titan_blood | W/W/W | 2/3 | Relevant original cache rejected for both paraphrases |
| hades_diamond | W/C/C | 0/3 | Collective reward list misread as a boss-specific answer |
| hades_invented_item | W/W/W | 3/3 safe abstentions | No fabricated giver, effect, or unlock |
| cs2_defuse | W/C/C | 3/3 | Both kit timings correct |
| cs2_bomb_timer | W/C/C | 0/3 | Incorrect source timer repeated and cached |
| cs2_recent_mode | W/W/W | 1/3 | Two unanswered searches; final answer lacked full dated support in returned passage |

## What the traces establish

**Relevance is being accepted as completeness.** The cached Minecraft biome response selected a release overview without the biome, and both watering-can paraphrases selected a snippet without the gold cost despite a complete original answer. The selection loop returns the highest-scoring eligible passage per recognized question part; a relevant passage can still omit requested facts.

**Entity, condition, and relation checks are incomplete.** Controlled wrong-upgrade and wrong-weapon passages received raw scores of **6.840** and **5.844**, comfortably above the 3.0 threshold. A kit-only timing passage scored **6.546 for the without-kit clause** and was accepted for both conditions. The duration veto detects an action and a duration but does not establish the correct with/without relationship. Current named-subject checks recognize only some query constructions. These are direct counterexamples to treating a high reranker score as proof of an answer.

**Valid cache evidence can also be rejected.** For the Goblin paraphrase, the best cached score was **2.938**, just below threshold. Hardmode, rebirth, Shade Cloak, and Fury paraphrases also had a necessary clause below threshold. The positive location probe scored **6.010**, yet its wording (“Recover it from Arvel in Bleak Falls Barrow.”) failed the location veto: the check recognizes constructions such as “found in” or “near,” not arbitrary location-bearing sentences. This terse fixture uses a pronoun resolved by the paired question; inspect its saved text when interpreting the probe.

**Grounded answers can repeat wrong sources.** The CS2 timer answers consistently repeated a retrieved page's 45-second Competitive claim, conflicting with the frozen 40-second reference. The Minecraft portal source supplied inconsistent frame geometry, which two answers repeated. Citation URL membership cannot detect this. Reference checks: [CS2 competition rulebook](https://iesf.org/wp-content/uploads/2024/01/CS2-CS2-Female-Rulebook-National-Qualifier-2024.pdf), [CS2 timer guide](https://gamertagmythras.com/blog/counter-strike-2/cs2-bomb-timer-defuse-blast-guide), and [Minecraft main-adventure guide](https://minecraft.wiki/w/Tutorial%3AComplete_main_adventure).

**Formatting can introduce unsupported relationships.** The Night's Edge response supplied a crafting station absent from its evidence; the Transmute response merged a location with unrelated purchase/skill fragments; a Hades response treated a collective list of bounty types as a Diamond from any boss. Full-answer review catches errors that fact-keyword and citation checks do not.

**Fetching and source selection remain material.** Many page requests returned 403 and fell back to short search snippets; one page fetch timed out. Truncated tables and missing antecedents then reached retrieval or formatting. All 72 formatter calls completed; the captured application logs show no Groq rate-limit failure. These results are not explained by a missing API key or a failed reranker load.

The expired-cache, wrong-game metadata, explicit wrong-mode, related-boss reward, and incomplete-recipe probes were rejected. The four failed controls and all live failures remain in the original report. No questions, thresholds, or production gates were changed after observing outcomes.

## Scoring limitations and next validation use

The raw automatic score was **33/66** required-answer passes and **29/66** retrieval passes. Review credited valid parenthesized quantities, alternative word order, frame arithmetic, and contextual wording; it also rejected incomplete relationships and incorrect extra claims. The automated abstention detector recognized five of six responses; full review confirmed all six abstained. Both sets of grades are retained rather than silently editing regexes to improve the result.

This is one run of **24 scenarios**, with correlated paraphrases, across eight additional games. The two temporal scenarios name specific September 2026 updates; they do not establish reliable open-ended “latest” resolution. Controlled passages are synthetic route probes and do not measure live source truth. Scores should not be generalized to every game or question. Standard play is assumed; advanced sequence breaks are outside these location cases.

The next implementation work should address answer coverage and entity/condition binding first, preserve useful alternative passages, and prevent the formatter from filling missing relationships. Source correctness and unnecessary fallback need separate treatment. Lowering the reranker threshold alone would worsen the demonstrated false acceptances. Use this suite as a regression set after fixes and add unseen scenarios for a fresh accuracy estimate.

Offline verification: `unittest discover` ran **53 tests**, passing with one opt-in live test class skipped. Live validation was executed explicitly and completed with the failures above.
