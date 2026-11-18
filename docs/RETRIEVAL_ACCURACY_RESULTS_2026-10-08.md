# Retrieval accuracy implementation and validation — 2026-10-08

The evidence-assessment stage is implemented, but this run does **not** establish improved overall answer accuracy or the 80–90% target. Reviewed accuracy is **29/66 (43.9%)**, versus the earlier **31/66 (47.0%)**. Provider rate limits dominate the run; remaining evidence and source-context misses are also visible.

## Implemented behavior

- Cache reuse requires a structured assessment of every requested fact and condition, after metadata validation and local ranking. Raw relevance scores no longer certify a complete answer.
- The same contract assesses cached and fresh evidence. Exact quotation validation rejects unknown citations, fabricated quotations, malformed output and incomplete support.
- The HTTP API renders validated source quotations with mapped citations, without a second generative formatting pass. Failures return uncertainty; partial support is qualified.
- A diverse pool retains up to 12 passages from up to 30 cached candidates. One incomplete-cache assessment can trigger one bounded web-search invocation and one final assessment.
- Extraction retains headings, short facts, lists, infobox fields and labeled tables, including spans. Up to six fetched sources remain available; metadata distinguishes pages and snippets.
- Stable source-local IDs prevent order-dependent duplication. Source refresh removes obsolete chunks only after successful replacement upsert, and excludes replaced text from final assessment.
- Dated historical questions do not need proof that their release is still the latest. Explicit current/latest questions keep that requirement.

The [assistant direction](CONTEXT_AWARE_ASSISTANT.md) documents player memory and bounded decisions as later stages. This implementation completes its evidence stage first.

## Verification and artifacts

The offline suite ran **82 tests**, with one opt-in live-suite skip and no failures. New routing and extraction checks were observed failing before integration, including the dated-versus-latest regression. The suite covers citation parsing, incomplete support, source replacement, metadata scope, web extraction and source-bound answers.

The standalone real-provider controls passed **12/12**: four positive cache reuses and eight negative rejections. All nine applicable Groq assessments completed without provider errors; three negative cases were rejected before model assessment by metadata/scope checks. This is the useful semantic-control result. The subsequent broad run also reports 12/12 routing passes, but two negatives failed closed on `RateLimitError`, so those two are not evidence of semantic discrimination.

- [Standalone controlled trace](../.tmp/retrieval_validation/20261008T065255Z_ec1d9b/report.json).
- [Frozen 72-request trace](../.tmp/retrieval_validation/20261008T071240Z_9dc212/report.json) and [full-answer worksheet](../.tmp/retrieval_validation/20261008T071240Z_9dc212/review.md).
- [Completed review annotations](retrieval_validation_review_2026-10-08.json), [manifest snapshot](../.tmp/retrieval_validation/20261008T071240Z_9dc212/manifest.json), and [protocol](RETRIEVAL_VALIDATION.md).

Broad run: 07:12:55–07:40:04 UTC. Raw report SHA-256: `fbbd8a935536f8570712f39431145f4251a48cf3d52a4a79a9bff0949b21d74e`. Manifest SHA-256: `a41f5ccf63a00167e6e7c641a12fc04c3211222cd971aa52301e282af8acfe82`.

Production cache bytes, implementation hashes and frozen manifest stayed unchanged throughout measurement. The runner used isolated Chroma and conversation SQLite stores. All 72 requests returned HTTP 200. Exit code **1** preserves measured correctness/check failures.

## Measured results

| Measure | Result |
| --- | ---: |
| Reviewed correct and complete answerable responses | **29/66 (43.9%)** |
| Provisional automated complete answers | 30/66 (45.5%) |
| Safe responses to invented-item questions | 6/6 |
| Actual cache hits across all paraphrases | 5/48 |
| Reviewed correct and complete answers among cache hits | **4/5** |
| Eligible paraphrases cached without web, automated eligibility proxy | 2/20 |
| Cold requests invoked web from empty collections | 24/24 |
| Web-search tool invocations | 67 |
| Actual assessment attempts across 72 requests | 108 |
| Assessment attempts reporting `RateLimitError` | **65/108** |
| Requests whose final assessment reports `RateLimitError` | **30/72** |
| Median request latency | 19.555 seconds |
| Standalone real-provider controls | **12/12** |

Five cache hits are too few to substantiate cache-precision targets. Provider failures are retained as end-to-end misses; removing them would conceal real service availability. Exact quotations establish provenance, while full-answer correctness still depends on source truth, subject context and the assessor's semantic judgment.

Review adjusts the automated count because `Titan's Blood` expresses the required Hades resource despite a regex mismatch, while two Rush responses do not establish their requested dated release association. A Nether portal cache hit gives dimensions and optional corners but never the requested ten-block count. The model nevertheless marked it complete. Some source text also contains stray HTML attribute fragments, making source-bound answers harder to read.

## Next measurements and limitations

Groq documents per-minute and per-day limits, organization-level enforcement, rate-limit response headers and `retry-after` in its [rate-limit reference](https://console.groq.com/docs/rate-limits). The captured exception class establishes throttling in this run; the current trace does not distinguish which account limit caused each failure. The benchmark made no hidden model substitutions or retries.

Before another large run, capture provider limit headers and separate an appropriately paced semantic evaluation from an unpaced operational test. Preserve the current failed run. Then address explicit answer completeness, lost entity context in quotations, extraction misses and inaccessible sources, and evaluate independent topics before claiming 80–90% accuracy. These 72 correlated paraphrases of 24 development scenarios do not establish unseen-topic performance.
