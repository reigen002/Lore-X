"""Bounded query fusion, admission of web evidence and privacy-safe request measurements."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from contextvars import ContextVar
from hashlib import sha256
import json
import re
import time
from uuid import uuid4

from rpgagents.tools.document_index import canonical_source, normalize_game_id
from rpgagents.tools.evidence import matches_scope
from rpgagents.tools.source_history import domain
from rpgagents.tools.web_search_tool import is_relevant_source, query_topic_terms

_request_id = ContextVar("search_request_id", default=None)


@contextmanager
def search_request(response):
    request_id = uuid4().hex
    response.headers["X-LoreX-Request-ID"] = request_id
    token = _request_id.set(request_id)
    try:
        yield
    finally:
        _request_id.reset(token)


def retrieve_variants(search, variants, rank_constant, limit):
    """RRF over unique source ranks. Within a source keep the best-ranked chunks first."""
    if len(variants) == 1:
        return search(variants[0])
    with ThreadPoolExecutor(max_workers=2, thread_name_prefix="lorex-retrieval") as pool:
        refined = pool.submit(search, variants[1])
        original = search(variants[0])
        try:
            extra = refined.result()
        except Exception as error:
            original.setdefault("retrieval", {})["variant_error"] = type(error).__name__
            return original
    scores, chunks, order = Counter(), {}, {}
    for result in (original, extra):
        seen = set()
        for position, (text, metadata, distance) in enumerate(zip(
                result["documents"][0], result["metadatas"][0], result["distances"][0])):
            meta = metadata or {}
            source = meta.get("document_id") or meta.get("source") or text
            key = (source, text)
            if source not in seen:
                seen.add(source)
                scores[source] += 1 / (rank_constant + len(seen))
            if key not in chunks or position < order[key]:
                chunks[key] = (text, meta, distance)
                order[key] = position
    # Round-robin to protect coverage before the bounded passage selector.
    groups = {}
    for key in sorted(chunks, key=order.get):
        groups.setdefault(key[0], []).append(key)
    # Stable ties preserve the player's original ordering before variant-only hits.
    ranked = sorted(scores, key=scores.get, reverse=True)
    keys = []
    for i in range(max(map(len, groups.values()), default=0)):
        keys.extend(groups[s][i] for s in ranked if i < len(groups[s]))
        if len(keys) >= limit:
            break
    rows = [chunks[k] for k in keys[:limit]]
    info = dict(original.get("retrieval", {}), variant_count=2,
                variant_retrieval=extra.get("retrieval", {}), source_count=len(scores))
    return {"documents": [[r[0] for r in rows]], "metadatas": [[r[1] for r in rows]],
            "distances": [[r[2] for r in rows]], "retrieval": info}


_NOISE = re.compile(r"enable javascript|checking your browser|access denied|verify you are human|"
                    r"click here to (?:watch|subscribe)|watch (?:this|our) video|"
                    r"subscribe to (?:learn|watch|read)|sign in to continue|captcha challenge", re.I)
_GENERIC = set("does can get find about learn guide there here please some help should game".split())


def admit_results(results, game, plan, seen, event):
    """Only full articles are durable. Keep snippets eligible for this assessment only."""
    rejected = Counter()
    selected = []
    urls = set()
    terms = query_topic_terms(plan.normalized) - _GENERIC
    for row in sorted(results[:12], key=lambda r: r.get("content_kind") != "page"):
        try:
            if row.get("game_id") and normalize_game_id(row["game_id"]) != normalize_game_id(game):
                rejected["game"] += 1
                continue
            source = canonical_source(row["href"])
        except (ValueError, KeyError):
            rejected["invalid_source"] += 1
            continue
        text = row.get("content", "").strip()
        title = row.get("title", "")
        kind = row.get("content_kind")
        web = source.startswith(("http://", "https://"))
        if not text or (web and (not domain(source) or not is_relevant_source(source, game, title + "\n" + text))):
            rejected["source"] += 1
            continue
        if not matches_scope(plan.original, title, source, text):
            rejected["scope"] += 1
            continue
        if web and (_NOISE.search(text[:350]) or len(text) < 35):
            rejected["low_quality"] += 1
            continue
        if web and terms and not any(re.search(r"\b" + re.escape(t) + r"\w*", text, re.I) for t in terms):
            rejected["topic"] += 1
            continue
        digest = sha256(" ".join(text.casefold().split()).encode()).digest()
        durable = (web and kind == "page" and len(text) >= 60 and len(set(text.lower().split())) >= 8
                   and not text.endswith(("...", "…")))
        # An earlier snippet must not block a full article with identical wording.
        if source in urls or (digest in seen and (seen[digest] or not durable)):
            rejected["duplicate"] += 1
            continue
        urls.add(source)
        seen[digest] = durable
        meta = {k: row[k] for k in ("title", "retrieved_at", "published_at", "updated_at",
                                    "season", "content_kind", "platform", "mode", "version") if row.get(k)}
        selected.append((source, text, meta, durable))
    event.update(rejected=dict(rejected), accepted=len(selected))
    return selected


def combine_evidence(game_id, fresh, updated, assessment, *, expand, current_filter=None):
    """Use fresh full articles in retrieved order, then compatible prior evidence."""
    articles = {source: (text, dict(meta, source=source, game_id=game_id)) for source, text, meta in fresh}
    ranked = {}
    other = []
    if updated:
        for text, meta in zip(updated["documents"][0], updated["metadatas"][0]):
            source = canonical_source(meta.get("source", "local cache"))
            if source in articles:
                # The returned chunk establishes rank. Keep the complete extraction
                # for assessment even if the rank cutoff omitted a critical section.
                ranked[source] = articles[source]
            elif meta.get("content_kind") not in {"snippet", "page_and_snippet"}:
                if current_filter is None or current_filter(meta):
                    other.append((text, meta))
    # Include fresh evidence omitted by a cutoff or a failed publication.
    ranked.update(articles)
    pool = list(ranked.values()) + other
    pool.extend((p.text, p.metadata) for p in assessment.passages if canonical_source(p.source) not in articles)
    preferred = {c.passage_id for req in assessment.decision.requirements
                 if req.status == "supported" for c in req.evidence} if assessment.decision else set()
    return {"documents": [[t for t, _ in pool]], "metadatas": [[m for _, m in pool]],
            "distances": [[None] * len(pool)],
            "retrieval": {"expanded": expand, "preferred_passage_ids": sorted(preferred)}}


def evidence_identity(passages):
    """Ignore ordering and re-fetch timestamps, but retain changes to scope and source dates."""
    fields = ("platform", "mode", "version", "season", "published_at", "updated_at", "content_kind")
    return {(p.id, p.title, *(p.metadata.get(key) for key in fields)) for p in passages}


class SearchTrace:
    """Only counters, durations and controlled labels cross the server log boundary."""

    def __init__(self):
        self.started = time.monotonic()
        self.data = {"request_id": _request_id.get() or uuid4().hex, "retrievals": [], "web": [], "assessments": [],
                     "provider_calls": 0, "tokens": 0}

    def planned(self, plan):
        self.data.update(intent=plan.intent, variants=len(plan.variants), rewrite=plan.rewrite,
                         provider_calls=plan.rewrite_calls, tokens=plan.rewrite_tokens)

    def assessed(self, assessment, elapsed):
        stats = assessment.diagnostics
        self.data["provider_calls"] += stats.get("provider_calls", 0)
        self.data["tokens"] += stats.get("usage", {}).get("total_tokens", 0)
        self.data["assessments"].append({"passages": len(assessment.passages),
                                         "complete": assessment.complete, "ms": round(elapsed * 1000)})

    def finish(self, result, logger):
        a = result.assessment
        if a.error:
            outcome = "retrieval_failure" if a.diagnostics.get("stage") == "retrieval" else "provider_unavailable"
        else:
            outcome = "answered" if a.complete else "incomplete" if result.supported_quotes() else "abstained"
        self.data.update(route=result.route, outcome=outcome,
                         elapsed_ms=round((time.monotonic() - self.started) * 1000))
        a.diagnostics["trace"] = self.data
        logger.info("search_trace %s", json.dumps(self.data, separators=(",", ":")))
