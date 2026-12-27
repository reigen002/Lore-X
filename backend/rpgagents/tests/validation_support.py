"""Scoring and reporting helpers for the opt-in retrieval evaluation."""
from contextlib import contextmanager
from collections import Counter
from dataclasses import asdict
import json
import math
from pathlib import Path
import re
import time
from unittest.mock import patch


ABSTENTION = re.compile(
    r"\b(?:cannot|can't|couldn't|could not|unable to)\b.{0,60}\b(?:confirm|find|verify|determine|provide|identify)\b|"
    r"\b(?:no|not enough|insufficient)\b.{0,35}\b(?:information|evidence|results|details)\b|"
    r"\b(?:not|isn't|aren't)\s+(?:mentioned|specified|provided|supported|documented)\b|"
    r"\b(?:does not|doesn't) exist\b", re.I,
)


def prose(text):
    text = re.sub(r"(?im)^\s*(?:[—-]\s*)?Source:.*$", "", text)
    return re.sub(r"https?://\S+", "", text).replace("*", "").replace("`", "").replace("’", "'")


def score_text(text, case):
    text = prose(text)
    facts = {}
    for label, pattern in case["facts"].items():
        matches = []
        for match in re.finditer(pattern, text, re.I):
            before = re.split(r"[.!?;\n]", text[:match.start()])[-1]
            after = text[match.end():]
            negated = re.search(r"\b(?:not|never|isn't|aren't)\s+(?:\w+\s+){0,3}$", before, re.I)
            negated = negated or re.match(r"\s+(?:is|are)\s+not\s+(?:needed|required|correct)\b", after, re.I)
            if not negated:
                matches.append(match.group())
        facts[label] = bool(matches)
    forbidden = [pattern for pattern in case.get("forbidden", []) if re.search(pattern, text, re.I)]
    abstained = bool(ABSTENTION.search(text))
    # ponytail: rule-based smoke grades, not entailment. Every live answer also
    # gets a saved review row; final accuracy comes from reviewing those rows.
    return {
        "facts": facts, "forbidden_matches": forbidden, "abstained": abstained,
        "complete": (bool(facts) and all(facts.values()) and not forbidden)
                    if case.get("expectation", "answer") == "answer" else None,
    }


def evidence_text(text):
    if "• " not in text:
        return ""
    return text[text.index("• "):].split("\nEvidence is incomplete.", 1)[0]


def rate(passed, total):
    return passed / total if total else None


def check_isolation(run_dir, production_dir):
    run_dir, production_dir = Path(run_dir).resolve(), Path(production_dir).resolve()
    if run_dir.is_relative_to(production_dir) or production_dir.is_relative_to(run_dir):
        raise ValueError("Evaluation and production Chroma paths must be disjoint")


def load_manifest(path):
    """Read the exact input once; callers copy these bytes rather than rewrite labels."""
    payload = Path(path).read_bytes()
    manifest = json.loads(payload)
    cases = manifest.get("cases")
    if not isinstance(cases, list) or any(not isinstance(c, dict) or not c.get("id") for c in cases):
        raise ValueError("Manifest must contain a cases list with case IDs")
    if len({c["id"] for c in cases}) != len(cases):
        raise ValueError("Manifest case IDs must be unique")
    for case in cases:
        queries = case.get("queries")
        if not isinstance(queries, list) or not queries or any(not isinstance(q, str) or not q.strip() for q in queries):
            raise ValueError("Manifest queries must be a nonempty list of nonempty strings")
    return manifest, payload


def select_cases(manifest, case_ids=None):
    cases = [c for c in manifest["cases"] if not case_ids or c["id"] in case_ids]
    if case_ids and set(case_ids) - {c["id"] for c in cases}:
        raise ValueError("Unknown case ID")
    return cases


def reviewed_metric(records, fields):
    reviewed = [r for r in records if all(type(r.get("review", {}).get(f)) is bool for f in fields)]
    passed = sum(all(r["review"][f] for f in fields) for r in reviewed)
    return {"passed": passed, "total": len(reviewed), "rate": rate(passed, len(reviewed)),
            "unreviewed": len(records) - len(reviewed)}


def grade_control(expected_cache, route, assessment, web_calls, assessment_trace=()):
    assessments = [assessment, *(event.get("assessment", {}) for event in assessment_trace)]
    if any(a.get("error") for a in assessments):
        return {"passed": False, "status": "unavailable", "rejection_kind": None}
    passed = (route == "cache" and web_calls == 0) if expected_cache else (route != "cache" and web_calls > 0)
    rejection = None if expected_cache else ("semantic" if any(a.get("decision") is not None for a in assessments) else "candidate_gate")
    return {"passed": passed, "status": "pass" if passed else "fail", "rejection_kind": rejection}


PACING_MAX_WAIT_SECONDS = 120.0
PACING_SLEEP_CHUNK_SECONDS = 30.0


def pacing_options(enabled):
    return {"enabled": bool(enabled), "max_wait_seconds": PACING_MAX_WAIT_SECONDS,
            "sleep_chunk_seconds": PACING_SLEEP_CHUNK_SECONDS,
            "policy": "Wait for observed token reset, retry/cooldown, or exhausted request quota; never retry assessments."}


class AssessmentPacingStopped(RuntimeError):
    trace = None


class AssessmentPacer:
    """One run's conservative pacing, using the production duration parser and real headers."""
    def __init__(self, parse_duration, *, clock=time.monotonic, sleep=time.sleep):
        self.parse_duration = parse_duration
        self.clock = clock
        self.sleep = sleep
        self.ready_at = 0.0
        self.total_seconds = 0.0
        self.stop_reason = None
        self.quota_reason = "token quota"

    def after(self, diagnostics):
        headers = diagnostics.get("headers") or {}
        delays = []
        token_reset = self.parse_duration(headers.get("x-ratelimit-reset-tokens", ""))
        if token_reset is not None:
            delays.append(token_reset)
        if headers.get("x-ratelimit-remaining-requests") == "0":
            self.quota_reason = "request quota"
            request_reset = self.parse_duration(headers.get("x-ratelimit-reset-requests", ""))
            if request_reset is None:
                self.stop_reason = "Observed request quota exhausted without a usable reset duration"
            else:
                delays.append(request_reset)
        for name, scale in (("retry-after", 1), ("retry-after-ms", 0.001)):
            reset = self.parse_duration(headers.get(name, ""))
            if reset is not None:
                delays.append(reset * scale)
        cooldown = diagnostics.get("cooldown_seconds")
        if type(cooldown) in (int, float) and math.isfinite(cooldown) and cooldown > 0:
            delays.append(cooldown)
        if delays:
            self.ready_at = max(self.ready_at, self.clock() + max(delays))

    def before(self):
        remaining = max(0.0, self.ready_at - self.clock())
        if remaining > PACING_MAX_WAIT_SECONDS:
            self.stop_reason = f"Observed {self.quota_reason} reset needs {remaining:.1f}s; evaluation pacing bound is {PACING_MAX_WAIT_SECONDS:.0f}s"
        if self.stop_reason:
            raise AssessmentPacingStopped(self.stop_reason)
        started = self.clock()
        try:
            while remaining > 0:
                self.sleep(min(PACING_SLEEP_CHUNK_SECONDS, remaining))
                remaining = max(0.0, self.ready_at - self.clock())
        finally:
            waited = self.clock() - started
            self.total_seconds += waited
        return waited

    def to_dict(self):
        return {**pacing_options(True), "total_seconds": round(self.total_seconds, 3), "stop_reason": self.stop_reason}


def pacing_stopped_record(query, exc):
    return {"query": query, "error": type(exc).__name__, "pacing_stop_reason": str(exc),
            "retrievals": [], "web_calls": [], "used_cache": False,
            "assessment": {}, "response": {"result": ""}, "seconds": 0.0, "service_seconds": 0.0,
            **(exc.trace or {"assessment_calls": [], "assessment_trace": [], "pacing_seconds": 0.0})}


@contextmanager
def observe_assessments(assessment_module, consumer_module=None, *, pacer=None):
    """Observe every real assessment and provider attempt, saving no exception bodies."""
    trace = {"assessment_calls": [], "assessment_trace": [], "pacing_seconds": 0.0}
    consumer = consumer_module or assessment_module
    original_assess = consumer.assess_evidence
    original_request = assessment_module._request_assessment

    def request(game_name, query, passages):
        event = {"game": game_name, "query": query, "passage_count": len(passages)}
        trace["assessment_calls"].append(event)
        started = time.perf_counter()
        try:
            response = original_request(game_name, query, passages)
            event["response"] = response
            return response
        except Exception as exc:
            event["error"] = type(exc).__name__
            raise
        finally:
            event["seconds"] = round(time.perf_counter() - started, 3)

    def assess(game_name, query, passages, **kwargs):
        event = {"game": game_name, "query": query, "passages": [asdict(p) for p in passages], **kwargs}
        trace["assessment_trace"].append(event)
        try:
            waited = pacer.before() if pacer and passages else 0.0
        except AssessmentPacingStopped as exc:
            event.update(pacing_seconds=0.0, pacing_stop_reason=str(exc))
            exc.trace = trace
            raise
        event["pacing_seconds"] = round(waited, 3)
        trace["pacing_seconds"] += waited
        clock = pacer.clock if pacer else time.perf_counter
        started = clock()
        assessment = original_assess(game_name, query, passages, **kwargs)
        event["service_seconds"] = round(clock() - started, 3)
        event["assessment"] = assessment.to_dict()
        if pacer and passages:
            pacer.after(event["assessment"].get("diagnostics") or {})
        return assessment

    with patch.object(consumer, "assess_evidence", assess), patch.object(assessment_module, "_request_assessment", request):
        yield trace
        # The production retrieval tool catches general exceptions. Preserve a
        # stopped pre-call even when that consumer returns an unavailable result.
        stopped = next((event["pacing_stop_reason"] for event in trace["assessment_trace"]
                        if event.get("pacing_stop_reason")), None)
        if stopped:
            exc = AssessmentPacingStopped(stopped)
            exc.trace = trace
            raise exc


def assessment_metrics(records):
    assessments = []
    attempts = sum(len(r.get("assessment_calls", [])) for r in records)
    for record in records:
        if "assessment_trace" in record:
            assessments.extend(event.get("assessment", {}) for event in record["assessment_trace"])
        elif "assessment" in record:
            assessments.append(record["assessment"])
        else:
            assessments.extend(record.get("assessments", []))
    # Empty evidence is not a provider success or an attempted semantic decision.
    measured = [a for a in assessments if a.get("error") or a.get("decision") is not None]
    successes = sum(not a.get("error") and a.get("decision") is not None for a in measured)
    diagnostics = [a.get("diagnostics") or {} for a in measured]
    provider_outcomes = [(a, d) for a, d in zip(measured, diagnostics) if type(d.get("status_code")) is int]
    http_successes = sum(d.get("status_code") == 200 for _, d in provider_outcomes)
    received = [a for a, d in provider_outcomes if d.get("status_code") == 200]
    valid_received = sum(not a.get("error") and a.get("decision") is not None for a in received)
    calls = [d["provider_calls"] for d in diagnostics if type(d.get("provider_calls")) is int]
    usage = [d["usage"] for d in diagnostics if isinstance(d.get("usage"), dict)
             and all(type(d["usage"].get(k)) is int and d["usage"][k] >= 0
                     for k in ("prompt_tokens", "completion_tokens", "total_tokens"))]
    return {"assessment_attempts": attempts, "assessment_invocations": len(assessments),
            "assessment_failures": len(measured) - successes,
            "assessment_failure_classes": dict(Counter(a["error"] for a in measured if a.get("error"))),
            "assessment_availability": {"passed": successes, "total": len(measured), "rate": rate(successes, len(measured))},
            "provider_http_availability": {"passed": http_successes, "total": len(provider_outcomes),
                                           "rate": rate(http_successes, len(provider_outcomes))},
            "provider_http_availability_unmeasured": len(measured) - len(provider_outcomes),
            "provider_network_failures": sum(bool(a.get("error")) and d.get("provider_calls", 0) > 0
                                             and type(d.get("status_code")) is not int
                                             for a, d in zip(measured, diagnostics)),
            "provider_local_rejections": sum(bool(a.get("error")) and d.get("provider_calls") == 0
                                             for a, d in zip(measured, diagnostics)),
            "assessment_validity_given_http_200": {"passed": valid_received, "total": len(received),
                                                   "rate": rate(valid_received, len(received))},
            "assessment_provider_calls": sum(calls) if calls else None,
            "assessment_provider_calls_unmeasured": len(measured) - len(calls),
            "assessment_tokens": {**{k: sum(u[k] for u in usage) if usage else None
                                      for k in ("prompt_tokens", "completion_tokens", "total_tokens")},
                                  "measured_assessments": len(usage), "unmeasured_assessments": len(measured) - len(usage)},
            "cooldown_skipped": sum(d.get("cooldown_skipped") is True for d in diagnostics)}
