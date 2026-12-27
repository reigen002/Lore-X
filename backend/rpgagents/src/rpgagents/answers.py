"""Small, source-backed conversation hints and client-safe search results."""
from dataclasses import dataclass
import math
import re
from typing import Literal

from rpgagents.tools.answer_evidence import RetrievalResult

Outcome = Literal["answered", "incomplete", "abstained", "retrieval_failure", "provider_unavailable"]
Route = Literal["cache", "web", "none"]


@dataclass(frozen=True)
class SearchAnswer:
    text: str
    outcome: Outcome
    route: Route
    retry_after_seconds: int | None = None
    topic: str | None = None


def _topic(result: RetrievalResult) -> str | None:
    """Return a single short entity present in the rendered evidence, never an entire turn."""
    query = result.query.rstrip(" ?!.")
    if re.match(r"^(?:who|(?:what|which) (?:item|object|character|npc|mount|key|spell|skill|tool|material|boss))\b", query, re.I):
        names = {r.answer.strip() for r in result.assessment.decision.requirements}
        if len(names) != 1:
            return None
        subject = names.pop()
    else:
        match = re.search(
            r"(?:^tell me about|^what is|^where is|^who is|"
            r"\b(?:get|find|unlock|obtain|use|upgrade|craft|locate|reach|defeat))\s+"
            r"(?:the\s+)?(.+)$", query, re.I)
        if not match:
            return None
        subject = match[1]
    if (len(subject) > 80 or not re.fullmatch(r"[\w'’\-]+(?: [\w'’\-]+){0,6}", subject)
            or re.search(r"\b(?:and|or|it|he|she|they|them|that|this|you|i|my|your|what|where|when|which|how)\b", subject, re.I)
            or not any(c.isalpha() for c in subject)):
        return None
    if any(re.search(r"(?<!\w)" + re.escape(subject) + r"(?!\w)", quote, re.I)
           for quote, _ in result.supported_quotes()):
        return subject
    return None


def followup_query(message: str, topic: str | None) -> str:
    """Only rewrite clear references. Unrelated and ambiguous questions stay standalone."""
    if not topic or len(message) > 240:
        return message
    if re.fullmatch(r"(?:and )?(?:where|how much|how|what next|what about the cost)[?!. ]*", message, re.I):
        return f"{message} (about {topic})"
    if re.search(r"\b(?:is it (?:possible|worth|true|safe)|it (?:takes?|seems?)|[a-z]+ it to)\b", message, re.I):
        return message
    matches = list(re.finditer(r"\b(?:it|he|she|him|them|they|her(?=[?.!, ]*$)|that (?:item|one|character))\b", message, re.I))
    if len(matches) != 1:
        return message
    match = matches[0]
    return message[:match.start()] + topic + message[match.end():]


def summarize_result(result: RetrievalResult) -> SearchAnswer:
    assessment = result.assessment
    retry = None
    if assessment.error:
        outcome = "retrieval_failure" if assessment.diagnostics.get("stage") == "retrieval" else "provider_unavailable"
        delay = assessment.diagnostics.get("cooldown_seconds")
        if type(delay) in (int, float) and math.isfinite(delay) and delay > 0:
            retry = math.ceil(delay)
    elif assessment.complete:
        outcome = "answered"
    elif result.supported_quotes():
        outcome = "incomplete"
    else:
        outcome = "abstained"
    return SearchAnswer(result.answer(), outcome, result.route, retry, _topic(result) if outcome == "answered" else None)
