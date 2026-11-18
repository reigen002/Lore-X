"""Scoring and reporting helpers for the opt-in retrieval evaluation."""
from pathlib import Path
import re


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
