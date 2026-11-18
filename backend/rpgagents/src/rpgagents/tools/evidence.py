"""Passage boundaries, explicit scope, and conservative answer-coverage checks."""
import re
from urllib.parse import unquote


def question_parts(query: str) -> list[str]:
    """Split explicit compound questions without splitting names or item lists."""
    return re.split(r"\s+and\s+(?=(?:how|what|where|when|which|why)\b)", query, flags=re.I)


def focused_question(query: str, part: str) -> str:
    """Carry the subject into follow-up clauses such as 'when is halfway?'."""
    first = question_parts(query)[0]
    if part == first:
        return part
    grammar = set("a an and are as at be can could do does for from how i in is it many me my of on should that the their this to until was we what when where which who why with would you your seconds minutes hours take takes total fully long time".split())
    subject = " ".join(word for word in re.findall(r"[\w'-]+", first) if word.lower() not in grammar)
    return f"{subject}: {part}"


def matches_scope(query: str, title: str, source: str, text: str = "") -> bool:
    """Reject explicit platform/mode conflicts; unknown scope is not a conflict."""
    platforms = (
        r"\b(?:pc|windows)\b", r"\b(?:ps[1-5]|playstation(?:\s*[1-5])?)\b",
        r"\bxbox\b", r"\b(?:nintendo\s+switch|switch)\b",
        r"\b(?:mobile|android|ios)\b",
    )
    modes = (r"\b(?:single[ -]player|story\s+mode|campaign)\b", r"\b(?:online|multiplayer)\b")
    scope = unquote(f"{title} {source}").replace("_", " ").replace("-", " ")
    if re.search(platforms[0], query, re.I) and re.search(r"\b(?:cheats?|codes?)\b", query, re.I):
        # A controller sequence is explicit evidence of a console cheat even
        # when the search result omits its platform label.
        if re.search(r"\b[LR][12]\b.*\b[LR][12]\b", text) and not re.search(platforms[0], f"{scope} {text}", re.I):
            return False
    for patterns in (platforms, modes):
        requested = {i for i, p in enumerate(patterns) if re.search(p, query, re.I)}
        mentioned = {i for i, p in enumerate(patterns) if re.search(p, scope, re.I)}
        if not mentioned:
            mentioned = {i for i, p in enumerate(patterns) if re.search(p, text, re.I)}
        if requested and mentioned and requested.isdisjoint(mentioned):
            return False
    return True


def matches_named_subject(query: str, text: str) -> bool:
    """Bind explicit short names, including a subject before 'spawn/located'.

    This is deliberately a small phrase recognizer, not general entity linking.
    Unknown constructions are left to the reranker.
    """
    match = re.search(
        r"\b((?:[\w'-]+\s+){1,5})(horse|mount|boost|skin|weapon|sword|rifle|shield|staff|talisman)\b", query, re.I,
    )
    suffix = ""
    if match:
        words = match.group(1).lower().split()
        suffix = match.group(2).lower() if match.group(2).lower() not in {"horse", "mount"} else ""
    else:
        match = re.search(r"\bthe\s+([\w'-]+(?:\s+[\w'-]+){0,3})\s+(?:spawns?|lives?|located)\b", query, re.I)
        if not match:
            return True
        words = match.group(1).lower().split()
    generic = set("a an the this that my your can could do does i we you where how what which find get obtain unlock acquire earn best free wild new latest current is are in on for of to with".split())
    name = []
    for word in reversed(words):
        if word in generic:
            break
        name.insert(0, word)
    if not name:
        return True
    if suffix:
        name.append(suffix)
    # Names can appear reordered, e.g. 'Arabian, White coat'.
    return all(re.search(rf"\b{re.escape(word)}\b", text, re.I) for word in name)


def passage_windows(text: str, limit: int = 1000, *, preserve_headings: bool = False) -> list[str]:
    """Keep explicit headings with complete prose and short factual lines.

    A window is the unit both scored and returned, so formatting cannot remove
    the very sentence that earned its relevance score.
    """
    windows = []
    heading = ""
    prose = []

    def flush():
        if prose:
            windows.append("\n".join(([heading] if heading else []) + prose))
            prose.clear()

    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        is_heading = bool(re.match(r"^#{1,6}\s+", line))
        if is_heading:
            flush()
            heading = line if preserve_headings else re.sub(r"^#{1,6}\s+", "", line)
            continue
        # Split at sentence boundaries rather than slicing inside an answer.
        units = [line] if len(line) <= limit else re.split(r"(?<=[.!?])\s+(?=[A-Z0-9])", line)
        for sentence in units:
            if prose and len(heading) + sum(len(p) + 1 for p in prose) + len(sentence) > limit:
                flush()
            prose.append(sentence)
    flush()
    # Short search snippets/tables sometimes lack prose punctuation entirely.
    return list(dict.fromkeys(windows or [text.strip()]))


_HALF = r"\b(?:half(?:way)?|checkpoint)\b|50\s*%"
_CHECKPOINT = _HALF + r"|\bprogress\b.*\b(?:saved|retained|preserved)\b"
_DURATION = r"\b(?:\d+(?:\.\d+)?|one|two|three|four|five|six|seven|eight|nine|ten)(?:\s+and\s+a\s+half)?[ -]+(?:seconds?|minutes?|hours?|secs?|ms)\b"


def has_answer_evidence(question: str, passage: str) -> bool:
    """Cheap vetoes for obvious non-answers, used alongside learned relevance.

    These checks cover location/duration/halfway questions, not arbitrary fact
    entailment. General questions still rely on the per-question reranker.
    """
    sentences = re.split(r"(?<=[.!?])\s+|\n", passage)
    timed = [s for s in sentences if re.search(_DURATION, s, re.I)]
    # Bind timers to an explicitly requested action. A planting/casting timer
    # cannot fill the total time missing from a defuse/reload passage.
    actions = [stem for stem in ("defus", "plant", "reload", "respawn", "craft", "cast", "charg")
               if re.search(rf"\b{stem}\w*\b", question, re.I)]
    if actions:
        timed = [s for s in timed if any(re.search(rf"\b{stem}\w*\b", s, re.I) for stem in actions)]
    if re.search(_HALF, question, re.I) and re.search(r"\b(?:when|time|long|seconds?|checkpoint)\b", question, re.I):
        return any(re.search(_CHECKPOINT, s, re.I) for s in timed)
    if re.search(r"\b(?:how (?:long|many seconds|many minutes)|total .*time|fully defuse)\b", question, re.I):
        return any(not re.search(_CHECKPOINT, s, re.I) or re.search(r"\b(?:full|fully|total)\b", s, re.I) for s in timed)
    if re.search(r"\bwhere\b", question, re.I):
        return bool(re.search(
            r"\b(?:north|south|east|west)\w*\b|\b(?:near|beside|along|shore|bank)\b|"
            r"\b(?:located|found|spawns?)\s+(?:at|in|on|around)\b|\blocation\s*:", passage, re.I,
        ))
    return True


def missing_questions(query: str, passages: list[str]) -> list[str]:
    return [part for part in question_parts(query) if not any(has_answer_evidence(part, text) for text in passages)]
