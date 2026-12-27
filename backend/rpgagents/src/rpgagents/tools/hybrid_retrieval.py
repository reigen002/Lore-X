"""Lexical/dense rank fusion and bounded context over the same Chroma records."""
from collections import Counter
from hashlib import sha256
from heapq import nsmallest
import logging
import math
import re

from rpgagents.tools.evidence import passage_windows

logger = logging.getLogger(__name__)
_STOPWORDS = set("a an and are as at be by can do for from how i in is it of on or the to was what when where which with".split())


def document_chunks(text, source_id):
    """Keep explicit section membership while retaining original factual text."""
    chunks = []
    for section_index, section in enumerate(re.split(r"(?m)(?=^#{1,6}\s+)", text)):
        if not section.strip():
            continue
        heading = re.match(r"^#{1,6}\s+([^\n]+)", section)
        for window in passage_windows(section):
            if window.strip():
                chunks.append((window, {"parent_id": f"{source_id}:{section_index}",
                                       "section_heading": heading.group(1).strip() if heading else ""}))
    return chunks


def _tokens(text):
    return [t for t in re.findall(r"\w+(?:[.'’-]\w+)*", text.casefold()) if t not in _STOPWORDS]


def _rows(data, *, nested=False):
    documents = data.get("documents") or []
    metadata = data.get("metadatas") or []
    ids = data.get("ids") or []
    distances = data.get("distances") or []
    if nested:
        documents = documents[0] if documents else []
        metadata = metadata[0] if metadata else []
        ids = ids[0] if ids else []
        distances = distances[0] if distances else []
    result = []
    for index, text in enumerate(documents):
        if not isinstance(text, str) or not text.strip():
            continue
        meta = metadata[index] or {} if index < len(metadata) else {}
        key = ids[index] if index < len(ids) else sha256(f"{meta.get('source', '')}\n{text}".encode()).hexdigest()
        distance = distances[index] if index < len(distances) else None
        result.append({"id": key, "text": text, "metadata": dict(meta), "distance": distance})
    return result


class BM25Index:
    """Positive-IDF BM25 with precomputed postings, k1=1.5 and b=0.75."""

    def __init__(self, rows):
        self.rows = list(rows)
        self.postings = {}
        lengths = []
        for i, row in enumerate(self.rows):
            counts = Counter(_tokens(f"{row['metadata'].get('title', '')}\n{row['text']}"))
            lengths.append(sum(counts.values()))
            for term, count in counts.items():
                self.postings.setdefault(term, []).append((i, count))
        average = sum(lengths) / len(lengths) if lengths else 0
        for term, entries in self.postings.items():
            idf = math.log1p((len(lengths) - len(entries) + 0.5) / (len(entries) + 0.5))
            self.postings[term] = [(i, idf * count * 2.5 / (count + 1.5 * (0.25 + 0.75 * lengths[i] / average)))
                                   for i, count in entries]

    def search(self, query, limit):
        scores = Counter()
        for term in sorted(set(_tokens(query))):
            for i, weight in self.postings.get(term, ()):
                scores[i] += weight
        top = nsmallest(limit, scores, key=lambda i: (-scores[i], self.rows[i]["id"]))
        return [self.rows[i] for i in top]


def _bm25(query, rows):
    return BM25Index(rows).search(query, len(rows))


def _position(row):
    value = row["metadata"].get("chunk_index")
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    match = re.search(r"_(\d+)$", row["id"])
    return int(match.group(1)) if match else None


def _expand(row, corpus):
    position = _position(row)
    if position is None or not row["metadata"].get("source"):
        return row, [row["id"]]
    # Missing metadata does not authorize combining a different dated/scope snapshot.
    scope = ("source", "game_id", "parent_id", "season", "version", "platform", "mode",
             "retrieved_at", "published_at", "updated_at")
    nearby = [r for r in corpus if _position(r) is not None and abs(_position(r) - position) <= 1
              and all(r["metadata"].get(k) == row["metadata"].get(k) for k in scope)]
    nearby.sort(key=lambda r: (_position(r), r["id"]))
    if not nearby:
        return row, [row["id"]]
    # ponytail: at most adjacent chunks/3000 chars, not a full hierarchical parent index.
    # Never truncate inside a source sentence or remove the matching child.
    chosen = [row]
    for neighbor in nearby:
        if neighbor["id"] != row["id"] and sum(len(r["text"]) + 2 for r in chosen) + len(neighbor["text"]) <= 3000:
            chosen.append(neighbor)
    chosen.sort(key=lambda r: (_position(r), r["id"]))
    return {**row, "text": "\n\n".join(r["text"] for r in chosen)}, [r["id"] for r in chosen]


def require_legacy_collection(collection, game_id=None):
    """A missing/wrong registry must never reclassify managed vectors as legacy."""
    for offset in range(0, collection.count(), 500):
        page = collection.get(include=["metadatas"], limit=500, offset=offset)
        for key, metadata in zip(page.get("ids") or [], page.get("metadatas") or []):
            metadata = metadata if isinstance(metadata, dict) else {}
            managed = metadata.get("document_id") or re.fullmatch(r"doc_[0-9a-f]{64}_\d+", key)
            if managed and (game_id is None or metadata.get("game_id") in (None, game_id)):
                raise RuntimeError("Managed vectors require their authoritative document registry")


def hybrid_candidates(collection, query, limit=30, mode="hybrid", expand=True, rrf_k=60):
    """Return the existing Chroma query shape plus auditable discovery metadata.

    BM25 is computed from a current collection snapshot, so source upserts/deletes
    require no separately synchronized lexical cache. Dense-only is an ablation.
    """
    mode = "dense" if mode == "vector" else mode
    if mode not in ("dense", "bm25", "hybrid"):
        raise ValueError("RETRIEVAL_MODE must be dense, vector, bm25 or hybrid")
    if isinstance(rrf_k, bool) or not math.isfinite(rrf_k) or rrf_k <= 0:
        raise ValueError("RRF rank constant must be positive and finite")
    if limit < 1:
        raise ValueError("Candidate limit must be positive")
    count = collection.count()
    if not count:
        return {"ids": [[]], "documents": [[]], "metadatas": [[]], "distances": [[]],
                "retrieval": {"mode": mode, "expanded": expand, "dense_ids": [], "lexical_ids": [], "candidates": []}}
    require_legacy_collection(collection)
    dense_error = None
    try:
        dense = ([] if mode == "bm25" else _rows(collection.query(query_texts=[query], n_results=min(limit, count),
                       include=["documents", "metadatas", "distances"]), nested=True))
    except Exception as exc:
        if mode == "dense":
            raise
        logger.warning("Dense retrieval unavailable: %s", type(exc).__name__)
        dense, dense_error = [], type(exc).__name__
    corpus = []
    if mode in ("hybrid", "bm25") or expand:
        # ponytail: O(N) corpus scan per request; introduce a versioned inverted index
        # only when measured collection size/latency warrants a second retrieval index.
        for offset in range(0, count, 500):
            batch = _rows(collection.get(include=["documents", "metadatas"], limit=500, offset=offset))
            corpus.extend(batch)
    lexical = _bm25(query, corpus)[:limit] if mode in ("hybrid", "bm25") else []
    if any(row["metadata"].get("document_id") for row in corpus + dense):
        raise RuntimeError("Managed vector rows cannot enter legacy retrieval")
    rows = {r["id"]: r for r in corpus + dense}
    scores = Counter()
    for lane in (dense, lexical):
        for rank, row in enumerate(lane, 1):
            scores[row["id"]] += 1 / (rrf_k + rank)
    # Keep the bounded lane union through compatibility gates and reranking.
    # Agreement alone must not evict the best lexical-only or dense-only match.
    selected = [rows[key] for key in sorted(scores, key=lambda key: (-scores[key], key))]
    diagnostics = []
    expanded = []
    for row in selected:
        context, context_ids = _expand(row, corpus) if expand else (row, [row["id"]])
        expanded.append(context)
        diagnostics.append({"id": row["id"], "rrf_score": scores[row["id"]], "context_ids": context_ids})
    return {"ids": [[r["id"] for r in expanded]], "documents": [[r["text"] for r in expanded]],
            "metadatas": [[r["metadata"] for r in expanded]], "distances": [[r["distance"] for r in expanded]],
            "retrieval": {"mode": mode, "expanded": expand, "managed": False, "dense_ids": [r["id"] for r in dense],
                          "lexical_ids": [r["id"] for r in lexical], "dense_error": dense_error,
                          "candidates": diagnostics}}
