"""Registry-authorized semantic/BM25 retrieval with optional local reranking.

Injected rankers implement ``rerank(query, rows) -> rows`` and return exactly the
supplied identities in preferred order. Their failures retain fused results.
"""
from collections import Counter, OrderedDict
from concurrent.futures import Future, TimeoutError
from dataclasses import dataclass
import math
import threading

from rpgagents.tools.hybrid_retrieval import BM25Index


# One immutable snapshot per cached namespace. A new revision replaces the old one.
_snapshots = OrderedDict()
_snapshot_lock = threading.Lock()
_MAX_NAMESPACES = 4
_MAX_ROWS = 10000
_MAX_CHARS = 4_000_000


def _positive_integer(name, value, maximum=10000):
    if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= maximum:
        raise ValueError(f"{name} must be an integer from 1 to {maximum}")


@dataclass(frozen=True)
class RetrievalConfig:
    dense_limit: int = 30
    lexical_limit: int = 30
    fused_limit: int = 40
    rrf_k: int = 60
    rerank_limit: int = 20
    result_limit: int = 10
    rerank: bool = False

    def __post_init__(self):
        for name in ("dense_limit", "lexical_limit", "fused_limit", "rerank_limit", "result_limit", "rrf_k"):
            _positive_integer(name, getattr(self, name), 1000 if name == "rerank_limit" else 10000)
        if not isinstance(self.rerank, bool):
            raise ValueError("rerank must be a boolean")


class HybridRetriever:
    """Both lanes read one active registry snapshot; vectors cannot add sources."""

    def __init__(self, collection, records_callable, config=None, reranker=None, *, snapshot_key=None):
        self.collection = collection
        self.records_callable = records_callable
        self.snapshot_key = snapshot_key
        self.config = config or RetrievalConfig()
        self.reranker = reranker
        self.last_diagnostics = {}

    def _snapshot(self):
        rows = {}
        games = set()
        for record in self.records_callable():
            if record.get("deleted") or record.get("tombstone"):
                continue
            if record.get("status", "active") not in ("active", "applied"):
                continue
            if "desired_revision" in record and record.get("desired_revision") != record.get("applied_revision"):
                continue
            key, text = record.get("id"), record.get("text")
            if not isinstance(key, str) or not key or not isinstance(text, str) or not text.strip():
                continue
            metadata = record.get("metadata")
            if not isinstance(metadata, dict):
                continue
            row = {**record, "metadata": dict(metadata)}
            if key in rows and rows[key] != row:
                raise ValueError("Conflicting registry identities")
            rows[key] = row
            if metadata.get("game_id") is not None:
                games.add(metadata["game_id"])
        if len(games) > 1:
            raise ValueError("Registry snapshot mixes game namespaces")
        return rows

    def _candidates(self, lexical):
        key = self.snapshot_key() if self.snapshot_key else None
        self.last_diagnostics["snapshot_cache_hit"] = False
        if key:
            with _snapshot_lock:
                cached = _snapshots.get(key[:2])
                if cached and cached[0] == key[2]:
                    _snapshots.move_to_end(key[:2])
                    self.last_diagnostics["snapshot_cache_hit"] = True
                    return cached[1], cached[2]
        records = self._snapshot()
        postings = BM25Index(records.values()) if lexical else None
        if (key and lexical and len(records) <= _MAX_ROWS
                and sum(len(r["text"]) + len(str(r["metadata"])) for r in records.values()) <= _MAX_CHARS
                and key == self.snapshot_key()):
            with _snapshot_lock:
                _snapshots[key[:2]] = (key[2], records, postings)
                _snapshots.move_to_end(key[:2])
                while len(_snapshots) > _MAX_NAMESPACES:
                    _snapshots.popitem(last=False)
        return records, postings

    def _dense(self, query, records):
        count = self.collection.count()
        if not count:
            return []
        data = self.collection.query(query_texts=[query], n_results=min(self.config.dense_limit, count),
                                     include=["documents", "metadatas", "distances"])
        def first(name):
            values = data.get(name)
            return values[0] if values is not None and len(values) else []
        ids, texts, metadata, distances = (first(name) for name in ("ids", "documents", "metadatas", "distances"))
        selected, seen = [], set()
        for index, key in enumerate(ids):
            if key in seen:
                continue
            seen.add(key)
            row = records.get(key)
            meta = metadata[index] if index < len(metadata) else None
            valid = row is not None and index < len(texts) and texts[index] == row["text"] and isinstance(meta, dict)
            if valid:
                for field in ("game_id", "revision", "content_hash", "document_id"):
                    if (field in row["metadata"] or field in meta) and row["metadata"].get(field) != meta.get(field):
                        valid = False
                        break
            distance = distances[index] if index < len(distances) else None
            if distance is not None:
                try:
                    distance = float(distance)
                    valid = valid and math.isfinite(distance)
                except (TypeError, ValueError, OverflowError):
                    valid = False
            if valid:
                selected.append({**row, **({"distance": distance} if distance is not None else {})})
            else:
                self.last_diagnostics["dense_rejected"] += 1
        return selected[:self.config.dense_limit]

    def search(self, query, mode="hybrid"):
        if mode == "dense":
            mode = "vector"
        if mode not in ("vector", "bm25", "hybrid", "hybrid_rerank"):
            raise ValueError("Unknown retrieval mode")
        if not isinstance(query, str):
            raise ValueError("Query must be text")
        self.last_diagnostics = {"mode": mode, "dense_ids": [], "lexical_ids": [], "dense_rejected": 0,
                                 "dense_error": None, "rerank_error": None, "registry_count": 0,
                                 "fused_count": 0, "rerank_count": 0, "result_count": 0}
        if not query.strip():
            return []
        # Registry errors propagate: an unavailable registry is not an empty index.
        records, postings = self._candidates(mode != "vector")
        self.last_diagnostics["registry_count"] = len(records)
        if not records:
            return []
        dense = []
        if mode != "bm25":
            try:
                dense = self._dense(query, records)
            except Exception as exc:
                self.last_diagnostics["dense_error"] = type(exc).__name__
        lexical = postings.search(query, self.config.lexical_limit) if mode != "vector" else []
        self.last_diagnostics.update(dense_ids=[r["id"] for r in dense], lexical_ids=[r["id"] for r in lexical])
        scores = Counter()
        candidates = {r["id"]: r for r in lexical + dense}
        for lane in (dense, lexical):
            for rank, row in enumerate(lane, 1):
                scores[row["id"]] += 1 / (self.config.rrf_k + rank)
        keys = sorted(scores, key=lambda key: (-scores[key], key))[:self.config.fused_limit]
        selected = [{**candidates[key], "metadata": dict(candidates[key]["metadata"]), "score": scores[key]}
                    for key in keys]
        self.last_diagnostics["fused_count"] = len(selected)
        if selected and (mode == "hybrid_rerank" or self.config.rerank):
            head = selected[:self.config.rerank_limit]
            try:
                ranker = self.reranker or CrossEncoderReranker(max_candidates=self.config.rerank_limit)
                ranked = ranker.rerank(query, [{**r, "metadata": dict(r["metadata"])} for r in head])
                if len(ranked) != len(head) or sorted(r["id"] for r in ranked) != sorted(r["id"] for r in head):
                    raise ValueError("Reranker changed candidate identities")
                originals = {r["id"]: r for r in head}
                validated = []
                for r in ranked:
                    original = originals[r["id"]]
                    extra = {}
                    if "rerank_score" in r:
                        score = float(r["rerank_score"])
                        if not math.isfinite(score):
                            raise ValueError("Nonfinite reranker score")
                        extra["rerank_score"] = score
                    validated.append({**original, **extra})
                selected = validated + selected[len(head):]
                self.last_diagnostics["rerank_count"] = len(head)
            except Exception as exc:
                self.last_diagnostics["rerank_error"] = type(exc).__name__
        result = selected[:self.config.result_limit]
        self.last_diagnostics["result_count"] = len(result)
        return result


def _create_cross_encoder(model_name, **kwargs):
    """Lazy import ensures disabled reranking never imports/loads model code."""
    from sentence_transformers import CrossEncoder
    return CrossEncoder(model_name, **kwargs)


class CrossEncoderReranker:
    """CPU, cached, local-only by default; timeout covers loading and inference.

    A timed-out native/model call cannot be forcibly stopped. One daemon worker
    is allowed process-wide; requests fail immediately while that worker remains
    busy, so stalled models cannot accumulate queued work or block process exit.
    Callers should retain fused results when this method raises.
    """
    _models = {}
    _worker_lock = threading.Lock()
    _active = None

    def __init__(self, model_name="cross-encoder/ms-marco-MiniLM-L6-v2", timeout_seconds=5.0,
                 max_length=512, batch_size=8, local_files_only=True, max_candidates=100):
        if not isinstance(model_name, str) or not model_name.strip():
            raise ValueError("model_name must be nonempty")
        if isinstance(timeout_seconds, bool) or not isinstance(timeout_seconds, (int, float)) or not math.isfinite(timeout_seconds) or not 0 < timeout_seconds <= 300:
            raise ValueError("timeout_seconds must be finite and between 0 and 300")
        _positive_integer("max_length", max_length, 4096)
        _positive_integer("batch_size", batch_size, 128)
        _positive_integer("max_candidates", max_candidates, 1000)
        if not isinstance(local_files_only, bool):
            raise ValueError("local_files_only must be a boolean")
        self.model_name = model_name
        self.timeout_seconds = timeout_seconds
        self.max_length = max_length
        self.batch_size = batch_size
        self.local_files_only = local_files_only
        self.max_candidates = max_candidates

    def _rank(self, query, rows):
        key = (self.model_name, self.max_length, self.local_files_only)
        model = self._models.get(key)
        if model is None:
            model = _create_cross_encoder(self.model_name, device="cpu", max_length=self.max_length,
                                         local_files_only=self.local_files_only)
            self._models[key] = model
        predictions = model.predict([(query, r["text"]) for r in rows], batch_size=self.batch_size,
                                    show_progress_bar=False, convert_to_numpy=True)
        scores = [float(value) for value in predictions]
        if len(scores) != len(rows) or not all(math.isfinite(score) for score in scores):
            raise ValueError("Invalid cross-encoder scores")
        ranked = [{**row, "rerank_score": score} for row, score in zip(rows, scores)]
        return sorted(ranked, key=lambda row: (-row["rerank_score"], row["id"]))

    def rerank(self, query, rows):
        """Return supplied rows sorted by rerank_score; raise on timeout/outage."""
        if not isinstance(query, str):
            raise ValueError("Query must be text")
        if len(rows) > self.max_candidates:
            raise ValueError("Reranking candidate bound exceeded")
        if not rows:
            return []
        cls = CrossEncoderReranker
        with cls._worker_lock:
            if cls._active is not None and not cls._active.done():
                raise TimeoutError("Cross-encoder worker busy")
            future = Future()
            cls._active = future
            def run():
                try:
                    future.set_result(self._rank(query, rows))
                except BaseException as exc:
                    future.set_exception(exc)
            threading.Thread(target=run, name="local-cross-encoder", daemon=True).start()
        return future.result(timeout=self.timeout_seconds)
