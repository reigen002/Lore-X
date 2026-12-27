"""Local game documentation search tool with optional caching"""
from crewai.tools import BaseTool
from pydantic import BaseModel, Field, PrivateAttr
from datetime import datetime, timedelta, timezone
import chromadb
import os
import logging
import time
from rpgagents.tools.query_plan import plan_query
from rpgagents.tools.search_budget import search_budget, remaining
from rpgagents.tools.search_pipeline import (
    SearchTrace, admit_results, combine_evidence, evidence_identity, retrieve_variants,
)
from rpgagents.tools.source_history import SourceHistory
import re
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from typing import ClassVar

from rpgagents.chroma_path import get_chroma_db_path, get_document_registry_path
from rpgagents.tools.document_index import normalize_game_id
from rpgagents.input_validation import RequiredText
from rpgagents.tools.evidence import (
    matches_named_subject, matches_scope, passage_windows,
)
from rpgagents.tools.answer_evidence import (
    EvidenceAssessment, EvidencePassage, RetrievalResult, assess_evidence,
)
from rpgagents.tools.hybrid_retrieval import document_chunks, hybrid_candidates
from rpgagents.tools.web_search_tool import (
    is_relevant_source, is_time_sensitive_query, parse_source_date,
    is_item_discovery_query, has_item_reward_evidence,
    is_boosting_service_title,
    is_trusted_source, normalize_search_query, SEARCH_STOPWORDS,
)

logger = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def _get_cache_reranker():
    """Load the local passage ranker once per backend process, on first use."""
    from rpgagents.tools.retrieval import CrossEncoderReranker
    return CrossEncoderReranker(timeout_seconds=float(os.getenv("RETRIEVAL_RERANK_TIMEOUT", "5")), max_candidates=200)


class GameSearchInput(BaseModel):
    game_name: RequiredText = Field(description="Full game name (e.g., 'Hollow Knight', 'Elden Ring')")
    query: RequiredText = Field(description="Search query about game mechanics, items, locations, etc.")


class GameSearchTool(BaseTool):
    name: str = "Search Game Information"
    description: str = (
        "Primary search tool. Searches local documentation cache first, then the web as fallback. "
        "Always use this tool for any game query. "
        "Input: 'game_name' (e.g. 'Hollow Knight') and 'query' (e.g. 'how to get void heart'). "
        "Returns concise answer snippets with source citations. DO NOT echo the raw output — "
        "synthesize the facts into your response."
    )
    args_schema: type[BaseModel] = GameSearchInput

    _CACHE_CANDIDATES: ClassVar[int] = 30
    _ASSESSMENT_PASSAGES: ClassVar[int] = 12
    _ASSESSMENT_CHAR_BUDGET: ClassVar[int] = 12000
    _CHROMA_DISTANCE_SPACE: ClassVar[str] = "cosine"
    # ponytail: source-age heuristic; season/date context still must support a latest claim.
    _SOURCE_FRESHNESS_WINDOW: ClassVar[timedelta] = timedelta(days=90)
    _FRESHNESS_EVIDENCE: ClassVar[tuple[str, ...]] = (
        "released",
        "release",
        "introduced",
        "launched",
        "added",
        "available",
        "patch",
        "season",
    )

    _chroma_client: chromadb.PersistentClient = PrivateAttr()
    _embeddings: object = PrivateAttr()
    _registry_path: str | None = PrivateAttr(default=None)
    _indexes: dict = PrivateAttr(default_factory=dict)

    def __init__(self, **data):
        super().__init__(**data)

        # Initialize ChromaDB
        db_path = get_chroma_db_path()
        self._registry_path = get_document_registry_path(db_path)
        self._chroma_client = chromadb.PersistentClient(path=db_path)

        # Initialize embeddings (using sentence-transformers for local, free embeddings)
        try:
            from chromadb.utils import embedding_functions
            self._embeddings = embedding_functions.SentenceTransformerEmbeddingFunction(
                model_name="all-MiniLM-L6-v2"
            )
        except Exception as e:
            logger.warning(f"Failed to load embeddings: {e}")
            self._embeddings = None

    @classmethod
    def _is_freshness_query(cls, query: str) -> bool:
        return is_time_sensitive_query(query)

    @classmethod
    def _needs_current_status(cls, query: str) -> bool:
        query = normalize_search_query(query)
        if re.search(r"\b(?:latest|current|today|this season|this patch)\b", query, re.I):
            return True
        dated = re.search(r"\b(?:20\d{2}|season\s+\d+|version\s+\d+(?:\.\d+)*|java\s+\d+(?:\.\d+)*)\b", query, re.I)
        return cls._is_freshness_query(query) and not dated

    @classmethod
    def _has_freshness_evidence(cls, text: str) -> bool:
        text_lower = text.lower()
        return any(term in text_lower for term in cls._FRESHNESS_EVIDENCE)

    @staticmethod
    def _is_trusted_cached_source(source: str, game_name: str = "", text: str = "") -> bool:
        """Use the same gaming-source validation as fresh web results."""
        if not source.lower().startswith(("http://", "https://")):
            return True
        return is_relevant_source(source, game_name, text)

    @classmethod
    def _cache_is_current(cls, metadata: dict) -> bool:
        now = datetime.now(timezone.utc)
        retrieved = parse_source_date(metadata.get("retrieved_at"))
        try:
            ttl = max(0, int(os.getenv("CACHE_FRESHNESS_TTL_SECONDS", "3600")))
        except ValueError:
            logger.warning("Invalid CACHE_FRESHNESS_TTL_SECONDS; using 3600 seconds")
            ttl = 3600
        if not retrieved or not timedelta(0) <= now - retrieved < timedelta(seconds=ttl):
            return False
        source_value = metadata.get("updated_at") or metadata.get("published_at")
        if not source_value:
            return is_trusted_source(metadata.get("source", ""))
        source_date = parse_source_date(source_value)
        return bool(source_date and timedelta(0) <= now - source_date <= cls._SOURCE_FRESHNESS_WINDOW)

    @staticmethod
    def _requested_item(query: str) -> str | None:
        """Recognize short named-item phrases without treating 'new boost' as a name."""
        match = re.search(
            r"\b((?:[\w'-]+\s+){1,5})(boost|skin|weapon|item|mount|pet|staff|sword|rifle|shield|talisman)\b",
            query.lower(),
        )
        if not match:
            return None
        generic = SEARCH_STOPWORDS | {
            "do", "does", "did", "i", "we", "you", "can", "could", "should", "my",
            "get", "obtain", "unlock", "acquire", "earn", "find", "new", "latest",
            "current", "this", "that", "a", "best", "free", "me", "please",
        }
        words = match.group(1).split()
        # Only the contiguous name immediately before the item type is binding.
        name = []
        for word in reversed(words):
            if word in generic:
                break
            name.insert(0, word)
        return " ".join(name + [match.group(2)]) if name else None

    @staticmethod
    def _rerank_scores(query: str, passages: list[str]) -> list[float]:
        rows = [{"id": str(index), "text": passage, "metadata": {}} for index, passage in enumerate(passages)]
        ranked = _get_cache_reranker().rerank(query, rows)
        scores = {row["id"]: float(row["rerank_score"]) for row in ranked}
        return [scores[str(index)] for index in range(len(passages))]

    def _cached_snippets(self, game_name: str, query: str, results: dict) -> list[str]:
        passages = self._candidate_passages(game_name, query, results, cached=True)
        assessment = assess_evidence(game_name, query, passages, needs_current=self._needs_current_status(query))
        if not assessment.complete:
            return []
        result = RetrievalResult(game_name, query, "cache", assessment)
        return [f"{quote}\n   — Source: {p.source}" for quote, p in result.supported_quotes()]

    def _candidate_passages(self, game_name: str, query: str, results: dict, *, cached: bool) -> list[EvidencePassage]:
        """Keep a bounded, diverse evidence pool; relevance alone never authorizes reuse."""
        fresh_query = self._is_freshness_query(query)
        requested_season = re.search(r"\bseason\s+(\d+)\b", query, re.IGNORECASE)
        requested_item = self._requested_item(query)
        acquisition = bool(re.search(r"\b(get|obtain|unlock|acquire|earn)\b", query, re.IGNORECASE))
        item_question = is_item_discovery_query(query) or (requested_item and acquisition)
        expected_game = normalize_game_id(game_name)
        candidates = []
        for doc, distance, meta in zip(
            results["documents"][0], results["distances"][0], results["metadatas"][0],
        ):
            if not doc:
                continue
            meta = meta or {}
            source = meta.get("source", "local cache")
            passage = f"{meta.get('title', '')}\n{doc}"
            if meta.get("game_id", expected_game) != expected_game:
                continue
            if not self._is_trusted_cached_source(source, game_name, passage):
                continue
            if not matches_scope(query, meta.get("title", ""), source, doc):
                continue
            if cached and meta.get("content_kind") in {"snippet", "page_and_snippet"}:
                continue
            if cached and fresh_query and not self._cache_is_current(meta):
                logger.info("Refreshing expired, invalid, or unverified source")
                continue
            if requested_item and not re.search(rf"\b{re.escape(requested_item)}\b", passage, re.IGNORECASE):
                continue
            season = str(meta.get("season", ""))
            if requested_season and season and season != requested_season.group(1):
                continue
            if item_question and (not has_item_reward_evidence(doc) or is_boosting_service_title(meta.get("title", ""))):
                continue
            if fresh_query and not self._has_freshness_evidence(doc):
                continue
            context_limit = 3000 if results.get("retrieval", {}).get("expanded") else 1000
            for window in passage_windows(doc, limit=context_limit):
                # The index can contain a heading by itself (e.g. a video
                # embed). A full-page extraction omits these empty sections.
                if meta.get("content_kind") == "page" and re.fullmatch(r"#{1,6}[ \t]+[^\n]+", window):
                    continue
                if not matches_named_subject(query, window):
                    continue
                passage_id = sha256(f"{source}\n{window}".encode("utf-8")).hexdigest()[:24]
                candidates.append(EvidencePassage(passage_id, window, source, meta.get("title", ""), dict(meta)))
        candidates = list({p.id: p for p in candidates}.values())
        preferred = set(results.get("retrieval", {}).get("preferred_passage_ids", []))
        candidates.sort(key=lambda p: p.id not in preferred)
        if fresh_query and not requested_season:
            seasons = [int(p.metadata['season']) for p in candidates if str(p.metadata.get('season', '')).isdigit()]
            if seasons:
                candidates = [p for p in candidates if not str(p.metadata.get('season', '')).isdigit()
                              or int(p.metadata['season']) == max(seasons)]
        if not candidates:
            return []
        rerank = os.getenv("RETRIEVAL_RERANK", "0")
        if rerank not in ("0", "1"):
            raise ValueError("RETRIEVAL_RERANK must be 0 or 1")
        if rerank == "1":
            limit = int(os.getenv("RETRIEVAL_RERANK_LIMIT", "20"))
            if not 1 <= limit <= 200:
                raise ValueError("RETRIEVAL_RERANK_LIMIT must be between 1 and 200")
            candidates = candidates[:limit]
            try:
                scores = self._rerank_scores(f"{game_name}: {query}", [f"{p.title}\n{p.text}" for p in candidates])
                if len(scores) != len(candidates):
                    raise ValueError("Reranker returned an incomplete ranking")
                candidates = [p for _, p in sorted(zip(scores, candidates), key=lambda pair: pair[0], reverse=True)]
            except Exception as exc:
                logger.warning("Evidence reranker unavailable: %s", type(exc).__name__)
                if cached and not results.get("retrieval", {}).get("managed"):
                    return []
                # Managed/fresh evidence still undergoes source validation and assessment.
        # Previously cited facts must survive both the rerank shortlist and the
        # final assessment budget. They still pass every scope/source gate and
        # are reassessed alongside new evidence, including contradictions.
        candidates.sort(key=lambda p: p.id not in preferred)
        selected = [p for p in candidates if p.id in preferred]
        sources = {p.source for p in selected}
        for passage in candidates:
            if passage.source not in sources:
                selected.append(passage)
                sources.add(passage.source)
        selected.extend(p for p in candidates if p not in selected)
        bounded = []
        characters = 0
        for passage in selected:
            if len(bounded) == self._ASSESSMENT_PASSAGES:
                break
            if characters + len(passage.text) > self._ASSESSMENT_CHAR_BUDGET:
                continue
            bounded.append(passage)
            characters += len(passage.text)
        # Ranking determines inclusion. When all evidence comes from one
        # indexed page, present its instructions in the author's order.
        if (cached and len({p.source for p in bounded}) == 1
                and all(p.metadata.get("content_kind") == "page"
                        and type(p.metadata.get("chunk_index")) is int for p in bounded)):
            bounded.sort(key=lambda p: p.metadata["chunk_index"])
        results.setdefault("retrieval", {})["assessment_budget"] = {
            "character_limit": self._ASSESSMENT_CHAR_BUDGET, "selected_characters": characters,
            "selected_passages": len(bounded), "omitted_passages": len(candidates) - len(bounded),
            "preserved_passage_ids": [p.id for p in bounded if p.id in preferred],
        }
        return bounded

    def _get_collection(self, collection_name: str):
        """Create new cosine collections; preserve existing geometry and data."""
        existing_names = {
            collection.name for collection in self._chroma_client.list_collections()
        }
        if collection_name not in existing_names:
            return self._chroma_client.create_collection(
                name=collection_name,
                embedding_function=self._embeddings,
                metadata={"hnsw:space": self._CHROMA_DISTANCE_SPACE},
            )

        collection = self._chroma_client.get_collection(
            name=collection_name,
            embedding_function=self._embeddings,
        )
        # Geometry changes require an explicit new-index rebuild. Ordinary reads
        # must never replace an entire collection or pretend that swap is atomic.
        return collection

    def _run(self, game_name: str, query: str) -> str:
        """Retain the CrewAI string interface over structured retrieval."""
        return self.search(game_name, query).context()

    @staticmethod
    def _correction_query(query: str, assessment: EvidenceAssessment) -> str | None:
        """Target one unresolved requirement while retaining the full game/scope question."""
        if assessment.error or not assessment.decision:
            return None
        if any(r.status == "conflicting" for r in assessment.decision.requirements):
            return None
        missing = [r.question.strip() for r in assessment.decision.requirements if r.status == "missing"]
        return f"{query}\nSpecifically find evidence for: {missing[0]}" if missing else None

    def search(self, game_name: str, query: str) -> RetrievalResult:
        """Keep the authoritative question independent of all discovery hints."""
        trace = SearchTrace()
        try:
            with search_budget():
                result = self._search(game_name, query, trace)
        except Exception as exc:
            logger.error("Retrieval unavailable: %s", type(exc).__name__)
            result = RetrievalResult(game_name, query, "none", EvidenceAssessment([],
                needs_current=self._needs_current_status(query), error=type(exc).__name__,
                diagnostics={"stage":"retrieval", "error_class":type(exc).__name__}))
        trace.finish(result, logger)
        return result

    def _retrieve(self, game_id, plan, mode, expand, trace):
        """Read the latest registry generation on every pass, including after publishing."""
        remaining(1)
        started = time.monotonic()
        name = "game_" + game_id
        exists = name in {c.name for c in self._chroma_client.list_collections()}
        index = None
        if self._registry_path and (Path(self._registry_path).exists()
                                   or Path(self._registry_path + ".initialized").exists()):
            index = self._document_index(game_id)
        managed = index is not None and index.has_documents()
        if not exists and not managed:
            trace.data["retrievals"].append({"candidates":0, "mode":mode, "ms":round((time.monotonic()-started)*1000)})
            return None
        collection = self._get_collection(name)
        rank_constant = int(os.getenv("RETRIEVAL_RRF_K", "60"))
        limit = int(os.getenv("RETRIEVAL_FUSED_LIMIT", "40"))
        if managed:
            from rpgagents.tools.retrieval import HybridRetriever, RetrievalConfig
            config = RetrievalConfig(dense_limit=int(os.getenv("RETRIEVAL_VECTOR_LIMIT", "30")),
                lexical_limit=int(os.getenv("RETRIEVAL_LEXICAL_LIMIT", "30")), fused_limit=limit,
                result_limit=limit, rrf_k=rank_constant, rerank=False)
            generation = index.snapshot_key()

            def lookup(text):
                retriever = HybridRetriever(collection, index.records, config, snapshot_key=index.snapshot_key)
                rows = retriever.search(text, mode=mode)
                return {"ids":[[r["id"] for r in rows]], "documents":[[r["text"] for r in rows]],
                        "metadatas":[[r["metadata"] for r in rows]], "distances":[[r.get("distance") for r in rows]],
                        "retrieval":dict(retriever.last_diagnostics, managed=True, expanded=False)}
        else:
            def lookup(text):
                data = hybrid_candidates(collection, text, limit=self._CACHE_CANDIDATES,
                                         mode=mode, expand=expand, rrf_k=rank_constant)
                data.setdefault("retrieval", {}).update(managed=False, lifecycle="legacy_unmanaged")
                return data
        results = retrieve_variants(lookup, plan.variants, rank_constant, limit)
        if managed and generation != index.snapshot_key():
            raise RuntimeError("Document generation changed during retrieval")
        info = results["retrieval"]
        trace.data["retrievals"].append({
            "mode": mode, "managed": managed, "candidates": len(results["documents"][0]),
            "variant_failed": bool(info.get("variant_error")),
            "dense_failed": bool(info.get("dense_error") or info.get("variant_retrieval", {}).get("dense_error")),
            "ms": round((time.monotonic() - started) * 1000),
        })
        return results

    def _publish(self, game_id, rows, event):
        """A write failure is observable, but fresh evidence can still be assessed."""
        accepted = []
        index = self._document_index(game_id) if self._registry_path and rows else None
        for source, text, meta, durable in rows:
            remaining(1)
            if index and index.retired(source):
                event["rejected"]["retired"] = event["rejected"].get("retired",0) + 1
                continue
            if durable:
                try:
                    if index:
                        if not index.publish_page(source, text, meta):
                            continue
                    else:
                        status = self.index_documents(game_id, [text], [source], [meta])
                        if not isinstance(status, str) or not status.startswith("Indexed"):
                            raise RuntimeError("Legacy indexing failed")
                    event["indexed"] += 1
                except Exception as exc:
                    event["index_failures"] += 1
                    logger.warning("Page write unverified: %s", type(exc).__name__)
            else:
                event["temporary"] += 1
            accepted.append((source, text, meta))
        return accepted

    def _search(self, game, query, trace):
        mode = os.getenv("RETRIEVAL_MODE", "hybrid")
        parents = os.getenv("RETRIEVAL_PARENT_CONTEXT", "1")
        rounds = int(os.getenv("RETRIEVAL_MAX_WEB_ROUNDS", "2"))
        if mode not in ("dense","vector","bm25","hybrid") or parents not in ("0","1") or rounds not in (1,2):
            raise ValueError("Invalid retrieval configuration")
        plan = plan_query(game, query)
        trace.planned(plan)
        if plan.clarification:
            return RetrievalResult(game, query, "none", EvidenceAssessment([], diagnostics={
                "clarification": plan.clarification}))
        game_id = normalize_game_id(game)
        expand = parents == "1"
        needs_current = self._needs_current_status(query)
        self._ingest_local_files(game_id)
        history = SourceHistory(game_id)
        web_rounds = []
        assessment = EvidenceAssessment([], needs_current=needs_current)
        discovery = {}

        def assess(passages):
            remaining(1)
            started = time.monotonic()
            response = assess_evidence(game, query, passages, needs_current=needs_current)
            trace.assessed(response, time.monotonic()-started)
            return response

        def finish(route):
            assessment.diagnostics.update(retrieval=discovery, web_rounds=web_rounds)
            result = RetrievalResult(game, query, route, assessment)
            if assessment.complete:
                for source in {p.source for _, p in result.supported_quotes()}:
                    history.observe(source, "citation")
            history.save()
            return result

        results = self._retrieve(game_id, plan, mode, expand, trace)
        if results:
            discovery = results["retrieval"]
            cached = self._candidate_passages(game, query, results, cached=True)
            if cached:
                assessment = assess(cached)
                if assessment.error:
                    return finish("none")
                if assessment.complete:
                    return finish("cache")

        from rpgagents.tools.web_search_tool import WebSearchTool
        web = WebSearchTool()
        alternative = plan.variants[-1] if plan.rewrite == "accepted" else plan.original
        web.configure(history, alternative if alternative != plan.normalized else None)
        search_query = self._correction_query(plan.normalized, assessment) or plan.normalized
        seen = {}
        for number in range(1, rounds + 1):
            remaining(1)
            event = {"round": number, "indexed": 0, "index_failures": 0, "temporary": 0, "reretrieved": False}
            trace.data["web"].append(event)
            started = time.monotonic()
            results = web.search(game, search_query)
            event.update(found=len(results), ms=round((time.monotonic() - started) * 1000))
            detail = {"query": search_query, "sources": [r["href"] for r in results if r.get("href")]}
            web_rounds.append(detail)
            admitted = admit_results(results, game, plan, seen, event)
            fresh = self._publish(game_id, admitted, event)
            detail.update(event)
            if not fresh:
                event["stop"] = "unavailable" if web.unavailable else "no_new_evidence"
                detail.update(event)
                if web.unavailable and not RetrievalResult(game, query, "web", assessment).supported_quotes():
                    assessment = EvidenceAssessment([], needs_current=needs_current, error="WebSearchUnavailable",
                                                    diagnostics={"stage":"retrieval"})
                break

            updated = None
            for source, _, meta in fresh:
                if meta.get("content_kind") == "page":
                    history.observe(source, "page")
            if event["indexed"]:
                updated = self._retrieve(game_id, plan, mode, expand, trace)
                event["reretrieved"] = True
                detail.update(event)
                if updated:
                    detail["retrieval"] = updated["retrieval"]
            combined = combine_evidence(
                game_id, fresh, updated, assessment, expand=expand,
                current_filter=self._cache_is_current if self._is_freshness_query(query) else None,
            )
            selected = self._candidate_passages(game, query, combined, cached=False)
            detail["selection"] = combined["retrieval"]
            if not selected:
                assessment = EvidenceAssessment([], needs_current=needs_current)
                break
            if evidence_identity(selected) == evidence_identity(assessment.passages):
                event["stop"] = detail["stop"] = "unchanged_passages"
                break
            assessment = assess(selected)
            if assessment.error:
                return finish("none")
            if assessment.complete:
                break
            search_query = self._correction_query(plan.normalized, assessment)
            if not search_query:
                break
        return finish("web")

    def _document_index(self, game_id: str):
        from rpgagents.tools.document_index import DocumentIndex
        if not self._registry_path:
            raise ValueError("Document registry is not configured")
        game_id = normalize_game_id(game_id)
        if game_id not in self._indexes:
            self._indexes[game_id] = DocumentIndex(self._registry_path, self._get_collection(f"game_{game_id}"), game_id)
        return self._indexes[game_id]

    def delete_document(self, game_id: str, source: str) -> bool:
        """Tombstone registry state before deleting vectors; failures remain reconcilable."""
        return self._document_index(game_id).delete(source)

    def refresh_documents(self, game_id: str, documents: list[dict], *, max_documents=100, delete_missing=False):
        return self._document_index(game_id).refresh(documents, max_documents=max_documents, delete_missing=delete_missing)

    def _ingest_local_files(self, game_id: str):
        """Discover unmanaged raw files; explicit lifecycle operations own known sources."""
        import glob
        from itertools import islice
        
        # A game name must not select an arbitrary path or glob outside data/raw.
        if game_id in {".", ".."} or re.search(r"[\\/:*?\[\]\x00]", game_id):
            return
        project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..'))
        raw_data_dir = os.path.join(project_root, 'data', 'raw', game_id)
        
        if not os.path.exists(raw_data_dir):
            return

        txt_files = list(islice(glob.iglob(os.path.join(raw_data_dir, "*.txt")), 101))
        if not txt_files:
            return
        if len(txt_files) > 100:
            logger.warning("Skipping implicit ingestion above 100 files; use bounded explicit refresh")
            return
        index = self._document_index(game_id) if self._registry_path else None

        logger.info(f"Found {len(txt_files)} local text files for '{game_id}'. Ingesting...")
        
        documents = []
        sources = []
        
        for txt_file in txt_files:
            source = os.path.basename(txt_file)
            if index is not None and index.has_source(source):
                continue
            try:
                with open(txt_file, 'r', encoding='utf-8') as f:
                    content = f.read(1_000_001).replace('\r', '')
                    if len(content) > 1_000_000:
                        raise ValueError("Raw document exceeds character bound")
                    if content.strip():
                        documents.append(content)
                        sources.append(source)
            except Exception as e:
                logger.error(f"Error reading {txt_file}: {e}")

        if documents:
            if index is not None:
                discovered = sum(index.upsert_if_unknown(source, document) is not None
                                 for source, document in zip(sources, documents))
                logger.info("Discovered %s previously unmanaged local sources", discovered)
            else:
                result = self.index_documents(game_id, documents, sources)
                logger.info("Local ingestion result: %s", result)

    def index_documents(self, game_id: str, documents: list[str], sources: list[str], metadatas: list[dict] | None = None) -> str:
        """Index documents for a game (for caching web results)"""
        try:
            game_id = normalize_game_id(game_id)
            collection_name = f"game_{game_id}"

            if len(documents) != len(sources) or (metadatas is not None and len(metadatas) != len(documents)):
                raise ValueError("Documents, sources and metadata must have equal lengths")
            if len(documents) > 100:
                raise ValueError("Refresh exceeds the 100-document operation bound")
            if self._registry_path:
                index = self._document_index(game_id)
                document_ids = set()
                for position, (document, source) in enumerate(zip(documents, sources)):
                    document_ids.add(index.upsert(source, document, metadatas[position] if metadatas else None))
                count = sum(row["document_id"] in document_ids for row in index.records())
                return f"Indexed {count} chunks for '{game_id}'"

            # Get or create collection
            collection = self._get_collection(collection_name)

            total_chunks = 0
            for document_index, (doc, source) in enumerate(zip(documents, sources)):
                source_id = sha256(source.encode("utf-8")).hexdigest()[:24]
                contextual = document_chunks(doc, source_id)
                chunks = [text for text, _ in contextual]
                if not chunks:
                    continue
                ids = [f"{game_id}_{source_id}_{j}" for j in range(len(chunks))]
                previous = collection.get(where={"source": source}, include=["metadatas"])["ids"]
                metadata = dict(metadatas[document_index]) if metadatas else {}
                metadata.update({"source": source, "game_id": game_id})
                collection.upsert(
                    documents=chunks, metadatas=[dict(metadata, **context, chunk_index=j, chunk_count=len(chunks))
                                                 for j, (_, context) in enumerate(contextual)], ids=ids,
                )
                obsolete = [old_id for old_id in previous if old_id not in ids]
                if obsolete:
                    collection.delete(ids=obsolete)
                total_chunks += len(chunks)

            return f"Indexed {total_chunks} chunks for '{game_id}'"

        except Exception as e:
            logger.error(f"Indexing error: {e}")
            return f"Error indexing: {str(e)}"
