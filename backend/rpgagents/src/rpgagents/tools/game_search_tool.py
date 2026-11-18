"""Local game documentation search tool with optional caching"""
from crewai.tools import BaseTool
from pydantic import BaseModel, Field, PrivateAttr
from datetime import datetime, timedelta, timezone
import chromadb
import os
import logging
import re
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from typing import ClassVar

from rpgagents.chroma_path import get_chroma_db_path, get_document_registry_path
from rpgagents.tools.document_index import canonical_source, normalize_game_id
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
        return [f"{quote}\n   — Source: {p.source}" for quote, p in result._supported_quotes()]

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
            if cached and fresh_query and not self._cache_is_current(meta):
                logger.info("Refreshing expired, invalid, or unverified source: %s", source)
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
                if not matches_named_subject(query, window):
                    continue
                passage_id = sha256(f"{source}\n{window}".encode("utf-8")).hexdigest()[:24]
                candidates.append(EvidencePassage(passage_id, window, source, meta.get("title", ""), dict(meta)))
        candidates = list({p.id: p for p in candidates}.values())
        if fresh_query and not requested_season:
            seasons = [int(p.metadata['season']) for p in candidates if str(p.metadata.get('season', '')).isdigit()]
            if seasons:
                candidates = [p for p in candidates if not str(p.metadata.get('season', '')).isdigit()
                              or int(p.metadata['season']) == max(seasons)]
        if not candidates:
            return []
        rerank = os.getenv("RETRIEVAL_RERANK", "1")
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
        selected = []
        sources = set()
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
        results.setdefault("retrieval", {})["assessment_budget"] = {
            "character_limit": self._ASSESSMENT_CHAR_BUDGET, "selected_characters": characters,
            "selected_passages": len(bounded), "omitted_passages": len(candidates) - len(bounded),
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
        """Assess cache, then use bounded web rounds for explicit missing evidence."""
        needs_current = self._needs_current_status(query)
        cached_passages = []
        assessment = EvidenceAssessment([], needs_current=needs_current)
        try:
            retrieval_mode = os.getenv("RETRIEVAL_MODE", "hybrid")
            parent_setting = os.getenv("RETRIEVAL_PARENT_CONTEXT", "1")
            if retrieval_mode not in ("dense", "vector", "bm25", "hybrid") or parent_setting not in ("0", "1"):
                raise ValueError("Invalid retrieval mode or parent-context setting")
            expand_context = parent_setting == "1"
            max_web_rounds = int(os.getenv("RETRIEVAL_MAX_WEB_ROUNDS", "2"))
            if max_web_rounds not in (1, 2):
                raise ValueError("RETRIEVAL_MAX_WEB_ROUNDS must be 1 or 2")
            discovery = {}
            web_rounds = []

            def attach_trace():
                assessment.diagnostics = {**(getattr(assessment, "diagnostics", None) or {}),
                                          "retrieval": discovery, "web_rounds": list(web_rounds)}
            # Normalize to get game_id
            game_id = game_name
            normalized_game_id = normalize_game_id(game_id)
            
            # 0. AUTO-INGEST LOCAL FILES
            # Check if there are any new local files to ingest before searching
            self._ingest_local_files(normalized_game_id)
            
            collection_name = f"game_{normalized_game_id}"

            # Check if collection exists
            existing_collections = [c.name for c in self._chroma_client.list_collections()]
            
            # Both discovery channels read the same collection and source records.
            def perform_search(coll_name):
                collection = self._get_collection(coll_name)
                if self._registry_path and (Path(self._registry_path).exists()
                                           or Path(self._registry_path + ".initialized").exists()):
                    index = self._document_index(normalized_game_id)
                    if index.has_documents():
                        from rpgagents.tools.retrieval import HybridRetriever, RetrievalConfig
                        fused_limit = int(os.getenv("RETRIEVAL_FUSED_LIMIT", "40"))
                        config = RetrievalConfig(
                            dense_limit=int(os.getenv("RETRIEVAL_VECTOR_LIMIT", "30")),
                            lexical_limit=int(os.getenv("RETRIEVAL_LEXICAL_LIMIT", "30")),
                            fused_limit=fused_limit, result_limit=fused_limit,
                            rrf_k=int(os.getenv("RETRIEVAL_RRF_K", "60")), rerank=False,
                        )
                        retriever = HybridRetriever(collection, index.records, config)
                        rows = retriever.search(query, mode=retrieval_mode)
                        return {"ids": [[row["id"] for row in rows]],
                            "documents": [[row["text"] for row in rows]],
                            "metadatas": [[row["metadata"] for row in rows]],
                            "distances": [[row.get("distance") for row in rows]],
                            "retrieval": {**retriever.last_diagnostics, "managed": True, "expanded": False}}
                legacy = hybrid_candidates(
                    collection, query, limit=self._CACHE_CANDIDATES,
                    mode=retrieval_mode, expand=expand_context,
                    rrf_k=float(os.getenv("RETRIEVAL_RRF_K", "60")),
                )
                legacy.setdefault("retrieval", {}).update(managed=False, lifecycle="legacy_unmanaged")
                return legacy

            managed_namespace = False
            if self._registry_path and (Path(self._registry_path).exists()
                                       or Path(self._registry_path + ".initialized").exists()):
                managed_namespace = self._document_index(normalized_game_id).has_documents()
            if collection_name in existing_collections or managed_namespace:
                results = perform_search(collection_name)
                discovery = results.get("retrieval", {})
                cached_passages = self._candidate_passages(game_name, query, results, cached=True)
                assessment = assess_evidence(game_name, query, cached_passages, needs_current=needs_current)
                attach_trace()
                if assessment.error:
                    logger.info("Evidence assessment unavailable; stopping before web fallback")
                    return RetrievalResult(game_name, query, "none", assessment)
                if assessment.complete:
                    logger.info("Returning complete assessed cache evidence")
                    return RetrievalResult(game_name, query, "cache", assessment)
                logger.info("Cached evidence is incomplete; checking web")

            # --- Fallback: No local docs or no results found ---
            # Trigger web search
            logger.info(f"Checking web for '{game_id}'...")
            from rpgagents.tools.web_search_tool import WebSearchTool
            web_tool = WebSearchTool()
            
            # Use the original game_id (which might be "Hollow Knight") for web search
            search_query = query
            query_lower = query.lower()
            is_time_sensitive = any(
                term in query_lower
                for term in ("new ", "latest", "current", "recent", "upcoming")
            )
            asks_about_weapon = any(
                term in query_lower
                for term in ("gun", "weapon", "rifle", "firearm")
            )
            if is_time_sensitive and asks_about_weapon:
                search_query = f"latest {game_name} new weapon gun patch notes"
                if game_name.lower().strip() == "valorant":
                    search_query = (
                        f"site:wiki.playvalorant.com {game_name} "
                        f"new weapon {datetime.now().year}"
                    )
                logger.info(
                    "Using a current weapon-news search query for time-sensitive request: "
                    f"'{search_query}'"
                )

            passages = cached_passages
            for round_index in range(max_web_rounds):
                web_results = web_tool.search(game_id, search_query)
                web_rounds.append({"round": round_index + 1, "query": search_query,
                                   "sources": [r["href"] for r in web_results]})
                if not web_results:
                    break
                docs_to_index = [r["content"] for r in web_results]
                sources_to_index = [canonical_source(r["href"]) for r in web_results]
                metadata_to_index = [
                    {key: result[key] for key in ("title", "retrieved_at", "published_at", "updated_at", "season", "content_kind") if result.get(key)}
                    for result in web_results
                ]
                logger.info("Indexing %s documents, web round %s", len(docs_to_index), round_index + 1)
                self.index_documents(normalized_game_id, docs_to_index, sources_to_index, metadata_to_index)

                # A refreshed URL replaces every older selected passage from that URL.
                retained = [p for p in passages if canonical_source(p.source) not in sources_to_index]
                documents = docs_to_index + [p.text for p in retained]
                metadata = [dict(meta, source=source, game_id=normalized_game_id)
                            for meta, source in zip(metadata_to_index, sources_to_index)] + [p.metadata for p in retained]
                combined_results = {"documents": [documents], "distances": [[None] * len(documents)],
                                    "metadatas": [metadata], "retrieval": {"expanded": expand_context}}
                passages = self._candidate_passages(game_name, query, combined_results, cached=False)
                web_rounds[-1]["selection"] = combined_results["retrieval"]
                assessment = assess_evidence(game_name, query, passages, needs_current=needs_current)
                attach_trace()
                if assessment.error:
                    return RetrievalResult(game_name, query, "none", assessment)
                if assessment.complete:
                    break
                search_query = self._correction_query(query, assessment)
                if not search_query:
                    break
            attach_trace()
            return RetrievalResult(game_name, query, "web", assessment)

        except Exception as e:
            logger.exception("Retrieval unavailable: %s", type(e).__name__)
            return RetrievalResult(game_name, query, "none", EvidenceAssessment([], needs_current=needs_current,
                error=type(e).__name__, diagnostics={"stage": "retrieval", "error_class": type(e).__name__}))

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
        
        # Paths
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
