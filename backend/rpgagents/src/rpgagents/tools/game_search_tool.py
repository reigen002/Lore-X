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
from typing import ClassVar
from uuid import uuid4

from rpgagents.chroma_path import get_chroma_db_path
from rpgagents.tools.evidence import (
    matches_named_subject, matches_scope, passage_windows,
)
from rpgagents.tools.answer_evidence import (
    EvidenceAssessment, EvidencePassage, RetrievalResult, assess_evidence,
)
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
    from sentence_transformers import CrossEncoder
    from torch.nn import Identity

    return CrossEncoder(
        "cross-encoder/ms-marco-MiniLM-L6-v2", device="cpu",
        max_length=512, activation_fn=Identity(),
    )


class GameSearchInput(BaseModel):
    game_name: str = Field(description="Full game name (e.g., 'Hollow Knight', 'Elden Ring')")
    query: str = Field(description="Search query about game mechanics, items, locations, etc.")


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

    def __init__(self, **data):
        super().__init__(**data)

        # Initialize ChromaDB
        db_path = get_chroma_db_path()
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

        for collection in list(self._chroma_client.list_collections()):
            self._get_collection(collection.name)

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
        scores = _get_cache_reranker().predict(
            [(query, passage) for passage in passages], show_progress_bar=False,
        )
        return [float(score) for score in scores]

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
        expected_game = game_name.lower().replace(" ", "_").replace("-", "_")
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
            for window in passage_windows(doc):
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
        try:
            scores = self._rerank_scores(f"{game_name}: {query}", [f"{p.title}\n{p.text}" for p in candidates])
            if len(scores) != len(candidates):
                raise ValueError("Reranker returned an incomplete ranking")
            candidates = [p for _, p in sorted(zip(scores, candidates), key=lambda pair: pair[0], reverse=True)]
        except Exception as exc:
            logger.warning("Evidence reranker unavailable: %s", exc)
            if cached:
                return []
            # Fresh candidates still need assessment if local ranking fails.
        selected = []
        sources = set()
        for passage in candidates:
            if passage.source not in sources:
                selected.append(passage)
                sources.add(passage.source)
        selected.extend(p for p in candidates if p not in selected)
        return selected[:self._ASSESSMENT_PASSAGES]

    def _get_collection(self, collection_name: str):
        """Return a cosine-distance collection, migrating legacy collections once."""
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
        if collection.metadata and collection.metadata.get(
            "hnsw:space"
        ) == self._CHROMA_DISTANCE_SPACE:
            return collection

        logger.info(
            f"Migrating '{collection_name}' to "
            f"{self._CHROMA_DISTANCE_SPACE} distance"
        )
        data = collection.get(include=["documents", "metadatas"])
        temporary_name = f"{collection_name}_cosine_{uuid4().hex[:8]}"
        migrated = self._chroma_client.create_collection(
            name=temporary_name,
            embedding_function=self._embeddings,
            metadata={"hnsw:space": self._CHROMA_DISTANCE_SPACE},
        )
        if data["ids"]:
            migrated.add(
                ids=data["ids"],
                documents=data["documents"],
                metadatas=data["metadatas"],
            )

        self._chroma_client.delete_collection(collection_name)
        replacement = self._chroma_client.get_or_create_collection(
            name=collection_name,
            embedding_function=self._embeddings,
            metadata={"hnsw:space": self._CHROMA_DISTANCE_SPACE},
        )
        migrated_data = migrated.get(include=["documents", "metadatas"])
        if migrated_data["ids"]:
            replacement.add(
                ids=migrated_data["ids"],
                documents=migrated_data["documents"],
                metadatas=migrated_data["metadatas"],
            )
        self._chroma_client.delete_collection(temporary_name)
        return replacement

    def _run(self, game_name: str, query: str) -> str:
        """Retain the CrewAI string interface over structured retrieval."""
        return self.search(game_name, query).context()

    def search(self, game_name: str, query: str) -> RetrievalResult:
        """Assess cached evidence, search once if incomplete, and reassess combined support."""
        needs_current = self._needs_current_status(query)
        cached_passages = []
        assessment = EvidenceAssessment([], needs_current=needs_current)
        try:
            # Normalize to get game_id
            game_id = game_name
            normalized_game_id = game_id.lower().replace(" ", "_").replace("-", "_")
            
            # 0. AUTO-INGEST LOCAL FILES
            # Check if there are any new local files to ingest before searching
            self._ingest_local_files(normalized_game_id)
            
            collection_name = f"game_{normalized_game_id}"

            # Check if collection exists
            existing_collections = [c.name for c in self._chroma_client.list_collections()]
            
            # Helper to perform the vector search
            def perform_search(coll_name):
                collection = self._get_collection(coll_name)
                count = collection.count()
                if not count:
                    return {"documents": [[]], "metadatas": [[]], "distances": [[]]}
                result = collection.query(
                    query_texts=[query],
                    n_results=min(self._CACHE_CANDIDATES, count),
                    include=["documents", "metadatas", "distances"]
                )
                if result['distances'] and result['distances'][0]:
                    logger.info(f"🔍 Search Distances: {result['distances'][0]}")
                return result

            if collection_name in existing_collections:
                results = perform_search(collection_name)
                cached_passages = self._candidate_passages(game_name, query, results, cached=True)
                assessment = assess_evidence(game_name, query, cached_passages, needs_current=needs_current)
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

            web_results = web_tool.search(game_id, search_query)
            
            if not web_results:
                return RetrievalResult(game_name, query, "web", assessment)

            # Index the found results
            docs_to_index = [r['content'] for r in web_results]
            sources_to_index = [r['href'] for r in web_results]
            
            logger.info(f"Indexing {len(docs_to_index)} new documents for {normalized_game_id}")
            metadata_to_index = [
                {key: result[key] for key in ("title", "retrieved_at", "published_at", "updated_at", "season", "content_kind") if result.get(key)}
                for result in web_results
            ]
            self.index_documents(normalized_game_id, docs_to_index, sources_to_index, metadata_to_index)

            # Use the same evidence selection for fresh sources and cache hits.
            # Score these new documents directly instead of re-querying old data.
            # Never retain older text from a source that was just refreshed.
            retained = [p for p in cached_passages if p.source not in sources_to_index]
            documents = docs_to_index + [p.text for p in retained]
            metadata = [dict(meta, source=source, game_id=normalized_game_id)
                        for meta, source in zip(metadata_to_index, sources_to_index)] + [p.metadata for p in retained]
            combined_results = {"documents": [documents], "distances": [[0.0] * len(documents)], "metadatas": [metadata]}
            passages = self._candidate_passages(game_name, query, combined_results, cached=False)
            assessment = assess_evidence(game_name, query, passages, needs_current=needs_current)
            return RetrievalResult(game_name, query, "web", assessment)

        except Exception as e:
            logger.error("Retrieval unavailable: %s", type(e).__name__)
            return RetrievalResult(game_name, query, "none", EvidenceAssessment([], needs_current=needs_current, error=type(e).__name__))

    def _ingest_local_files(self, game_id: str):
        """Scan data/raw/{game_id} for .txt files and ingest them."""
        import glob
        
        # Paths
        project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..'))
        raw_data_dir = os.path.join(project_root, 'data', 'raw', game_id)
        
        if not os.path.exists(raw_data_dir):
            return

        txt_files = glob.glob(os.path.join(raw_data_dir, "*.txt"))
        if not txt_files:
            return

        logger.info(f"Found {len(txt_files)} local text files for '{game_id}'. Ingesting...")
        
        documents = []
        sources = []
        
        for txt_file in txt_files:
            try:
                with open(txt_file, 'r', encoding='utf-8') as f:
                    content = f.read().replace('\r', '')
                    if content.strip():
                        documents.append(content)
                        sources.append(os.path.basename(txt_file))
            except Exception as e:
                logger.error(f"Error reading {txt_file}: {e}")

        if documents:
            self.index_documents(game_id, documents, sources)
            logger.info(f"Successfully ingested local files: {sources}")

    def index_documents(self, game_id: str, documents: list[str], sources: list[str], metadatas: list[dict] | None = None) -> str:
        """Index documents for a game (for caching web results)"""
        try:
            game_id = game_id.lower().replace(" ", "_").replace("-", "_")
            collection_name = f"game_{game_id}"

            # Get or create collection
            collection = self._get_collection(collection_name)

            total_chunks = 0
            for document_index, (doc, source) in enumerate(zip(documents, sources)):
                chunks = [p for p in passage_windows(doc) if p.strip()]
                if not chunks:
                    continue
                source_id = sha256(source.encode("utf-8")).hexdigest()[:24]
                ids = [f"{game_id}_{source_id}_{j}" for j in range(len(chunks))]
                previous = collection.get(where={"source": source}, include=["metadatas"])["ids"]
                metadata = dict(metadatas[document_index]) if metadatas else {}
                metadata.update({"source": source, "game_id": game_id})
                collection.upsert(
                    documents=chunks, metadatas=[metadata.copy() for _ in chunks], ids=ids,
                )
                obsolete = [old_id for old_id in previous if old_id not in ids]
                if obsolete:
                    collection.delete(ids=obsolete)
                total_chunks += len(chunks)

            return f"Indexed {total_chunks} chunks for '{game_id}'"

        except Exception as e:
            logger.error(f"Indexing error: {e}")
            return f"Error indexing: {str(e)}"
