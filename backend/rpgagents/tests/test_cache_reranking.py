from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
import os
import unittest
from unittest.mock import MagicMock, patch

from rpgagents.tools.answer_evidence import EvidenceAssessment, validate_assessment
from rpgagents.tools.game_search_tool import GameSearchTool
from rpgagents.tools.web_search_tool import WebSearchTool


QUERY = "How do I get the Dev Boost in the latest season?"
SOURCE = "https://www.epicgames.com/help/rocket-league/dev-boost"
DOCUMENT = "Dev Boost is now a free Tier 99 reward in the Season 24 Rocket Pass. Players earn it by leveling the pass; winning against a developer no longer grants it."


class CacheRerankingTests(unittest.TestCase):
    def setUp(self):
        client = MagicMock()
        self.collection = client.get_collection.return_value
        self.collection.metadata = {"hnsw:space": "cosine"}
        self.collection.count.return_value = 50
        client.list_collections.return_value = [SimpleNamespace(name="game_rocket_league")]
        for p in (
            patch("chromadb.PersistentClient", return_value=client),
            patch("chromadb.utils.embedding_functions.SentenceTransformerEmbeddingFunction", return_value=None),
            patch.dict(os.environ, {"CACHE_FRESHNESS_TTL_SECONDS": "3600"}),
        ):
            p.start()
            self.addCleanup(p.stop)
        self.tool = GameSearchTool()
        self.tool._registry_path = None  # Explicit legacy-cache fixture; managed storage has separate integration tests.
        self.meta = {"source": SOURCE, "game_id": "rocket_league", "season": "24", "title": "How to obtain Dev Boost in Rocket League?", "retrieved_at": (datetime.now(timezone.utc) - timedelta(minutes=5)).isoformat()}

    def answer(self, documents=None, metadatas=None, distances=None, scores=None, query=QUERY,
               rank_error=None, current_supported=True, assessment_error=None):
        documents = documents or [DOCUMENT]
        self.collection.query.return_value = {
            "documents": [documents], "metadatas": [metadatas or [self.meta]],
            "distances": [distances or [0.416]],
        }
        def score_passages(query, passages):
            if rank_error:
                raise rank_error
            # Fresh results now use the ranker too. Keep the web refresh relevant
            # while assigning the requested test scores to cached documents.
            return [5.0 if "WEB REFRESH:" in passage else next(
                (score for doc, score in zip(documents, scores or [5.0] * len(documents))
                 if " ".join(doc.split()) in " ".join(passage.split())), 5.0,
            ) for passage in passages]
        self.assessed = []

        def assess(game, query, passages, *, needs_current=False):
            self.assessed.append(passages)
            if not passages or assessment_error:
                return EvidenceAssessment(passages, needs_current=needs_current, error=assessment_error)
            # Explicit provider fixture: the supplied passages are supported. This
            # tests routing and metadata policy, not the model's semantic accuracy.
            return validate_assessment({
                "fully_answers": True, "current_status_supported": current_supported,
                "requirements": [{"question": query, "status": "supported", "evidence": [
                    {"passage_id": p.id, "quote": p.text} for p in passages
                ]}],
            }, passages, needs_current=needs_current)

        # Model I/O is mocked; metadata/identity/intent validation and routing are real.
        with patch.dict("os.environ", {"RETRIEVAL_RERANK": "1"}), patch.object(
            GameSearchTool, "_rerank_scores", side_effect=score_passages
        ) as rank, patch.object(
            GameSearchTool, "_ingest_local_files"
        ), patch.object(GameSearchTool, "index_documents"), patch.object(
            WebSearchTool, "search", return_value=[{"href": SOURCE, "content": "WEB REFRESH: " + DOCUMENT}]
        ) as web, patch("rpgagents.tools.game_search_tool.assess_evidence", side_effect=assess):
            answer = self.tool._run("rocket league", query)
        return answer, web.call_count, rank

    def test_assessed_complete_paraphrase_reuses_recent_official_evidence(self):
        answer, calls, rank = self.answer()
        self.assertIn("from local cache", answer)
        self.assertEqual(calls, 0)
        self.assertTrue(rank.called)
        self.assertEqual(self.collection.query.call_args.kwargs["n_results"], 30)

    def test_assessed_complete_evidence_reuses_cache_below_old_score_cutoff(self):
        answer, calls, _ = self.answer(distances=[0.1], scores=[1.94])
        self.assertEqual(calls, 0)
        self.assertIn("from local cache", answer)

    def test_recent_source_without_verified_current_status_refreshes(self):
        answer, calls, _ = self.answer(current_supported=False)
        self.assertEqual(calls, 1)
        self.assertIn("Latest season/status is not independently verified", answer)

    def test_assessor_failure_never_certifies_a_cache_hit(self):
        answer, calls, _ = self.answer(assessment_error="TimeoutError")
        self.assertEqual(calls, 0)
        self.assertNotIn("from local cache", answer)
        self.assertNotIn(DOCUMENT, answer)

    def test_model_failure_falls_back_to_web(self):
        self.assertEqual(self.answer(rank_error=RuntimeError("ranker unavailable"))[1], 1)

    def test_expired_invalid_and_untrusted_undated_evidence_refreshes(self):
        for changes in (
            {"retrieved_at": (datetime.now(timezone.utc) - timedelta(minutes=61)).isoformat()},
            {"retrieved_at": "invalid"},
            {"retrieved_at": (datetime.now(timezone.utc) + timedelta(minutes=1)).isoformat()},
            {"source": "https://example.com/rocket-league/dev-boost"},
        ):
            with self.subTest(changes=changes):
                self.assertEqual(self.answer(metadatas=[self.meta | changes])[1], 1)

    def test_wrong_item_game_and_explicit_season_cannot_pass_high_rerank_score(self):
        cases = (
            {"query": "How do I get the Alpha Boost in the latest season?"},
            {"query": "How do I get the Dev Boost in Season 25?"},
            {"metadatas": [self.meta | {"game_id": "elden_ring"}]},
        )
        for case in cases:
            with self.subTest(case=case):
                self.assertEqual(self.answer(distances=[0.1], scores=[9.0], **case)[1], 1)

    def test_obtaining_item_does_not_accept_boost_setting(self):
        setting = "Dev Boost audio settings were added in Season 24. Open the settings menu to change the boost sound and training boost amount slider."
        self.assertEqual(self.answer(documents=[setting], distances=[0.1], scores=[9.0])[1], 1)

    def test_known_newer_season_excludes_older_season_even_with_higher_score(self):
        older = DOCUMENT.replace("Season 24", "Season 23")
        answer, calls, _ = self.answer(documents=[older, DOCUMENT], metadatas=[self.meta | {"season": "23"}, self.meta], distances=[0.1, 0.416], scores=[9.0, 5.0])
        self.assertEqual(calls, 0)
        self.assertIn("Season 24", answer)
        self.assertNotIn("Season 23", answer)

    def test_freshness_ttl_is_configurable(self):
        with patch.dict(os.environ, {"CACHE_FRESHNESS_TTL_SECONDS": "60"}):
            self.assertEqual(self.answer()[1], 1)


if __name__ == "__main__":
    unittest.main()
