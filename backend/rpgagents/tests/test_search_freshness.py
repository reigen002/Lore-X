from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

from rpgagents.tools.answer_evidence import EvidenceAssessment, EvidencePassage, RetrievalResult, validate_assessment
from rpgagents.tools.game_search_tool import GameSearchTool
from rpgagents.tools.web_search_tool import WebSearchTool


SOURCE = "https://www.rocketleague.com/news/season-24"
QUERY = "what is the new boost latset season"
CONTENT = (
    "Rocket League Season 24 introduces the Neon Trail boost in its Rocket Pass. "
    "Players can unlock this cosmetic by progressing through the pass. "
    "The announcement describes the season rewards and their unlock requirements. "
    "These details apply to Season 24 rather than establishing which season is latest."
)


class WebFreshnessTests(unittest.TestCase):
    def search_fixture(self, html, body="Season 24 has a new Rocket Pass and more."):
        candidate = {"title": "Rocket League heads to Season 24", "href": SOURCE, "body": body}
        response = SimpleNamespace(status_code=200, content=html.encode())
        with patch.object(WebSearchTool, "_search_with_serper", return_value=[candidate]), patch.object(
            WebSearchTool, "_search_with_duckduckgo", return_value=[]
        ), patch("rpgagents.tools.web_search_tool.requests.get", return_value=response):
            return WebSearchTool().search("rocket league", QUERY)

    def test_season_announcement_reaches_extraction_without_year_in_snippet(self):
        results = self.search_fixture(
            '<meta property="article:published_time" content="2026-09-23T16:00:00Z">'
            '<meta property="article:modified_time" content="2026-09-24T16:00:00Z">'
            f"<article><p>{CONTENT}</p></article>"
        )
        self.assertEqual(len(results), 1)
        self.assertIn("Neon Trail boost", results[0]["content"])
        self.assertEqual(results[0]["published_at"], "2026-09-23T16:00:00+00:00")
        self.assertEqual(results[0]["updated_at"], "2026-09-24T16:00:00+00:00")
        self.assertEqual(results[0]["season"], "24")

    def test_undated_relevant_page_is_retained_with_unknown_date(self):
        results = self.search_fixture(f"<article><p>{CONTENT}</p></article>")
        self.assertEqual(len(results), 1)
        self.assertNotIn("published_at", results[0])
        self.assertNotIn("updated_at", results[0])

    def test_json_ld_date_survives_article_script_removal(self):
        results = self.search_fixture(
            '<script type="application/ld+json">'
            '{"@graph":[{"@type":"NewsArticle","datePublished":"2026-09-23",'
            '"dateModified":"2026-09-24"}]}</script>'
            f"<article><p>{CONTENT}</p></article>"
        )
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0]["published_at"], "2026-09-23T00:00:00+00:00")
        self.assertEqual(results[0]["updated_at"], "2026-09-24T00:00:00+00:00")

    def test_page_without_boost_evidence_is_not_used_as_an_answer(self):
        results = self.search_fixture(
            "<article><p>Rocket League Season 24 introduces a new arena and a ranked mode. "
            "Players can compete in new tournaments. " + "The season has a new schedule. " * 8 + "</p></article>",
            body="Season 24 has a new boost and a Rocket Pass.",
        )
        self.assertEqual(results, [])

    def test_official_sources_are_trusted_without_accepting_lookalike_domains(self):
        tool = WebSearchTool()
        self.assertTrue(tool._is_english_site(SOURCE))
        self.assertTrue(tool._is_english_site("https://store.epicgames.com/news/rocket-league"))
        self.assertFalse(tool._is_english_site("https://rocketleague.com.attacker.invalid/news"))


class CacheFreshnessTests(unittest.TestCase):
    def setUp(self):
        self.client = MagicMock()
        self.collection = self.client.get_collection.return_value
        self.collection.metadata = {"hnsw:space": "cosine"}
        self.collection.count.return_value = 1
        self.client.list_collections.return_value = [SimpleNamespace(name="game_rocket_league")]
        self.client_patch = patch("chromadb.PersistentClient", return_value=self.client)
        self.embedding_patch = patch(
            "chromadb.utils.embedding_functions.SentenceTransformerEmbeddingFunction", return_value=None
        )
        self.client_patch.start()
        self.embedding_patch.start()
        ranker_patch = patch.object(GameSearchTool, "_rerank_scores", return_value=[5.0])
        ranker_patch.start()
        self.addCleanup(ranker_patch.stop)
        self.addCleanup(self.client_patch.stop)
        self.addCleanup(self.embedding_patch.stop)
        self.tool = GameSearchTool()
        self.tool._registry_path = None  # Legacy cache fixture uses an injected collection, not a real registry.

    def answer(self, query, metadata, *, current_supported=True):
        self.collection.query.return_value = {
            "documents": [[CONTENT]], "metadatas": [[metadata]], "distances": [[0.1]],
        }
        fresh_result = {"content": "WEB REFRESH: " + CONTENT, "href": SOURCE}
        self.assessed = []

        def assess(game_name, full_query, passages, *, needs_current=False):
            self.assessed.append(passages)
            if not passages:
                return EvidenceAssessment([], needs_current=needs_current)
            # Provider fixture isolates metadata freshness and routing. Semantic
            # latest-status correctness is measured by the live evaluator.
            return validate_assessment({
                "fully_answers": True, "current_status_supported": current_supported,
                "requirements": [{"question": full_query, "status": "supported", "evidence": [
                    {"passage_id": p.id, "quote": p.text} for p in passages
                ]}],
            }, passages, needs_current=needs_current)

        with patch.object(GameSearchTool, "_ingest_local_files"), patch.object(
            GameSearchTool, "index_documents", return_value="Indexed"
        ), patch.object(WebSearchTool, "search", return_value=[fresh_result]) as web, patch(
            "rpgagents.tools.game_search_tool.assess_evidence", side_effect=assess
        ):
            answer = self.tool._run("rocket league", query)
            self.web_calls = web.call_count
            return answer

    def test_time_sensitive_queries_refresh_expired_invalid_and_known_old_sources(self):
        now = datetime.now(timezone.utc)
        recent = (now - timedelta(minutes=30)).isoformat()
        cached_source = "https://rocketleague.fandom.com/wiki/Rocket_Boost"
        cases = (
            {"source": cached_source},
            {"source": cached_source, "retrieved_at": (now - timedelta(minutes=61)).isoformat()},
            {"source": cached_source, "retrieved_at": (now - timedelta(hours=25)).isoformat(), "published_at": recent},
            {"source": cached_source, "retrieved_at": recent, "published_at": (now - timedelta(days=365)).isoformat()},
            {"source": cached_source, "retrieved_at": "invalid", "published_at": recent},
        )
        for metadata in cases:
            with self.subTest(metadata=metadata):
                self.assertIn("WEB REFRESH:", self.answer(QUERY, metadata))

    def test_time_sensitive_assessment_receives_source_date_and_season(self):
        recent = (datetime.now(timezone.utc) - timedelta(minutes=30)).isoformat()
        answer = self.answer(QUERY, {
            "source": SOURCE, "retrieved_at": recent, "published_at": recent, "season": "24",
        })
        self.assertIn("from local cache", answer)
        self.assertEqual(self.web_calls, 0)
        self.assertEqual(self.assessed[0][0].metadata["published_at"], recent)
        self.assertEqual(self.assessed[0][0].metadata["season"], "24")

    def test_recent_timestamp_does_not_override_unverified_current_status(self):
        recent = (datetime.now(timezone.utc) - timedelta(minutes=30)).isoformat()
        answer = self.answer(QUERY, {
            "source": SOURCE, "retrieved_at": recent, "published_at": recent, "season": "24",
        }, current_supported=False)
        self.assertEqual(self.web_calls, 1)
        self.assertIn("Latest season/status is not independently verified", answer)

    def test_fresh_similar_setting_chunk_does_not_answer_item_question(self):
        recent = (datetime.now(timezone.utc) - timedelta(minutes=30)).isoformat()
        setting = "Season 23 added a new boost amount slider in the training settings menu. Players can adjust the starting boost amount before a training session."
        with patch(f"{__name__}.CONTENT", setting):
            answer = self.answer(QUERY, {"source": SOURCE, "retrieved_at": recent, "published_at": recent})
        self.assertIn("from the web", answer)
        self.assertIn("Evidence is incomplete", answer)
        self.assertNotIn("slider", answer)

    def test_cached_leveling_service_cannot_answer_item_discovery(self):
        recent = (datetime.now(timezone.utc) - timedelta(minutes=30)).isoformat()
        answer = self.answer(QUERY, {
            "source": SOURCE, "retrieved_at": recent, "published_at": recent,
            "title": "Rocket League Rocket Pass Leveling Service",
        })
        self.assertIn("WEB REFRESH:", answer)

    def test_stable_question_can_use_legacy_undated_cache(self):
        self.assertIn("from local cache", self.answer("How do I unlock this boost?", {"source": SOURCE}))

    def test_newly_accepted_nonwiki_source_remains_eligible_in_cache(self):
        self.assertIn("from local cache", self.answer(
            "How do I unlock this boost?", {"source": "https://example.org/rocket-league-guide"}
        ))

    def test_indexing_keeps_source_timing_metadata_on_every_chunk(self):
        metadata = {"published_at": "2026-09-23T00:00:00+00:00", "retrieved_at": "2026-10-06T00:00:00+00:00", "season": "24"}
        self.tool.index_documents("rocket league", [CONTENT * 8], [SOURCE], [metadata])
        stored = self.collection.upsert.call_args.kwargs["metadatas"]
        self.assertGreater(len(stored), 1)
        for chunk in stored:
            self.assertEqual(chunk["published_at"], metadata["published_at"])
            self.assertEqual(chunk["retrieved_at"], metadata["retrieved_at"])
            self.assertEqual(chunk["season"], "24")
            self.assertEqual(chunk["source"], SOURCE)


class FormattingFreshnessTests(unittest.TestCase):
    def test_undated_time_sensitive_answer_explicitly_reports_uncertainty(self):
        from rpgagents.main import rag_then_format

        passage = EvidencePassage("p1", CONTENT, SOURCE)
        assessment = validate_assessment({
            "fully_answers": True, "current_status_supported": False,
            "requirements": [{"question": "Season 24 reward", "status": "supported", "evidence": [
                {"passage_id": "p1", "quote": CONTENT}
            ]}],
        }, [passage], needs_current=True)
        with patch("rpgagents.main.GameSearchTool") as tool, patch("groq.Groq") as groq:
            tool.return_value.search.return_value = RetrievalResult("rocket league", QUERY, "web", assessment)
            answer = rag_then_format("rocket league", QUERY)
        tool.return_value.search.assert_called_once_with("rocket league", QUERY)
        groq.assert_not_called()
        self.assertIn("couldn't confirm that this information is current", answer)
        self.assertIn("Season 24", answer)
        self.assertIn(SOURCE, answer)

    def test_assessment_failure_does_not_return_unchecked_passages(self):
        from rpgagents.main import rag_then_format

        assessment = EvidenceAssessment([EvidencePassage("p1", CONTENT, SOURCE)], error="TimeoutError")
        with patch("rpgagents.main.GameSearchTool") as tool:
            tool.return_value.search.return_value = RetrievalResult("rocket league", QUERY, "web", assessment)
            answer = rag_then_format("rocket league", QUERY)
        self.assertIn("temporarily unavailable", answer)
        self.assertNotIn(CONTENT, answer)


if __name__ == "__main__":
    unittest.main()
