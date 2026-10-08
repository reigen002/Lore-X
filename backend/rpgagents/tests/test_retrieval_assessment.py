from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

from rpgagents.tools.answer_evidence import EvidenceAssessment, validate_assessment
from rpgagents.tools.game_search_tool import GameSearchTool
from rpgagents.tools.web_search_tool import WebSearchTool


def supported(passages, needs_current=False):
    return validate_assessment({"fully_answers": True, "current_status_supported": False,
        "requirements": [{"question": "Requested fact", "status": "supported",
            "evidence": [{"passage_id": passages[0].id, "quote": passages[0].text}]}]}, passages, needs_current=needs_current)


class RetrievalAssessmentTests(unittest.TestCase):
    def setUp(self):
        self.tool = GameSearchTool.model_construct()
        self.client = MagicMock()
        self.tool._chroma_client = self.client
        self.tool._embeddings = None
        self.client.list_collections.return_value = [SimpleNamespace(name="game_test_game")]
        self.collection = MagicMock()
        self.collection.count.return_value = 1
        self.collection.query.return_value = {
            "documents": [["A complete factual answer."]], "distances": [[0.4]],
            "metadatas": [[{"source": "guide.txt", "game_id": "test_game"}]],
        }
        for p in (patch.object(GameSearchTool, "_get_collection", return_value=self.collection),
                  patch.object(GameSearchTool, "_ingest_local_files"),
                  patch.object(GameSearchTool, "_rerank_scores", side_effect=lambda q, ps: [1.9] * len(ps))):
            p.start()
            self.addCleanup(p.stop)

    def test_low_rank_score_can_reuse_complete_evidence(self):
        with patch("rpgagents.tools.game_search_tool.assess_evidence", side_effect=lambda g, q, p, **kw: supported(p)), patch.object(WebSearchTool, "search") as web:
            result = self.tool.search("test game", "Tell me the requested fact")
        self.assertEqual(result.route, "cache")
        self.assertTrue(result.assessment.complete)
        web.assert_not_called()

    def test_missing_cached_fact_triggers_one_web_search_and_replaces_same_source(self):
        seen = []
        def assess(game, query, passages, **kwargs):
            seen.append(passages)
            return EvidenceAssessment(passages) if len(seen) == 1 else supported(passages)
        with patch("rpgagents.tools.game_search_tool.assess_evidence", side_effect=assess), patch.object(
            WebSearchTool, "search", return_value=[{"href": "guide.txt", "content": "A corrected and complete factual answer."}]
        ) as web, patch.object(GameSearchTool, "index_documents"):
            result = self.tool.search("test game", "Tell me the requested fact")
        self.assertEqual(result.route, "web")
        self.assertEqual(web.call_count, 1)
        self.assertEqual(len(seen), 2)
        self.assertTrue(all("corrected" in p.text for p in seen[1]))

    def test_assessor_failure_never_exposes_unchecked_passages(self):
        with patch("rpgagents.tools.game_search_tool.assess_evidence", side_effect=lambda g, q, p, **kw: EvidenceAssessment(p, error="Unavailable")), patch.object(WebSearchTool, "search", return_value=[]) as web:
            result = self.tool.search("test game", "Tell me the requested fact")
        self.assertNotEqual(result.route, "cache")
        self.assertEqual(web.call_count, 1)
        self.assertNotIn("complete factual answer", result.answer())

    def test_index_ids_do_not_depend_on_other_documents_and_remove_obsolete_chunks(self):
        self.collection.get.return_value = {"ids": ["old-format-id"]}
        self.tool.index_documents("test game", ["First document.", "Second document."], ["a.txt", "b.txt"])
        first_ids = [call.kwargs["ids"] for call in self.collection.upsert.call_args_list]
        self.collection.upsert.reset_mock()
        self.tool.index_documents("test game", ["Second document.", "First document."], ["b.txt", "a.txt"])
        second_ids = [call.kwargs["ids"] for call in self.collection.upsert.call_args_list]
        self.assertEqual(first_ids, list(reversed(second_ids)))
        self.collection.delete.assert_any_call(ids=["old-format-id"])

    def test_failed_upsert_keeps_previous_source_chunks(self):
        self.collection.get.return_value = {"ids": ["previous"]}
        self.collection.upsert.side_effect = RuntimeError("storage unavailable")
        result = self.tool.index_documents("test game", ["Replacement."], ["a.txt"])
        self.assertIn("Error", result)
        self.collection.delete.assert_not_called()

    def test_candidate_pool_retains_multiple_sources_even_if_one_dominates_ranking(self):
        docs = [f"Related passage {i}." for i in range(15)] + ["Useful complementary fact."]
        results = {"documents": [docs], "distances": [[0.1] * len(docs)],
                   "metadatas": [[{"source": "a.txt"}] * 15 + [{"source": "b.txt"}]]}
        passages = self.tool._candidate_passages("test game", "Tell me facts", results, cached=True)
        self.assertIn("b.txt", {p.source for p in passages})
        self.assertLessEqual(len(passages), 12)

    def test_dated_update_does_not_require_proof_it_is_the_latest(self):
        with patch("rpgagents.tools.game_search_tool.assess_evidence", side_effect=lambda g, q, p, **kw: supported(p, **kw) if p else EvidenceAssessment(p, **kw)), patch.object(
            WebSearchTool, "search", return_value=[{"href": "guide.txt", "content": "The September 2026 update introduced the Forest biome."}]
        ), patch.object(GameSearchTool, "index_documents"):
            result = self.tool.search("test game", "What new biome was added in the September 2026 update?")
        self.assertFalse(result.assessment.needs_current)
        self.assertTrue(result.assessment.complete)

    def test_latest_request_keeps_current_status_requirement_even_with_a_version(self):
        self.assertTrue(self.tool._needs_current_status("Is Season 24 still the current season?"))
