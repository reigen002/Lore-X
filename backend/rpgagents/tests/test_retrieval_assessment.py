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
    def test_corrective_round_keeps_earlier_supported_evidence_within_candidate_budget(self):
        self.client.list_collections.return_value = []
        altar = "The finished blade is crafted at an Altar."
        wrong = "Ingredient swords require an anvil and furnace."
        assessed_pools = []

        def assess(game, query, passages, **kwargs):
            assessed_pools.append(passages)
            correct = next((p for p in passages if altar in p.text), None)
            selected = correct or passages[0]
            requirements = [{"question": "Where is the finished blade crafted?", "status": "supported",
                "evidence": [{"passage_id": selected.id, "quote": selected.text}]}]
            if len(assessed_pools) == 1:
                requirements.append({"question": "Which ingredient swords are needed?", "status": "missing", "evidence": []})
            return validate_assessment({"fully_answers": len(assessed_pools) > 1,
                "current_status_supported": False, "requirements": requirements}, passages)

        new_docs = [{"href": f"ingredient-{i}.txt", "content": f"Ingredient guide {i}. {wrong}"} for i in range(25)]
        with patch("rpgagents.tools.game_search_tool.assess_evidence", side_effect=assess), patch.object(
            WebSearchTool, "search", side_effect=[[{"href": "recipe.txt", "content": altar}], new_docs]
        ), patch.object(GameSearchTool, "index_documents"), patch.dict("os.environ", {"RETRIEVAL_RERANK": "1"}):
            result = self.tool.search("test game", "Which swords are needed and where is the blade crafted?")
        self.assertIn(altar, result.answer())
        self.assertNotIn(wrong, result.answer())
        self.assertTrue(any(altar in p.text for p in assessed_pools[-1]))
        self.assertLessEqual(len(assessed_pools[-1]), 12)
        self.assertLessEqual(sum(len(p.text) for p in assessed_pools[-1]), 12000)

    def test_retained_support_does_not_override_a_refreshed_source(self):
        self.client.list_collections.return_value = []
        old = "The crystal costs 15 shards."
        new = "The crystal now costs 20 shards."
        pools = []

        def assess(game, query, passages, **kwargs):
            pools.append(passages)
            requirements = [{"question": "What does the crystal cost?", "status": "supported",
                "evidence": [{"passage_id": passages[0].id, "quote": passages[0].text}]}]
            if len(pools) == 1:
                requirements.append({"question": "Where is the crystal sold?", "status": "missing", "evidence": []})
            return validate_assessment({"fully_answers": len(pools) > 1, "current_status_supported": False,
                                        "requirements": requirements}, passages)

        with patch("rpgagents.tools.game_search_tool.assess_evidence", side_effect=assess), patch.object(
            WebSearchTool, "search", side_effect=[[{"href": "guide.txt", "content": old}], [{"href": "guide.txt", "content": new}]]
        ), patch.object(GameSearchTool, "index_documents"):
            result = self.tool.search("test game", "What does the crystal cost and where is it sold?")
        self.assertIn(new, result.answer())
        self.assertNotIn(old, result.answer())
        self.assertFalse(any(old in p.text for p in pools[-1]))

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
        for p in (patch.dict("os.environ", {"RETRIEVAL_MODE": "hybrid", "RETRIEVAL_PARENT_CONTEXT": "1", "RETRIEVAL_MAX_WEB_ROUNDS": "2"}),
                  patch.object(GameSearchTool, "_get_collection", return_value=self.collection),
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
        self.assertEqual(web.call_count, 0)
        self.assertNotIn("complete factual answer", result.answer())

    def test_provider_outage_does_not_trigger_semantically_unnecessary_web_search(self):
        with patch("rpgagents.tools.game_search_tool.assess_evidence", side_effect=lambda g, q, p, **kw: EvidenceAssessment(p, error="RateLimitError")), patch.object(WebSearchTool, "search") as web:
            result = self.tool.search("test game", "Tell me the requested fact")
        self.assertEqual(result.route, "none")
        self.assertEqual(result.assessment.error, "RateLimitError")
        web.assert_not_called()
        self.assertNotIn("complete factual answer", result.answer())

    def test_index_retains_chunk_positions_and_section_identity_for_context_expansion(self):
        self.collection.get.return_value = {"ids": []}
        self.tool.index_documents("test game", ["## Attributes\nStrength: 12.\n## Location\nFound in the cave."], ["guide.txt"])
        metadata = self.collection.upsert.call_args.kwargs["metadatas"]
        self.assertEqual([m["chunk_index"] for m in metadata], [0, 1])
        self.assertEqual([m["chunk_count"] for m in metadata], [2, 2])
        self.assertNotEqual(metadata[0]["parent_id"], metadata[1]["parent_id"])
        self.assertEqual(metadata[0]["section_heading"], "Attributes")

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

    def test_corrective_search_targets_missing_fact_and_reassesses_original_scope(self):
        self.client.list_collections.return_value = []
        full_query = "Where is Moonveil found and what are its requirements in single player?"
        queries = []
        def assess(game, query, passages, **kwargs):
            queries.append(query)
            if len(queries) == 1:
                return validate_assessment({"fully_answers": False, "current_status_supported": False,
                    "requirements": [{"question": "Moonveil Strength Dexterity Intelligence requirements", "status": "missing", "evidence": []}]}, passages)
            return supported(passages)
        with patch("rpgagents.tools.game_search_tool.assess_evidence", side_effect=assess), patch.object(
            WebSearchTool, "search", side_effect=[
                [{"href": "location.txt", "content": "Moonveil is found in the cave."}],
                [{"href": "attributes.txt", "content": "Moonveil requirements: Strength 12, Dexterity 18, Intelligence 23."}],
            ]
        ) as web, patch.object(GameSearchTool, "index_documents"):
            result = self.tool.search("test game", full_query)
        self.assertEqual(web.call_count, 2)
        followup = web.call_args_list[1].args[1]
        self.assertIn("Moonveil", followup)
        self.assertIn("single player", followup)
        self.assertIn("Strength Dexterity Intelligence", followup)
        self.assertEqual(queries, [full_query, full_query])
        self.assertTrue(result.assessment.complete)

    def test_correction_budget_stops_even_when_every_assessment_is_missing(self):
        self.client.list_collections.return_value = []
        def missing(game, query, passages, **kwargs):
            return validate_assessment({"fully_answers": False, "current_status_supported": False,
                "requirements": [{"question": "Missing location", "status": "missing", "evidence": []}]}, passages)
        with patch("rpgagents.tools.game_search_tool.assess_evidence", side_effect=missing), patch.object(
            WebSearchTool, "search", return_value=[{"href": "guide.txt", "content": "Related factual material."}]
        ) as web, patch.object(GameSearchTool, "index_documents"):
            result = self.tool.search("test game", "Tell me the requested fact")
        self.assertEqual(web.call_count, 2)
        self.assertFalse(result.assessment.complete)

    def test_correction_ablation_limits_web_to_one_round(self):
        import os
        self.client.list_collections.return_value = []
        def missing(game, query, passages, **kwargs):
            return validate_assessment({"fully_answers": False, "current_status_supported": False,
                "requirements": [{"question": "Missing location", "status": "missing", "evidence": []}]}, passages)
        with patch.dict(os.environ, {"RETRIEVAL_MAX_WEB_ROUNDS": "1"}), patch("rpgagents.tools.game_search_tool.assess_evidence", side_effect=missing), patch.object(
            WebSearchTool, "search", return_value=[{"href": "guide.txt", "content": "Related factual material."}]
        ) as web, patch.object(GameSearchTool, "index_documents"):
            result = self.tool.search("test game", "Tell me the requested fact")
        self.assertEqual(web.call_count, 1)
        self.assertFalse(result.assessment.complete)

    def test_invalid_parent_ablation_setting_does_not_silently_run_another_pipeline(self):
        import os
        with patch.dict(os.environ, {"RETRIEVAL_PARENT_CONTEXT": "typo"}), patch.object(WebSearchTool, "search") as web:
            result = self.tool.search("test game", "Tell me the requested fact")
        self.assertEqual(result.route, "none")
        self.assertEqual(result.assessment.error, "ValueError")
        web.assert_not_called()

    def test_conflicting_facts_stop_corrective_search(self):
        self.client.list_collections.return_value = []
        def conflict(game, query, passages, **kwargs):
            return validate_assessment({"fully_answers": False, "current_status_supported": False,
                "requirements": [{"question": "Cost", "status": "conflicting", "evidence": []}]}, passages)
        with patch("rpgagents.tools.game_search_tool.assess_evidence", side_effect=conflict), patch.object(
            WebSearchTool, "search", return_value=[{"href": "guide.txt", "content": "Conflicting costs are reported."}]
        ) as web, patch.object(GameSearchTool, "index_documents"):
            result = self.tool.search("test game", "What is the cost?")
        self.assertEqual(web.call_count, 1)
        self.assertFalse(result.assessment.complete)

    def test_expanded_evidence_has_an_aggregate_size_budget_without_cutting_quotes(self):
        docs = [f"## Fact {i}\n" + "A documented factual condition. " * 85 for i in range(6)]
        results = {"documents": [docs], "distances": [[0.1] * 6],
                   "metadatas": [[{"source": f"guide{i}.txt"} for i in range(6)]],
                   "retrieval": {"expanded": True}}
        passages = self.tool._candidate_passages("test game", "Tell me the facts", results, cached=True)
        self.assertTrue(passages)
        self.assertLessEqual(sum(len(p.text) for p in passages), 12000)
        for passage in passages:
            self.assertTrue(passage.text.endswith("A documented factual condition."))
        self.assertGreater(results["retrieval"]["assessment_budget"]["omitted_passages"], 0)

    def test_failed_initial_or_corrective_search_returns_safe_failure_not_unchecked_sources(self):
        self.client.list_collections.return_value = []
        def missing(game, query, passages, **kwargs):
            return validate_assessment({"fully_answers": False, "current_status_supported": False,
                "requirements": [{"question": "Missing fact", "status": "missing", "evidence": []}]}, passages)
        for responses in (
            [RuntimeError("private search error")],
            [[{"href": "guide.txt", "content": "Unverified factual material."}], RuntimeError("private search error")],
        ):
            with self.subTest(rounds=len(responses)), patch("rpgagents.tools.game_search_tool.assess_evidence", side_effect=missing), patch.object(
                WebSearchTool, "search", side_effect=responses
            ), patch.object(GameSearchTool, "index_documents"):
                result = self.tool.search("test game", "Tell me the requested fact")
            self.assertEqual(result.route, "none")
            self.assertEqual(result.assessment.error, "RuntimeError")
            self.assertFalse(result.assessment.complete)
            self.assertEqual(result.answer(), "Answer verification is temporarily unavailable. Please try again later.")
            self.assertNotIn("private search error", result.answer())
            self.assertNotIn("Unverified factual material", result.answer())

    def test_empty_initial_search_returns_unverified_answer_without_indexing_or_assessment(self):
        self.client.list_collections.return_value = []
        with patch("rpgagents.tools.game_search_tool.assess_evidence") as assess, patch.object(
            WebSearchTool, "search", return_value=[]
        ) as web, patch.object(GameSearchTool, "index_documents") as index:
            result = self.tool.search("test game", "Tell me the requested fact")
        self.assertFalse(result.assessment.complete)
        self.assertIsNone(result.assessment.error)
        self.assertEqual(result.assessment.passages, [])
        self.assertEqual(result.answer(), "I couldn't verify an answer from the available sources. Please try a more specific item, version, or question.")
        self.assertEqual(web.call_count, 1)
        assess.assert_not_called()
        index.assert_not_called()

    def test_empty_corrective_search_retains_verified_partial_answer_and_explicit_limit(self):
        self.client.list_collections.return_value = []
        def partial(game, query, passages, **kwargs):
            return validate_assessment({"fully_answers": False, "current_status_supported": False,
                "requirements": [
                    {"question": "Known fact", "status": "supported", "evidence": [{"passage_id": passages[0].id, "quote": passages[0].text}]},
                    {"question": "Missing second fact", "status": "missing", "evidence": []},
                ]}, passages)
        with patch("rpgagents.tools.game_search_tool.assess_evidence", side_effect=partial), patch.object(
            WebSearchTool, "search", side_effect=[[{"href": "guide.txt", "content": "A verified first fact."}], []]
        ) as web, patch.object(GameSearchTool, "index_documents"):
            result = self.tool.search("test game", "Tell me both requested facts")
        self.assertEqual(web.call_count, 2)
        self.assertFalse(result.assessment.complete)
        self.assertIsNone(result.assessment.error)
        self.assertEqual(result.answer(), "A verified first fact.\nSource: guide.txt\n\nI couldn't verify every part of your question from these sources.")
        self.assertEqual(result.assessment.diagnostics["web_rounds"][-1]["sources"], [])
