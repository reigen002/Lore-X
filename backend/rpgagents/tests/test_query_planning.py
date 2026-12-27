"""Provider-free tests for the discovery plan and query-variant fusion."""
import json
import os
from unittest import TestCase
from unittest.mock import patch, MagicMock

from rpgagents.tools import query_plan as qp
from rpgagents.tools.game_search_tool import GameSearchTool
from rpgagents.tools.search_pipeline import retrieve_variants
from rpgagents.tools.web_search_tool import WebSearchTool

VAGUE = "whats that sword that shoots blue magic"


class QueryPlanningTests(TestCase):
    def test_rank_fusion_counts_a_source_once_and_keeps_the_original_on_failure(self):
        def lookup(query):
            if query == "broken":
                raise TimeoutError("private")
            docs = ["z1", "z2", "b1"] if query == "original" else ["a1", "b1"]
            return {"documents": [docs], "distances": [[None] * len(docs)],
                    "metadatas": [[{"document_id": d[0]} for d in docs]]}
        fused = retrieve_variants(lookup, ("original", "expanded"), 60, 4)
        self.assertEqual(fused["documents"][0], ["b1", "z1", "a1", "z2"])
        degraded = retrieve_variants(lookup, ("original", "broken"), 60, 4)
        self.assertEqual(degraded["documents"], lookup("original")["documents"])
        self.assertEqual(degraded["retrieval"]["variant_error"], "TimeoutError")

    def test_generic_discovery_works_without_seed_directories(self):
        with patch.dict(os.environ, {"LORE_X_SOURCE_HINTS": "0"}), patch.object(
                WebSearchTool, "_directory_guide") as guide, patch.object(
                WebSearchTool, "_search_with_serper", return_value=[]) as search, patch.object(
                WebSearchTool, "_search_with_duckduckgo", return_value=[]):
            WebSearchTool().search("Rocket League", "how to learn a flip reset")
            guide.assert_not_called()
            self.assertIn("flip reset", search.call_args_list[0].args[0])

    def plan(self, text, enabled=True):
        with patch.dict(os.environ, {"LORE_X_QUERY_REWRITE": "1" if enabled else "0"}):
            return qp.plan_query("Another Game", text)

    def test_normalization_keeps_original_and_protects_names_and_constraints(self):
        text = "  Moonveil  1h str dex int reqs  PC v1.02 without DLC "
        with patch.object(qp, "request_rewrite") as llm:
            plan = self.plan(text)
            self.assertEqual(plan.original, text)
            self.assertEqual(plan.variants, (text, "Moonveil one-handed strength dexterity intelligence requirements PC v1.02 without DLC"))
            self.assertEqual(self.plan('Where is "STR" Tower?').variants, ('Where is "STR" Tower?',))
            self.assertIn("latest", self.plan("latset update").normalized)
            for question in ("Where is Moonveil?", "how do i learn flip reset", "How do I find the key?"):
                self.assertEqual(self.plan(question).variants, (question,))
            llm.assert_not_called()

    def test_ambiguous_rewrite_is_optional_and_never_answers_the_question(self):
        refined = "Which sword shoots blue magic?"
        with patch.object(qp, "request_rewrite", return_value=json.dumps({"query": refined})) as call:
            self.assertEqual(self.plan(VAGUE, False).variants, (VAGUE,))
            self.assertEqual(self.plan(VAGUE).variants, (VAGUE, refined))
            self.assertEqual(call.call_count, 1)
        for bad in ("garbage", '{"query":"Moonveil sword shoots blue magic"}',
                    '{"query":"sword blue magic site:tracker.example"}',
                    '{"query":"sword that shoots magic"}', '{"query":"sword shoots blue magic 42"}'):
            with self.subTest(bad=bad), patch.object(qp, "request_rewrite", return_value=bad):
                self.assertEqual(self.plan(VAGUE).variants, (VAGUE,))
        with patch.object(qp, "request_rewrite", side_effect=TimeoutError("private")) as call:
            self.assertEqual(self.plan(VAGUE).variants, (VAGUE,))
            call.assert_called_once()

    def test_missing_subject_asks_for_clarification_without_sending_anything(self):
        tool = GameSearchTool.model_construct()
        tool._chroma_client = MagicMock()
        with patch.object(qp, "request_rewrite") as rewrite, patch.object(WebSearchTool, "search") as web:
            for query in ("how do I beat him?", "where is it", "how do I get stronger?"):
                result = tool.search("Example", query)
                self.assertEqual(result.route, "none")
                self.assertIsNone(result.assessment.error)
                self.assertIn("?", result.answer())
            web.assert_not_called()
            rewrite.assert_not_called()
            tool._chroma_client.list_collections.assert_not_called()
            self.assertIsNone(self.plan("How do I beat the guardian?").clarification)

    def test_intent_generates_game_agnostic_searches_and_keeps_scope(self):
        for name in ("Unseen World", "Rocket League"):
            with patch.object(WebSearchTool, "_search_with_serper", return_value=[]) as search, patch.object(
                    WebSearchTool, "_search_with_duckduckgo", return_value=[]), patch("requests.get") as get:
                get.return_value.status_code = 403
                WebSearchTool().search(name, "how to learn a wall bounce on PS5")
                first = search.call_args_list[0].args[0]
                self.assertIn("PS5", first)
                self.assertIn(name, first)
                self.assertIn("tutorial", first.lower())
                self.assertNotIn("wiki", first.lower())

    def test_extract_only_rewrite_uses_short_timeout_and_no_retry(self):
        with patch.dict(os.environ, {"GROQ_API_KEY": "fake-test-key", "LORE_X_QUERY_REWRITE":"1"}), patch("groq.Groq") as provider:
            transport = provider.return_value.__enter__.return_value.chat.completions.with_raw_response.create
            transport.return_value.parse.return_value.choices.__getitem__.return_value.message.content = '{"query":"which sword shoots blue magic"}'
            plan = qp.plan_query("Another Game", VAGUE)
            self.assertEqual(len(plan.variants), 2)
            self.assertEqual(provider.call_args.kwargs["max_retries"], 0)
            self.assertLessEqual(provider.call_args.kwargs["timeout"], 5)
            self.assertLessEqual(transport.call_args.kwargs["max_tokens"], 192)
            self.assertEqual(transport.call_count, 1)

    def test_rewrite_never_waits_for_verification_quota(self):
        with patch.dict(os.environ, {"GROQ_API_KEY": "fake-busy-key"}), patch(
                "rpgagents.tools.answer_evidence.FileLock.acquire", side_effect=TimeoutError) as acquire, patch("groq.Groq") as provider:
            plan = self.plan(VAGUE)
            self.assertEqual(plan.rewrite, "unavailable")
            self.assertEqual(acquire.call_args.kwargs["timeout"], 0)
            provider.assert_not_called()
