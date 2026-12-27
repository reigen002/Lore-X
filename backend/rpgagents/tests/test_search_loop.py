"""End-to-end local retrieval with a disposable registry and real Chroma writes."""
import json
import os
from pathlib import Path
import tempfile
from unittest import TestCase
from unittest.mock import patch

import chromadb
from chromadb.config import Settings

from rpgagents.tools.answer_evidence import EvidenceAssessment, validate_assessment
from rpgagents.tools.document_index import DocumentIndex
from rpgagents.tools.game_search_tool import GameSearchTool
from rpgagents.tools.web_search_tool import WebSearchTool
from rpgagents.tools.retrieval import HybridRetriever
from test_persistent_cache import FixtureEmbedding

GAME = "Obsidian Vale"
QUERY = "sun blade str dex reqs"
URL = "https://guides.example.org/obsidian-vale/blade"
TEXT = "The Sun Blade requires 12 strength and 9 dexterity. Equip the blade at the stone altar."
PAGE = dict(title="Obsidian Vale Sun Blade requirements", href=URL, content=TEXT, content_kind="page")
ASSESS = "rpgagents.tools.game_search_tool.assess_evidence"


def decision(game, query, passages, **kwargs):
    match = next((p for p in passages if TEXT in p.text), None)
    if not match:
        return EvidenceAssessment(passages)
    return validate_assessment({"fully_answers": True, "current_status_supported": False,
        "requirements": [{"question": query, "status": "supported", "answer": "12 strength",
            "evidence": [{"passage_id": match.id, "quote": TEXT}]}]}, passages, require_answers=True)


class SearchLoopTests(TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        root = Path(directory.name)
        self.tool = GameSearchTool.model_construct()
        self.tool._chroma_client = chromadb.PersistentClient(path=str(root/"chroma"),
            settings=Settings(anonymized_telemetry=False))
        self.addCleanup(self.tool._chroma_client._system.stop)
        self.tool._embeddings = FixtureEmbedding()
        self.tool._registry_path = str(root/"registry.sqlite3")
        for guard in (patch.object(GameSearchTool, "_ingest_local_files"), patch.dict(os.environ, {
            "LORE_X_RUNTIME_DIR": str(root), "LORE_X_QUERY_REWRITE": "0", "RETRIEVAL_RERANK":"0",
            "RETRIEVAL_MODE": "hybrid", "RETRIEVAL_MAX_WEB_ROUNDS":"2"})):
            guard.start()
            self.addCleanup(guard.stop)

    def test_real_index_requery_both_variants_original_scope_and_warm_reuse(self):
        searches = []
        original = HybridRetriever.search
        def spy(retriever, query, **kw):
            hits = original(retriever, query, **kw)
            searches.append((query, {r["metadata"]["source"] for r in hits}))
            return hits
        with patch.object(HybridRetriever, "search", spy), patch.object(WebSearchTool, "search",
                return_value=[PAGE]) as web, patch(ASSESS, side_effect=decision) as verify, self.assertLogs(
                    "rpgagents.tools.game_search_tool", level="INFO") as log:
            result = self.tool.search(GAME, QUERY)
            self.assertEqual(result.route, "web")
            self.assertIn(TEXT, result.answer())
            self.assertCountEqual(searches, [(QUERY, {URL}), ("sun blade strength dexterity requirements", {URL})])
            self.assertEqual(len(result.assessment.passages), 1)
            self.assertEqual(result.assessment.diagnostics["web_rounds"][0]["indexed"], 1)
            warm = self.tool.search(GAME, QUERY)
            self.assertEqual(warm.route, "cache")
            self.assertEqual(web.call_count, 1)
            self.assertTrue(all(c.args[1] == QUERY for c in verify.call_args_list))
            events = [json.loads(r.getMessage().split("search_trace ",1)[1])
                      for r in log.records if "search_trace " in r.getMessage()]
            self.assertEqual(len(events), 2)
            self.assertNotIn(QUERY, json.dumps(events))
            self.assertNotIn(URL, json.dumps(events))
            self.assertEqual(events[0]["web"][0]["reretrieved"], True)
            self.assertEqual(events[1]["route"], "cache")

    def test_quality_gate_deduplicates_and_does_not_persist_snippets_or_unrelated_material(self):
        results = [PAGE, dict(PAGE,href=URL+"#section"), dict(PAGE,href=URL+"-mirror"),
            dict(PAGE,href=URL+"-login",content="Please enable JavaScript to continue. Checking your browser before accessing this site."),
            dict(PAGE,href=URL+"-spam",content="Watch this video and subscribe to learn how to equip the Sun Blade!"),
            dict(PAGE,href=URL+"-other",title="Unrelated",content="Other game only. No relevant topic anywhere in this passage."),
            dict(PAGE,href=URL+"-snippet",content_kind="snippet",content="The Sun Blade is a sword that requires special materials for its upgrades.")]
        with patch.object(WebSearchTool,"search",return_value=results), patch(ASSESS,side_effect=decision):
            result = self.tool.search(GAME, QUERY)
        self.assertEqual(result.route, "web")
        self.assertEqual({r["metadata"]["source"] for r in self.tool._document_index(GAME).records()}, {URL})
        self.assertTrue(any(p.source.endswith("-snippet") for p in result.assessment.passages))

    def test_tombstone_blocks_automatic_web_rediscovery(self):
        self.tool.index_documents(GAME, [TEXT], [URL])
        self.tool.delete_document(GAME, URL)
        with patch.object(WebSearchTool,"search",return_value=[PAGE]), patch(ASSESS,side_effect=decision):
            result = self.tool.search(GAME, QUERY)
        self.assertNotIn(TEXT, result.answer())
        self.assertEqual(self.tool._document_index(GAME).records(), [])

    def test_ranked_source_history_is_scoped_and_only_breaks_relevance_ties(self):
        from rpgagents.tools.source_history import SourceHistory
        history = SourceHistory("obsidian_vale")
        for _ in range(3):
            history.observe(URL,"citation")
            history.observe(URL,"page")
        history.save()
        self.assertFalse(SourceHistory("different_game").scores)
        tool = WebSearchTool()
        tool.configure(SourceHistory("obsidian_vale"))
        rows = [dict(href=source, title=PAGE["title"], body=TEXT)
                for source in ("https://other.example.org/guide",URL)]
        self.assertEqual(tool._filter_relevant_results(rows,QUERY,False,GAME)[0]["href"], URL)
        with patch.object(WebSearchTool, "_search_with_serper", return_value=[]) as search, patch.object(
                WebSearchTool, "_search_with_duckduckgo", return_value=[]):
            tool.search(GAME,QUERY)
            self.assertTrue(any("site:guides.example.org" in c.args[0] for c in search.call_args_list))

    def test_deadline_stops_work_before_provider_or_index_write(self):
        from rpgagents.tools import search_budget
        with patch.object(WebSearchTool, "search", return_value=[PAGE]), patch(ASSESS) as verify, patch.object(
                search_budget, "time") as clock:
            clock.monotonic.side_effect = [0, 200, 200, 200]
            result = self.tool.search(GAME, QUERY)
        self.assertEqual(result.assessment.error, "SearchDeadline")
        self.assertEqual(result.assessment.diagnostics["stage"], "retrieval")
        verify.assert_not_called()

    def test_keyword_teaser_cannot_displace_a_real_answer_and_foreign_pages_are_never_cached(self):
        duplicate = dict(PAGE, href=URL+"-video", content="Learn Sun Blade mastery with our ultimate video tutorial. Click here to watch the full guide.")
        wrong_game = dict(PAGE, href=URL+"-other", game_id="another_game", content=TEXT+" Not the same edition.")
        with patch.object(WebSearchTool, "search",return_value=[duplicate, wrong_game]), patch(ASSESS) as verify:
            self.tool.search(GAME, QUERY)
        verify.assert_not_called()
        self.assertEqual(self.tool._document_index(GAME).records(), [])

    def test_snippet_is_ephemeral_and_does_not_replace_a_persistent_page(self):
        self.tool.index_documents(GAME, [TEXT], [URL], [{"title":PAGE["title"],"content_kind":"page"}])
        snippet = dict(PAGE,content="The Sun Blade requires special materials to wield and equip.",content_kind="snippet")
        with patch.object(WebSearchTool, "search",return_value=[snippet]), patch(ASSESS,side_effect=lambda g,q,p,**kw:EvidenceAssessment(p)):
            self.tool.search(GAME, QUERY)
        self.assertEqual(self.tool._document_index(GAME).records()[0]["text"], TEXT)

    def test_refreshed_source_supersedes_old_quotes_in_the_same_request(self):
        old = TEXT.replace("12 strength", "7 strength")
        self.tool.index_documents(GAME, [old], [URL], [{"title":PAGE["title"],"content_kind":"page"}])
        with patch.object(WebSearchTool, "search", return_value=[PAGE]), patch(ASSESS,side_effect=decision):
            result = self.tool.search(GAME, QUERY)
        self.assertIn(TEXT,result.answer())
        self.assertFalse(any("7 strength" in p.text for p in result.assessment.passages))

    def test_write_failure_keeps_fresh_evidence_but_never_claims_cache_success(self):
        with patch.object(WebSearchTool, "search", return_value=[PAGE]), patch(ASSESS,side_effect=decision), patch(
                "rpgagents.tools.document_index.DocumentIndex._apply", side_effect=RuntimeError("storage secret")):
            result = self.tool.search(GAME, QUERY)
        self.assertEqual(result.route, "web")
        self.assertIn(TEXT, result.answer())
        self.assertNotIn("storage secret",result.answer())
        self.assertEqual(self.tool._document_index(GAME).records(), [])
        event = result.assessment.diagnostics["web_rounds"][0]
        self.assertEqual(event["index_failures"], 1)
        self.assertFalse(event["reretrieved"])

    def test_reretrieval_can_supply_a_missing_fact_unavailable_in_the_web_payload(self):
        publish = DocumentIndex.publish_page
        def publish_with_local_update(index, *args):
            applied = publish(index, *args)
            index.upsert("local.txt", TEXT)
            return applied
        teaser = dict(PAGE, content="The Sun Blade is a magical weapon. Check the local manual for stat requirements.")
        with patch.object(DocumentIndex, "publish_page", publish_with_local_update), patch.object(
                WebSearchTool, "search", return_value=[teaser]), patch(ASSESS, side_effect=decision):
            result = self.tool.search(GAME, QUERY)
        self.assertEqual([p.source for _, p in result.supported_quotes()], ["local.txt"])
        self.assertIn(TEXT, result.answer())

    def test_post_publish_ranking_orders_new_articles_before_verification(self):
        second = dict(PAGE, href=URL + "-second", content=TEXT.replace("stone altar", "ancient altar"))
        search = HybridRetriever.search

        def second_first(retriever, query, **kwargs):
            rows = search(retriever, query, **kwargs)
            return sorted(rows, key=lambda row: row["metadata"]["source"] != second["href"])

        with patch.object(HybridRetriever, "search", second_first), patch.object(
                WebSearchTool, "search", return_value=[PAGE, second]), patch(ASSESS, side_effect=decision):
            result = self.tool.search(GAME, QUERY)
        self.assertEqual([p.source for p in result.assessment.passages], [second["href"], URL])

    def test_article_can_upgrade_identical_temporary_snippet_in_correction(self):
        snippet = dict(PAGE, content_kind="snippet")

        def missing(game, query, passages, **kwargs):
            return validate_assessment({"fully_answers": False, "current_status_supported": False,
                "requirements": [{"question": "Sun Blade hidden condition",
                                  "status": "missing", "evidence": []}]}, passages)

        with patch.object(WebSearchTool, "search", side_effect=[[snippet], [PAGE]]), patch(
                ASSESS, side_effect=missing):
            result = self.tool.search(GAME, QUERY)
        self.assertEqual(result.assessment.diagnostics["web_rounds"][1]["indexed"], 1)
        self.assertEqual(self.tool._document_index(GAME).records()[0]["metadata"]["content_kind"], "page")

    def test_silent_vector_loss_stays_pending_until_reconciled(self):
        index = self.tool._document_index(GAME)
        observed = []
        read = index.collection.get

        def observe_read(*args, **kwargs):
            observed.append(len(index.records()))
            return read(*args, **kwargs)

        with patch.object(type(index.collection), "upsert", return_value=None), patch.object(
                index.collection, "get", side_effect=observe_read):
            with self.assertRaisesRegex(RuntimeError, "read-back"):
                index.publish_page(URL, TEXT, {"content_kind": "page"})
        self.assertTrue(observed)
        self.assertFalse(any(observed), "A reader saw the page before vector confirmation")
        self.assertFalse(index.records())
        index.reconcile()
        self.assertEqual([r["text"] for r in index.records()], [TEXT])

    def test_unchanged_warm_evidence_is_not_billed_twice(self):
        self.tool.index_documents(GAME, [TEXT], [URL], [{"title": PAGE["title"], "content_kind": "page"}])
        with patch.object(WebSearchTool, "search", return_value=[PAGE]), patch(
                ASSESS, side_effect=lambda g, q, p, **kw: EvidenceAssessment(p)) as verify:
            result = self.tool.search(GAME, QUERY)
        self.assertEqual(verify.call_count, 1)
        self.assertEqual(result.assessment.diagnostics["web_rounds"][0]["stop"], "unchanged_passages")

    def test_duplicate_second_round_skips_reembedding_and_reverification(self):
        def missing(game,query,passages,**kw):
            return validate_assessment({"fully_answers":False, "current_status_supported":False,
                "requirements":[{"question":"Sun Blade hidden condition", "status":"missing","evidence":[]}]},passages)
        with patch.object(WebSearchTool, "search",return_value=[PAGE]) as web, patch(ASSESS, side_effect=missing) as assess:
            result = self.tool.search(GAME, QUERY)
        self.assertFalse(result.assessment.complete)
        self.assertEqual(web.call_count, 2)
        self.assertIn("hidden condition",web.call_args_list[1].args[1])
        self.assertEqual(assess.call_count, 1)
        self.assertEqual(result.assessment.diagnostics["web_rounds"][1]["stop"], "no_new_evidence")
