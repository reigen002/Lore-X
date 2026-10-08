"""Regressions distilled from the three-game live retrieval failures."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from bs4 import BeautifulSoup

from rpgagents.tools.answer_evidence import EvidenceAssessment, validate_assessment
from rpgagents.tools.game_search_tool import GameSearchTool
from rpgagents.tools.web_search_tool import WebSearchTool


HORSE_QUERY = "In the single-player campaign, where does the white Arabian spawn in the wild?"
HORSE = (
    "How to Get the FREE Elite White Arabian\nHow to Get Other Horses\nBest Horses\n"
    + "Horses have different strengths and drawbacks. " * 8
    + "\nHow to Get the White Arabian in Red Dead Redemption 2\n"
    "The White Arabian horse can be found in the wild. "
    "Find it on the northwestern bank of Lake Isabella in Grizzlies West. "
    "Approach the white horse slowly to avoid startling it."
)
SPIKE_QUERY = "How many seconds does it take to fully defuse the Spike, and when is the halfway checkpoint?"
PARTIAL = "Defusing the Spike takes 7 seconds. If you stop before the checkpoint, the defuse starts over."
COMPLETE = "Defusing the Spike takes 7 seconds. After 3.5 seconds, halfway progress is saved even if you stop defusing."


class EvidenceSelectionTests(unittest.TestCase):
    def setUp(self):
        self.tool = GameSearchTool.model_construct()

    def cached(self, game, query, docs, sources=None, titles=None, scores=None, quotes=(), missing=False):
        sources = sources or ["https://www.ign.com/guide"] * len(docs)
        titles = titles or [""] * len(docs)
        results = {
            "documents": [docs], "distances": [[0.4] * len(docs)],
            "metadatas": [[{"source": source, "title": title, "game_id": game.replace(" ", "_")}
                           for source, title in zip(sources, titles)]],
        }
        def rank(query, passages):
            return scores(query, passages) if scores else [6.0] * len(passages)
        self.assessed_passages = []
        self.assessed_queries = []

        def assess(game_name, full_query, passages, *, needs_current=False):
            self.assessed_passages.extend(passages)
            self.assessed_queries.append(full_query)
            if not passages:
                return EvidenceAssessment([], needs_current=needs_current)
            # These are explicit provider responses, not a second semantic
            # classifier. Live controls evaluate the actual assessor's accuracy.
            requirements = []
            for index, quote in enumerate(quotes):
                matching = [p for p in passages if quote in p.text]
                self.assertTrue(matching, f"Requested fixture evidence was dropped: {quote}")
                requirements.append({
                    "question": f"Fixture fact {index + 1}", "status": "supported",
                    "evidence": [{"passage_id": matching[0].id, "quote": quote}],
                })
            if missing or not requirements:
                requirements.append({"question": "Unverified requested fact", "status": "missing", "evidence": []})
            return validate_assessment({
                "fully_answers": bool(quotes) and not missing,
                "current_status_supported": False, "requirements": requirements,
            }, passages, needs_current=needs_current)

        with patch.object(GameSearchTool, "_rerank_scores", side_effect=rank), patch(
            "rpgagents.tools.game_search_tool.assess_evidence", side_effect=assess
        ):
            return self.tool._cached_snippets(game, query, results)

    def test_cached_location_survives_selection_and_context_formatting(self):
        def rank(query, passages):
            return [4.0 if "Lake Isabella" in text else -2.0 for text in passages]
        snippets = self.cached("red dead redemption 2", HORSE_QUERY, [HORSE], scores=rank, quotes=[
            "The White Arabian horse can be found in the wild. "
            "Find it on the northwestern bank of Lake Isabella in Grizzlies West."
        ])
        self.assertIn("Lake Isabella", "\n".join(snippets))
        self.assertIn("White Arabian", "\n".join(snippets))

    def test_assessor_missing_halfway_verdict_overrides_high_relevance(self):
        self.assertEqual(self.cached("valorant", SPIKE_QUERY, [PARTIAL],
                                     quotes=["Defusing the Spike takes 7 seconds."], missing=True), [])
        self.assertTrue(self.assessed_passages)

    def test_two_passages_can_cover_both_parts_without_needing_web(self):
        half = "The Spike reaches its halfway checkpoint after 3.5 seconds of defusing, saving that progress."
        snippets = self.cached("valorant", SPIKE_QUERY, [PARTIAL, half],
                               quotes=["Defusing the Spike takes 7 seconds.", half])
        self.assertIn("7 seconds", "\n".join(snippets))
        self.assertIn("3.5 seconds", "\n".join(snippets))

    def test_assessor_missing_total_verdict_prevents_timer_cache_hit(self):
        partial = "Naturally, it takes 3.5 seconds to defuse the spike from the halfway point. So just to recap: 4 seconds to plant the spike."
        self.assertEqual(self.cached("valorant", SPIKE_QUERY, [partial], missing=True), [])
        self.assertIn(partial, "\n".join(p.text for p in self.assessed_passages))

    def test_lower_scoring_complete_evidence_remains_available_to_assessor(self):
        partial = "It takes 3.5 seconds to defuse the spike from the halfway point. It takes 4 seconds to plant the spike."
        def rank(query, passages):
            return [8.0 if "plant" in text else 1.0 for text in passages]
        snippets = self.cached("valorant", SPIKE_QUERY, [partial, COMPLETE], scores=rank, quotes=[COMPLETE])
        self.assertIn("7 seconds", "\n".join(snippets))
        self.assertIn(partial, "\n".join(p.text for p in self.assessed_passages))

    def test_console_only_pages_cannot_answer_pc_question_even_with_high_score(self):
        snippets = self.cached(
            "gta vice city", "Which cheat restores all my health in the PC version?",
            ["Full health on PlayStation 2: press R1, R2, L1, Circle, Left, Down, Right, Up.",
             "In GTA Vice City on PC, type ASPIRINE to restore full health while playing."],
            sources=["https://gamefaqs.gamespot.com/ps2/561545/cheats", "https://www.ign.com/vice-city/pc-cheats"],
            titles=["Vice City PS2 cheats", "Vice City PC cheats"],
            quotes=["In GTA Vice City on PC, type ASPIRINE to restore full health while playing."],
        )
        self.assertIn("ASPIRINE", "\n".join(snippets))
        self.assertNotIn("R1", "\n".join(snippets))
        self.assertNotIn("R1", "\n".join(p.text for p in self.assessed_passages))

    def test_online_only_source_cannot_answer_story_mode_question(self):
        snippets = self.cached("red dead redemption 2", HORSE_QUERY,
            ["In Red Dead Online the White Arabian horse can be bought at the stable. Visit any stable to purchase it."],
            titles=["Red Dead Online white Arabian guide"])
        self.assertEqual(snippets, [])
        self.assertEqual(self.assessed_passages, [])

    def test_controller_sequence_without_platform_label_is_not_pc_evidence(self):
        snippets = self.cached("gta vice city", "PC full health cheat",
            ["Full health: Up, Down, Circle, Circle, L1, R1. Enter this code during gameplay."],
            titles=["Full health cheats"])
        self.assertEqual(snippets, [])
        self.assertEqual(self.assessed_passages, [])

    def test_saved_progress_is_valid_checkpoint_evidence(self):
        text = "Defusing the Spike takes 7 seconds. Once a Defender has spent 3.5 seconds defusing, this progress will be saved."
        self.assertIn("3.5 seconds", "\n".join(self.cached("valorant", SPIKE_QUERY, [text], quotes=[text])))

    def test_missing_total_verdict_blocks_paraphrased_query_reuse(self):
        partial = "Once a Defender has spent 3.5 seconds defusing a spike, this progress will be saved; if a Defender cancels the defuse, the defuse time is only reset to 3.5 seconds."
        query = "What is the total Spike defusal time and how long until half the defuse is saved?"
        self.assertEqual(self.cached("valorant", query, [partial], missing=True), [])
        self.assertEqual(self.assessed_queries, [query])

    def test_compound_paraphrase_keeps_context_for_ambiguous_duration_clause(self):
        query = "What is the total Spike defusal time and how long until half the defuse is saved?"
        def rank(ranking_query, passages):
            # Captured local-model behavior: the isolated nominal clause scored
            # 1.469; with the original context it scored 3.341 on full evidence.
            return [3.341 if query in ranking_query else 1.469 for _ in passages]
        snippets = self.cached("valorant", query, [COMPLETE], scores=rank, quotes=[COMPLETE])
        self.assertIn("7 seconds", "\n".join(snippets))
        self.assertIn("3.5 seconds", "\n".join(snippets))
        self.assertEqual(self.assessed_queries, [query])

    def test_other_named_horse_location_cannot_pass_a_high_score(self):
        for query in (HORSE_QUERY, "Where can I find the wild white Arabian horse in story mode?"):
            with self.subTest(query=query):
                snippets = self.cached("red dead redemption 2", query,
                    ["Wild American Paint\nThe Wild American Paint can be found south of Tumbleweed near the road in New Austin."],
                    titles=["Red Dead Redemption 2 Wild Horse Locations"])
                self.assertEqual(snippets, [])
                self.assertEqual(self.assessed_passages, [])

    def test_article_extraction_retains_relevant_section_beyond_old_cutoff(self):
        html = "<article>" + "<p>Horses have different stats and abilities in this game.</p>" * 80
        html += "<h2>White Arabian</h2><p>The White Arabian is found near Lake Isabella.</p></article>"
        text = WebSearchTool()._extract_wiki_content(BeautifulSoup(html, "html.parser"), "https://www.ign.com/guide")
        self.assertIn("Lake Isabella", text)

    def test_compound_query_always_searches_each_explicit_followup(self):
        queries = []
        def search(tool, query):
            queries.append(query)
            return [{"title": "Valorant timers", "href": "https://valorant.fandom.com/wiki/Spike",
                     "body": "Defusing takes 7 seconds. A half has a 45 seconds buy phase." if len(queries) == 1 else COMPLETE}]
        with patch.object(WebSearchTool, "_search_with_serper", new=search), patch.object(
            WebSearchTool, "_search_with_duckduckgo", return_value=[]
        ), patch("rpgagents.tools.web_search_tool.requests.get", return_value=SimpleNamespace(status_code=403)):
            WebSearchTool().search("valorant", SPIKE_QUERY)
        self.assertGreater(len(queries), 1)

    def test_web_filter_preserves_multiplatform_guide_but_rejects_wrong_platform(self):
        results = [
            {"title": "Vice City PS2 Cheats", "href": "https://www.ign.com/ps2/cheats", "body": "Full health cheat: R1 R2 L1 Circle."},
            {"title": "Vice City PC and PS2 Cheats", "href": "https://www.ign.com/pc-and-ps2/cheats", "body": "Full health on PC: ASPIRINE."},
        ]
        filtered = WebSearchTool()._filter_relevant_results(results, "PC full health cheat", False, "gta vice city")
        self.assertEqual([r["title"] for r in filtered], ["Vice City PC and PS2 Cheats"])

    def test_web_search_continues_until_requested_halfway_timing_is_found(self):
        queries = []
        def search(tool, query):
            queries.append(query)
            return [{"title": "Valorant Spike defusing", "href": "https://valorant.fandom.com/wiki/Spike",
                     "body": PARTIAL if len(queries) == 1 else COMPLETE}]
        with patch.object(WebSearchTool, "_search_with_serper", new=search), patch.object(
            WebSearchTool, "_search_with_duckduckgo", return_value=[]
        ), patch("rpgagents.tools.web_search_tool.requests.get", return_value=SimpleNamespace(status_code=403)):
            results = WebSearchTool().search("valorant", SPIKE_QUERY)
        self.assertGreater(len(queries), 1)
        self.assertIn("3.5 seconds", "\n".join(r["content"] for r in results))
        self.assertIn("spike", queries[1].lower())
        self.assertIn("defuse", queries[1].lower())

    def test_location_search_examines_alternatives_when_first_page_is_inaccessible(self):
        queries = []
        def search(tool, query):
            queries.append(query)
            if len(queries) == 1:
                return [{"title": "White Arabian location", "href": "https://www.ign.com/horse",
                         "body": "The White Arabian spawns on the snowy bank. Find out more in our guide."}]
            return [{"title": "White Arabian horse", "href": "https://reddead.fandom.com/wiki/Arabian",
                     "body": "The White Arabian spawns near Lake Isabella on the northwest shore in story mode."}]
        with patch.object(WebSearchTool, "_search_with_serper", new=search), patch.object(
            WebSearchTool, "_search_with_duckduckgo", return_value=[]
        ), patch("rpgagents.tools.web_search_tool.requests.get", return_value=SimpleNamespace(status_code=403)):
            results = WebSearchTool().search("red dead redemption 2", HORSE_QUERY)
        self.assertIn("Lake Isabella", "\n".join(r["content"] for r in results))


if __name__ == "__main__":
    unittest.main()
