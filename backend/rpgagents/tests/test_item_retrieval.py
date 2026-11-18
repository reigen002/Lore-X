"""Regressions for the latest-boost request that returned training settings."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from rpgagents.tools.web_search_tool import WebSearchTool, is_relevant_source


SUPPORT_URL = "https://www.epicgames.com/help/rocket-league-c-37599050/gameplay-c-32343914/how-to-obtain-dev-boost-in-rocket-league-a25163905"
QUERY = "what is the new boost latset season"
GUIDE_URL = "https://www.codepnation.com/guides/rocket-league-dev-boost"
# Paraphrased fixtures from the sources captured during diagnosis.
REWARD = "Dev Boost is now earned at Free Tier 99 of the Season 24 Rocket Pass. Winning a match with a developer no longer unlocks it."
SETTING = "Season 23 added a new boost amount slider in the training settings menu. Players can adjust the starting boost amount before a training session."


class ItemRetrievalTests(unittest.TestCase):
    def test_joined_game_name_accepts_spaced_game_name_in_guide(self):
        self.assertTrue(is_relevant_source(GUIDE_URL, "rocketleague", "Rocket League Dev Boost guide"))
        self.assertFalse(is_relevant_source("https://example.com/", "rocketleague", "Rocket Health gives developers a boost."))
        self.assertFalse(is_relevant_source("https://example.com/", "Doom", "Doomsday rewards guide"))

    def test_later_unlock_search_reaches_answer_despite_early_patch_candidates(self):
        queries = []
        early = [
            {"title": f"Rocket League Season 23 patch {i}", "href": f"https://www.rocketleague.com/news/patch-{i}", "body": SETTING}
            for i in range(6)
        ]
        # A URL may return a weak snippet first and a direct answer in a later search.
        early.append({"title": "How to obtain Dev Boost in Rocket League?", "href": SUPPORT_URL, "body": SETTING})
        support = {"title": "How to obtain Dev Boost in Rocket League?", "href": SUPPORT_URL, "body": REWARD}
        guide = {"title": "Rocket League Dev Boost: How to Get It", "href": GUIDE_URL, "body": REWARD}

        def search(tool, query):
            queries.append(query)
            return [support, guide] if "obtain" in query and "unlock" in query else early

        def fetch(url, **kwargs):
            # Official fetch is forbidden; keep its search snippet. The guide is dated.
            if url == SUPPORT_URL:
                return SimpleNamespace(status_code=403, content=b"Access denied")
            content = REWARD if url == GUIDE_URL else SETTING
            date = "2026-09-24" if url == GUIDE_URL else "2026-10-05"
            return SimpleNamespace(status_code=200, content=(
                f'<meta property="article:published_time" content="{date}">'
                f"<article><p>{content}</p></article>"
            ).encode())

        with patch.object(WebSearchTool, "_search_with_serper", new=search), patch.object(
            WebSearchTool, "_search_with_duckduckgo", return_value=[]
        ), patch("rpgagents.tools.web_search_tool.requests.get", side_effect=fetch):
            results = WebSearchTool().search("rocketleague", QUERY)

        self.assertTrue(all("latset" not in query and "patch notes news" not in query for query in queries))
        self.assertTrue(any(r["href"] == SUPPORT_URL for r in results))
        self.assertIn("Dev Boost", results[0]["content"])
        self.assertTrue(all("slider" not in r["content"] for r in results))

    def test_explicit_boost_mechanics_question_keeps_setting_evidence(self):
        candidate = {"title": "Rocket League Season 23 training update", "href": SUPPORT_URL, "body": SETTING}
        with patch.object(WebSearchTool, "_search_with_serper", return_value=[candidate]), patch.object(
            WebSearchTool, "_search_with_duckduckgo", return_value=[]
        ), patch("rpgagents.tools.web_search_tool.requests.get", return_value=SimpleNamespace(status_code=403)):
            results = WebSearchTool().search("rocket league", "what is the new boost amount slider setting")
        self.assertEqual(len(results), 1)
        self.assertIn("slider", results[0]["content"])

    def test_generic_results_are_refined_to_the_discovered_season(self):
        queries = []
        announcement = {"title": "Rocket League Heads to the Streets in Season 24", "href": "https://www.rocketleague.com/news/season-24", "body": "Season 24 has a new Rocket Pass with boosts and rewards, plus arenas and events."}
        support = {"title": "How to obtain Dev Boost in Rocket League?", "href": SUPPORT_URL, "body": REWARD}

        def search(tool, query):
            queries.append(query)
            return [support] if "season 24 boost rocket pass free reward" in query.lower() else [announcement]

        with patch.object(WebSearchTool, "_search_with_serper", new=search), patch.object(
            WebSearchTool, "_search_with_duckduckgo", return_value=[]
        ), patch("rpgagents.tools.web_search_tool.requests.get", return_value=SimpleNamespace(status_code=403)):
            results = WebSearchTool().search("rocketleague", QUERY)
        self.assertEqual(len(queries), 3)
        self.assertIn("season 24 boost rocket pass free reward", queries[-1].lower())
        self.assertTrue(any(r["href"] == SUPPORT_URL for r in results))

    def test_paid_leveling_services_do_not_answer_item_discovery(self):
        service_url = "https://example.com/rocket-league-leveling"
        candidates = [
            {"title": "How to obtain Dev Boost in Rocket League?", "href": SUPPORT_URL, "body": REWARD},
            {"title": "Rocket League Season Reward Leveling Boost", "href": service_url, "body": "Rocket League: " + REWARD},
        ]
        with patch.object(WebSearchTool, "_search_with_serper", return_value=candidates), patch.object(
            WebSearchTool, "_search_with_duckduckgo", return_value=[]
        ), patch("rpgagents.tools.web_search_tool.requests.get", return_value=SimpleNamespace(status_code=403)):
            results = WebSearchTool().search("rocketleague", QUERY)
        self.assertTrue(any(r["href"] == SUPPORT_URL for r in results))
        self.assertFalse(any(r["href"] == service_url for r in results))


if __name__ == "__main__":
    unittest.main()
