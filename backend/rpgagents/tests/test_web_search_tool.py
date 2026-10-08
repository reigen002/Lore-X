import unittest

from rpgagents.tools.web_search_tool import WebSearchTool


class WebSearchToolRelevanceTests(unittest.TestCase):
    def test_rejects_unrelated_non_gaming_result(self) -> None:
        tool = WebSearchTool()
        result = {
            "title": "Modern healthcare for women",
            "body": "Rocket Health is building a new healthcare experience. Developers get a boost.",
            "href": "https://www.rockethealth.app/",
        }

        filtered = tool._filter_relevant_results(
            [result],
            "how to get dev boost",
            freshness_query=False,
            game_name="rocket league",
        )

        self.assertEqual(filtered, [])


if __name__ == "__main__":
    unittest.main()
