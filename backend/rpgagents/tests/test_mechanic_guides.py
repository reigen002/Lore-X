"""Regression coverage for the failed Rocket League flip-reset query."""
from contextlib import ExitStack
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import requests

from rpgagents.tools.game_search_tool import GameSearchTool
from rpgagents.tools.hybrid_retrieval import document_chunks
from rpgagents.tools.web_search_tool import WebSearchTool, is_relevant_source


DIRECTORY = "https://learnrl.com/mechanics"
QUERY = "how do i learn flip reset"
REDIRECT = "https://www.google.com/goto?url=opaque&gsessionid=session"
SIDESWIPE = "https://rlsideswipe.fandom.com/wiki/Flip_Reset"
INDEX = b"""<main>
    <a href="https://outside.example/mechanics/flip-reset">Other site</a>
    <a href="/mechanics/flip-reset?tracking=yes">Tracking link</a>
    <a href="/mechanics/half-flip">Half flip</a>
    <a href="/mechanics/flip-reset">Flip reset</a>
    <a href="/mechanics/fast-aerial">Fast aerial</a>
</main>"""


def page(content):
    return SimpleNamespace(status_code=200, content=content)


class MechanicGuideTests(unittest.TestCase):
    def setUp(self):
        self.web = WebSearchTool()
        mocks = ExitStack()
        self.addCleanup(mocks.close)
        self.serper = mocks.enter_context(patch.object(WebSearchTool, "_search_with_serper", return_value=[]))
        self.ddg = mocks.enter_context(patch.object(WebSearchTool, "_search_with_duckduckgo", return_value=[]))
        self.fetch = mocks.enter_context(patch("rpgagents.tools.web_search_tool.requests.get"))

    def test_exact_mechanic_uses_direct_article_without_search_or_query_in_url(self):
        for query, slug in [(QUERY, "flip-reset"), ("How do I fast aerial without flipping?", "fast-aerial")]:
            with self.subTest(query=query):
                self.fetch.reset_mock()
                move = slug.replace("-", " ")
                html = f"""<title>How to do the {move} in Rocket League</title>
                    <main><h2>Practice the {move}</h2>
                    <ol><li>Start with the same setup in free play.</li>
                    <li>Repeat the setup before attempting a shot.</li></ol></main>"""
                self.fetch.side_effect = [page(INDEX), page(html.encode())]
                results = self.web.search("Rocket League", query)
                url = f"{DIRECTORY}/{slug}"
                self.assertEqual([r["href"] for r in results], [url])
                self.assertEqual([call.args[0] for call in self.fetch.call_args_list], [DIRECTORY, url])
                self.assertTrue(all(call.kwargs["allow_redirects"] is False for call in self.fetch.call_args_list))
                self.assertIn("Repeat the setup", results[0]["content"])
                self.assertEqual(results[0]["content_kind"], "page")
                self.assertFalse(self.web.unavailable)
        self.serper.assert_not_called()
        self.ddg.assert_not_called()

    def test_failed_or_unusable_guide_preserves_general_web_fallback(self):
        url = "https://www.rocketleague.com/guide"
        snippet = "Rocket League flip reset guide. Practice the approach and then the contact in free play."
        self.serper.return_value = [{"title": "Flip reset", "body": snippet, "href": url}]
        for responses in ([requests.Timeout()], [page(INDEX), page(b"<title>Sign in</title>")],
                          [page(b'<a href="//other.example/mechanics/flip-reset">Flip reset</a>')]):
            with self.subTest(responses=responses):
                self.fetch.reset_mock()
                self.fetch.side_effect = [*responses, SimpleNamespace(status_code=403)]
                results = self.web.search("rocketleague", QUERY)
                self.assertEqual([r["href"] for r in results], [url])
                self.assertEqual(self.fetch.call_args_list[-1].args[0], url)
                self.assertTrue(all(call.args[0] in {DIRECTORY, DIRECTORY + "/flip-reset", url}
                                    for call in self.fetch.call_args_list))

    def test_redirects_and_wrong_game_are_rejected_on_discovery_and_cache_reads(self):
        text = "Learn how to flip reset in Rocket League with this step by step tutorial video."
        rows = [{"title": "Flip Reset", "body": text, "href": url} for url in (REDIRECT, SIDESWIPE)]
        self.assertEqual(self.web._filter_relevant_results(rows, QUERY, False, "Rocket League"), [])
        candidates = {"documents": [[text, text]], "distances": [[0.1, 0.2]],
                      "metadatas": [[{"source": row["href"]} for row in rows]]}
        tool = GameSearchTool.model_construct()
        self.assertEqual(tool._candidate_passages("Rocket League", QUERY, candidates, cached=True), [])
        self.assertTrue(is_relevant_source(SIDESWIPE, "Rocket League Sideswipe", text))
        self.assertFalse(is_relevant_source("https://example.org/guide", "Rocket League",
                                            "Rocket League Sideswipe guide\nLearn flip resets"))

    def test_single_cached_tutorial_keeps_step_order_and_excludes_empty_sections(self):
        text = ("## Video tutorial\n## Step by step\nFirst practice the setup for a flip reset.\n"
                "## Common mistakes\nCheck the approach before attempting a shot.\n## Comments")
        meta = {"source": DIRECTORY + "/flip-reset", "title": "Rocket League flip reset",
                "content_kind": "page", "document_id": "doc_example"}
        tool = GameSearchTool.model_construct()
        chunks = list(reversed(list(enumerate(document_chunks(text, "doc_example")))))
        cached = {"documents": [[chunk for _, (chunk, _) in chunks]],
                  "metadatas": [[dict(meta, chunk_index=i, **context) for i, (_, context) in chunks]],
                  "distances": [[None] * len(chunks)]}
        fresh = {"documents": [[text]], "metadatas": [[meta]], "distances": [[None]]}
        with patch.dict("os.environ", {"RETRIEVAL_RERANK": "0"}):
            actual = tool._candidate_passages("Rocket League", QUERY, cached, cached=True)
            expected = tool._candidate_passages("Rocket League", QUERY, fresh, cached=False)
        self.assertEqual(len(expected), 2)
        self.assertEqual([p.id for p in actual], [p.id for p in expected])

    def test_unrelated_games_and_time_sensitive_questions_skip_mechanics_directory(self):
        for game, query in (("Other Game", QUERY), ("Rocket League Sideswipe", QUERY),
                            ("Rocket League", "How has the latest flip reset update changed controls?"),
                            ("Rocket League", QUERY + "\nSpecifically find evidence for: keyboard controls")):
            self.assertEqual(self.web.search(game, query), [])
        self.fetch.assert_not_called()
        self.assertTrue(any("keyboard controls" in c.args[0] for c in self.serper.call_args_list))
