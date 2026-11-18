"""Source text retains the relationships needed to answer factual questions."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from bs4 import BeautifulSoup

from rpgagents.tools.evidence import passage_windows
from rpgagents.tools.web_search_tool import WebSearchTool, is_trusted_source


class WebEvidenceExtractionTests(unittest.TestCase):
    def extract(self, html, url="https://example.com/guide"):
        return WebSearchTool()._extract_wiki_content(BeautifulSoup(html, "html.parser"), url)

    def test_table_rows_keep_attribute_labels_and_item_names(self):
        text = self.extract("""<article><h2>Attribute requirements</h2><table>
            <tr><th>Weapon</th><th>Strength</th><th>Dexterity</th><th>Intelligence</th></tr>
            <tr><td>Silver Blade</td><td>12</td><td>18</td><td>23</td></tr>
            <tr><td>Iron Blade</td><td>20</td><td>14</td><td>0</td></tr>
            </table></article>""")
        silver = next(line for line in text.splitlines() if "Silver Blade" in line)
        self.assertIn("Strength: 12", silver)
        self.assertIn("Dexterity: 18", silver)
        self.assertIn("Intelligence: 23", silver)
        self.assertNotIn("Strength: 20", silver)
        self.assertIn("Attribute requirements", text)

    def test_table_spans_preserve_multilevel_headers_and_row_subject(self):
        text = self.extract("""<article><table><caption>Upgrade costs</caption>
            <tr><th rowspan="2">Tool</th><th colspan="2">Cost</th></tr>
            <tr><th>Gold</th><th>Bars</th></tr>
            <tr><th scope="row" rowspan="2">Watering Can</th><td>2000</td><td>5 Copper</td></tr>
            <tr><td>5000</td><td>5 Iron</td></tr></table></article>""")
        copper = next(line for line in text.splitlines() if "5 Copper" in line)
        iron = next(line for line in text.splitlines() if "5 Iron" in line)
        self.assertIn("Tool: Watering Can", copper)
        self.assertIn("Cost / Gold: 2000", copper)
        self.assertIn("Tool: Watering Can", iron)
        self.assertIn("Cost / Gold: 5000", iron)

    def test_short_recipe_list_and_heading_survive_chunking(self):
        text = self.extract("""<article><h2>Recipe</h2><ul>
            <li>Four oak boards</li><li>Two iron bars</li><li>One ruby</li>
            </ul><h2>Crafting station</h2><p>Use the workbench.</p></article>""")
        windows = passage_windows(text)
        recipe = next(window for window in windows if "Four oak boards" in window)
        self.assertIn("Recipe", recipe)
        self.assertIn("Two iron bars", recipe)
        self.assertIn("One ruby", recipe)
        self.assertIn("Crafting station", text)

    def test_source_section_boundaries_survive_extraction_for_parent_grouping(self):
        text = self.extract("<article><h2>Attributes</h2><p>Strength: 12.</p><h2>Location</h2><p>Found in the cave.</p></article>")
        self.assertIn("## Attributes\n", text)
        self.assertIn("## Location\n", text)

    def test_query_focusing_keeps_selected_passages_in_original_source_order(self):
        html = "<article><h2>Requirements</h2><p>A permit is required.</p><h2>Ashen Sigil</h2><p>Ashen Sigil is obtained from the keeper.</p></article>"
        text = WebSearchTool()._extract_wiki_content(BeautifulSoup(html, "html.parser"), "https://example.org/guide", "Ashen Sigil")
        self.assertLess(text.index("Requirements"), text.index("Ashen Sigil"))

    def test_long_section_keeps_one_boundary_after_extraction_and_rechunking(self):
        from rpgagents.tools.hybrid_retrieval import document_chunks
        html = "<article><h2>Moonveil requirements</h2>" + "".join(f"<p>Attribute entry {i} has a documented requirement. " + "Supporting explanation. " * 15 + "</p>" for i in range(5)) + "</article>"
        text = self.extract(html)
        chunks = document_chunks(text, "source")
        self.assertGreater(len(chunks), 1)
        self.assertEqual(len({meta["parent_id"] for _, meta in chunks}), 1)

    def test_distinct_source_sections_with_equal_heading_text_keep_separate_parents(self):
        from rpgagents.tools.hybrid_retrieval import document_chunks
        text = self.extract("<article><h2>Requirements</h2><p>Strength: 12.</p><h2>Requirements</h2><p>Strength: 20.</p></article>")
        chunks = document_chunks(text, "source")
        self.assertEqual(len({meta["parent_id"] for _, meta in chunks}), 2)

    def test_plain_short_facts_are_not_discarded_as_headings(self):
        text = "Copper Watering Can\n2000 gold\nFive copper bars\nAvailable from the blacksmith."
        windows = passage_windows(text, limit=75)
        joined = "\n".join(windows)
        for fact in text.splitlines():
            self.assertIn(fact, joined)

    def test_portable_infobox_and_definition_list_keep_labels(self):
        text = self.extract("""<div class="mw-parser-output"><aside class="portable-infobox">
            <h2>Silver Blade</h2><div class="pi-data"><h3 class="pi-data-label">Weight</h3>
            <div class="pi-data-value">6.5</div></div></aside>
            <dl><dt>Upgrade material</dt><dd>Star stone</dd></dl></div>""",
            "https://example.fandom.com/wiki/Silver_Blade")
        self.assertIn("Weight: 6.5", text)
        self.assertIn("Upgrade material: Star stone", text)

    def test_inline_markup_keeps_word_boundaries_and_navigation_is_removed(self):
        text = self.extract("""<article><nav><p>Navigation advertisement</p></nav>
            <h2>Where to find it</h2><p>Recover <a>the key</a> from <b>the keeper</b>.</p>
            <table class="navbox"><tr><td>Unrelated guide menu</td></tr></table></article>""")
        self.assertIn("Recover the key from the keeper", text)
        self.assertNotIn("Navigation advertisement", text)
        self.assertNotIn("Unrelated guide menu", text)

    def test_search_keeps_six_alternatives_and_marks_snippet_fallback(self):
        candidates = [{"title": f"Crafting requirements {index}",
                       "href": f"https://example.wiki.gg/wiki/Recipe_{index}",
                       "body": "Crafting requirements include four boards and two bars at a workbench."}
                      for index in range(6)]
        with patch.object(WebSearchTool, "_search_with_serper", return_value=candidates), patch.object(
            WebSearchTool, "_search_with_duckduckgo", return_value=[]
        ), patch("rpgagents.tools.web_search_tool.requests.get", return_value=SimpleNamespace(status_code=403)):
            results = WebSearchTool().search("Example Game", "What are the crafting requirements?")
        self.assertEqual(len(results), 6)
        self.assertEqual({result["content_kind"] for result in results}, {"snippet"})

    def test_fetched_page_is_marked_separately_from_snippet(self):
        candidate = {"title": "Crafting requirements", "href": "https://example.wiki.gg/wiki/Recipe",
                     "body": "Read the crafting requirements in our full guide to constructing a workbench."}
        html = b"<article><p>Crafting a workbench requires four wooden boards and two iron bars.</p></article>"
        with patch.object(WebSearchTool, "_search_with_serper", return_value=[candidate]), patch.object(
            WebSearchTool, "_search_with_duckduckgo", return_value=[]
        ), patch("rpgagents.tools.web_search_tool.requests.get", return_value=SimpleNamespace(status_code=200, content=html)):
            results = WebSearchTool().search("Example Game", "What are the crafting requirements?")
        self.assertEqual(results[0]["content_kind"], "page")
        self.assertIn("four wooden boards", results[0]["content"])

    def test_maintained_wikis_are_trusted_without_trusting_lookalike_hosts(self):
        for domain in ("terraria.wiki.gg", "minecraft.wiki", "stardewvalleywiki.com", "en.uesp.net",
                       "hollowknight.wiki", "minecraft.net", "counter-strike.net"):
            with self.subTest(domain=domain):
                self.assertTrue(is_trusted_source(f"https://{domain}/guide"))
                self.assertFalse(is_trusted_source(f"https://{domain}.example.com/guide"))

    def test_maintained_wiki_search_replaces_abandoned_site_bias(self):
        queries = []
        def search(tool, query):
            queries.append(query)
            return [{"title": "Dash location", "href": "https://hollowknight.wiki/w/Dash",
                     "body": "The dash is found in the eastern area after you defeat the guardian."}]
        with patch.object(WebSearchTool, "_search_with_serper", new=search), patch.object(
            WebSearchTool, "_search_with_duckduckgo", return_value=[]
        ), patch("rpgagents.tools.web_search_tool.requests.get", return_value=SimpleNamespace(status_code=403)):
            WebSearchTool().search("Hollow Knight", "Where do I find the dash?")
        self.assertTrue(any("site:hollowknight.wiki" in query for query in queries))
        self.assertFalse(any("fandom" in query for query in queries))


if __name__ == "__main__":
    unittest.main()
