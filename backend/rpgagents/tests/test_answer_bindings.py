"""Answer grounding regressions; provider responses are controlled, not accuracy labels."""
import json
import unittest
from unittest.mock import patch

from rpgagents.tools.answer_evidence import EvidencePassage, RetrievalResult, assess_evidence


class AnswerBindingTests(unittest.TestCase):
    def assess(self, text, quote, answer=None, *, title="", question="Who gives the summoning item?"):
        passage = EvidencePassage("p1", text, "https://example.org/guide", title)
        requirement = {"question": question, "status": "supported",
                       "evidence": [{"passage_id": "p1", "quote": quote}]}
        if answer is not None:
            requirement["answer"] = answer
        payload = {"fully_answers": True, "current_status_supported": False, "requirements": [requirement]}
        with patch("rpgagents.tools.answer_evidence._request_assessment", return_value=json.dumps(payload)):
            assessment = assess_evidence("Fixture Game", question, [passage])
        self.assertIsNone(assessment.error, "Grounding gaps are incomplete evidence, not provider outages")
        return assessment, RetrievalResult("Fixture Game", question, "web", assessment).answer()

    def test_provider_cannot_mark_a_fact_supported_without_an_explicit_answer(self):
        assessment, rendered = self.assess("She gives you the ring.", "She gives you the ring.")
        self.assertFalse(assessment.complete)
        self.assertNotIn("She gives", rendered)

    def test_nearby_antecedent_is_retained_in_the_rendered_source_quote(self):
        text = "Speak to Melina at the Gatefront Ruins. Agree to her accord, and she gives you the Spectral Steed Whistle."
        assessment, rendered = self.assess(text, "Agree to her accord, and she gives you the Spectral Steed Whistle.", "Melina")
        self.assertTrue(assessment.complete)
        self.assertIn(text, rendered)
        self.assertIn("Source: https://example.org/guide", rendered)

    def test_answer_in_an_unrelated_sentence_does_not_validate_the_selected_quote(self):
        text = "Melina is mentioned in the introduction. " + "Unrelated directions. " * 30 + "She gives you the ring."
        assessment, rendered = self.assess(text, "She gives you the ring.", "Melina")
        self.assertFalse(assessment.complete)
        self.assertNotIn("She gives", rendered)

    def test_page_title_cannot_supply_the_answer_missing_from_source_text(self):
        assessment, rendered = self.assess("I bequeath this ring to you.", "I bequeath this ring to you.", "Melina", title="Melina")
        self.assertFalse(assessment.complete)
        self.assertNotIn("bequeath", rendered)

    def test_context_expansion_does_not_cross_a_paragraph_or_heading(self):
        for separator in ("\n\n", "\n## Another character\n"):
            with self.subTest(separator=separator):
                text = "Speak to Melina." + separator + "She gives you the ring."
                assessment, _ = self.assess(text, "She gives you the ring.", "Melina")
                self.assertFalse(assessment.complete)

    def test_pronoun_is_not_a_standalone_answer_to_a_who_question(self):
        assessment, _ = self.assess("She gives you the ring.", "She gives you the ring.", "She")
        self.assertFalse(assessment.complete)

    def test_missing_source_value_does_not_render_a_model_invented_answer(self):
        assessment, rendered = self.assess("The blade is crafted at an anvil.", "The blade is crafted at an anvil.", "Altar",
                                          question="Where is the blade crafted?")
        self.assertFalse(assessment.complete)
        self.assertNotIn("Altar", rendered)
        self.assertNotIn("anvil", rendered)

    def test_bound_answer_keeps_its_full_sentence_and_attribute_labels(self):
        assessment, rendered = self.assess("The sword requires 12 Strength, 18 Dexterity and 23 Intelligence.", "12", "12",
                                          question="How much Strength does the sword require?")
        self.assertTrue(assessment.complete)
        self.assertIn("12 Strength, 18 Dexterity and 23 Intelligence", rendered)

    def test_numeric_answer_cannot_be_sliced_out_of_a_different_value(self):
        for value, fragment in (("112", "12"), ("-12", "12"), ("12.5", "12"), ("1/2", "1")):
            with self.subTest(value=value):
                assessment, rendered = self.assess(f"The required value is {value}.", fragment, fragment,
                                                  question="What value is required?")
                self.assertFalse(assessment.complete)
                self.assertNotIn(fragment + "\n", rendered)

    def test_identity_binding_omits_citations_that_do_not_name_the_answer(self):
        text = "Melina gives you the whistle. A merchant sells a ring."
        payload = {"fully_answers": True, "current_status_supported": False, "requirements": [
            {"question": "Who gives you the whistle?", "answer": "Melina", "status": "supported", "evidence": [
                {"passage_id": "p1", "quote": "Melina gives you the whistle."},
                {"passage_id": "p1", "quote": "A merchant sells a ring."}]}]}
        with patch("rpgagents.tools.answer_evidence._request_assessment", return_value=json.dumps(payload)):
            assessment = assess_evidence("Fixture Game", "Who gives you the whistle?", [EvidencePassage("p1", text, "guide.txt")])
        self.assertTrue(assessment.complete)
        rendered = RetrievalResult("Fixture Game", "Who?", "web", assessment).answer()
        self.assertIn("Melina", rendered)
        self.assertNotIn("merchant", rendered)

    def test_rejected_requirement_does_not_hide_an_independently_supported_fact(self):
        passages = [EvidencePassage("p1", "She gives you the Spectral Steed Whistle.", "guide.txt")]
        payload = {"fully_answers": True, "current_status_supported": False, "requirements": [
            {"question": "Who gives the whistle?", "answer": "Melina", "status": "supported",
             "evidence": [{"passage_id": "p1", "quote": passages[0].text}]},
            {"question": "What is the summoning item called?", "answer": "Spectral Steed Whistle", "status": "supported",
             "evidence": [{"passage_id": "p1", "quote": passages[0].text}]},
        ]}
        with patch("rpgagents.tools.answer_evidence._request_assessment", return_value=json.dumps(payload)):
            assessment = assess_evidence("Fixture Game", "Who gives the item and what is it called?", passages)
        self.assertIsNone(assessment.error)
        self.assertFalse(assessment.complete)
        self.assertEqual(assessment.decision.requirements[0].status, "missing")
        self.assertEqual(assessment.decision.requirements[1].status, "supported")
        self.assertIn("Spectral Steed Whistle", RetrievalResult("Fixture Game", "Who and what?", "web", assessment).answer())


if __name__ == "__main__":
    unittest.main()
