import json
import unittest
from unittest.mock import patch

from rpgagents.tools.answer_evidence import (
    EvidencePassage, RetrievalResult, assess_evidence, validate_assessment,
)


class AnswerEvidenceTests(unittest.TestCase):
    def setUp(self):
        self.passages = [EvidencePassage("p1", "Defusing takes 5 seconds with a kit.", "https://example.org/guide")]
        self.payload = {
            "fully_answers": True, "current_status_supported": False,
            "requirements": [{"question": "Time with a kit", "status": "supported",
                              "evidence": [{"passage_id": "p1", "quote": self.passages[0].text}]}],
        }

    def test_valid_support_renders_only_source_quotes_and_mapped_citations(self):
        assessed = validate_assessment(self.payload, self.passages)
        self.assertTrue(assessed.complete)
        answer = RetrievalResult("CS2", "Time with a kit?", "cache", assessed).answer()
        self.assertIn(self.passages[0].text, answer)
        self.assertIn(self.passages[0].source, answer)

    def test_missing_or_conflicting_requirement_prevents_cache_acceptance(self):
        for status in ("missing", "conflicting"):
            with self.subTest(status=status):
                payload = dict(self.payload, requirements=self.payload["requirements"] + [
                    {"question": "Time without a kit", "status": status, "evidence": []}])
                assessed = validate_assessment(payload, self.passages)
                self.assertFalse(assessed.complete)
                self.assertIn("couldn't verify", RetrievalResult("CS2", "Both times?", "web", assessed).answer())

    def test_unknown_citation_and_invented_quote_are_rejected(self):
        for reference in ({"passage_id": "p2", "quote": self.passages[0].text},
                          {"passage_id": "p1", "quote": "Defusing takes 10 seconds without a kit."},
                          {"passage_id": "p1", "quote": ""}):
            with self.subTest(reference=reference):
                payload = dict(self.payload, requirements=[dict(self.payload["requirements"][0], evidence=[reference])])
                with self.assertRaises(ValueError):
                    validate_assessment(payload, self.passages)

    def test_supported_requirement_must_cite_evidence(self):
        self.payload["requirements"][0]["evidence"] = []
        with self.assertRaises(ValueError):
            validate_assessment(self.payload, self.passages)

    def test_incomplete_and_unverified_current_status_fail_closed(self):
        self.assertFalse(validate_assessment(dict(self.payload, fully_answers=False), self.passages).complete)
        assessed = validate_assessment(self.payload, self.passages, needs_current=True)
        self.assertFalse(assessed.complete)
        self.assertIn("current", RetrievalResult("CS2", "Latest timing?", "web", assessed).answer())

    def test_provider_failure_and_malformed_json_do_not_return_unchecked_text(self):
        for result in (RuntimeError("offline"), "not json", json.dumps({"fully_answers": True})):
            kwargs = {"side_effect": result} if isinstance(result, Exception) else {"return_value": result}
            with self.subTest(result=str(result)), patch("rpgagents.tools.answer_evidence._request_assessment", **kwargs):
                assessed = assess_evidence("CS2", "Time?", self.passages)
                self.assertFalse(assessed.complete)
                self.assertTrue(assessed.error)
                self.assertNotIn("5 seconds", RetrievalResult("CS2", "Time?", "web", assessed).answer())

    def test_empty_evidence_does_not_call_provider(self):
        with patch("rpgagents.tools.answer_evidence._request_assessment") as provider:
            self.assertFalse(assess_evidence("CS2", "Time?", []).complete)
        provider.assert_not_called()

    def test_snippet_with_unresolved_subject_cannot_support_crafting_location(self):
        text = "It is crafted using 10 Demonite Bars at an Iron or Lead Anvil."
        passages = [EvidencePassage("p1", text, "https://example.org/recipe",
            "How to make a Night's Edge", {"content_kind": "snippet"})]
        payload = dict(self.payload, requirements=[{"question": "Where do I craft Night's Edge?",
            "status": "supported", "evidence": [{"passage_id": "p1", "quote": text}]}])
        assessed = validate_assessment(payload, passages)
        self.assertFalse(assessed.complete)
        self.assertEqual(assessed.decision.requirements[0].status, "missing")
        self.assertEqual(assessed.diagnostics["evidence_vetoes"][0]["reason"],
                         "snippet_missing_subject_context")
        self.assertNotIn("Iron or Lead Anvil", RetrievalResult("Terraria", "Where?", "web", assessed).answer())

    def test_explicit_subject_and_retained_snippet_antecedent_remain_usable(self):
        for text, quote in (
            ("Night's Edge is crafted at a Demon Altar.", "Night's Edge is crafted at a Demon Altar."),
            ("Night's Edge combines four swords. It is crafted at a Demon Altar.",
             "It is crafted at a Demon Altar."),
            ("This is a recipe for Night's Edge. It is crafted at a Demon Altar.",
             "It is crafted at a Demon Altar."),
            ("This Night's Edge recipe requires a Demon Altar.",
             "This Night's Edge recipe requires a Demon Altar."),
        ):
            with self.subTest(text=text):
                passages = [EvidencePassage("p1", text, "recipe.txt", metadata={"content_kind": "snippet"})]
                payload = dict(self.payload, requirements=[{"question": "Where is Night's Edge crafted?",
                    "status": "supported", "evidence": [{"passage_id": "p1", "quote": quote}]}])
                self.assertTrue(validate_assessment(payload, passages).complete)

    def test_assessor_preserves_source_veto_diagnostics_with_provider_diagnostics(self):
        text = "Its location is near the lake."
        passages = [EvidencePassage("p1", text, "guide.txt", metadata={"content_kind": "snippet"})]
        payload = dict(self.payload, requirements=[{"question": "Where?", "status": "supported",
            "evidence": [{"passage_id": "p1", "quote": text}]}])
        with patch("rpgagents.tools.answer_evidence._request_assessment", return_value=json.dumps(payload)):
            assessed = assess_evidence("Game", "Where?", passages)
        self.assertFalse(assessed.complete)
        self.assertIn("provider", assessed.diagnostics)
        self.assertIn("evidence_vetoes", assessed.diagnostics)
