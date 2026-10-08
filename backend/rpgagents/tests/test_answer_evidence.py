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
