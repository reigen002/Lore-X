from pathlib import Path
import json
import re
import tempfile
import unittest

from validation_support import check_isolation, evidence_text, rate, score_text


CASE = {"expectation": "answer", "facts": {
    "with kit": r"\b(?:5|five) seconds with (?:a |the )?kit\b",
    "without kit": r"\b(?:10|ten) seconds without (?:a |the )?kit\b",
}, "forbidden": [r"\b10 seconds with a kit\b"]}


class ValidationSupportTests(unittest.TestCase):
    def test_complete_answer_requires_both_timings(self):
        self.assertTrue(score_text("5 seconds with a kit and 10 seconds without a kit.", CASE).get("complete"))
        self.assertFalse(score_text("5 seconds with a kit.", CASE).get("complete", True))

    def test_contradictory_answer_fails_even_with_both_keywords(self):
        text = "5 seconds with a kit, 10 seconds without a kit. Actually it takes 10 seconds with a kit."
        self.assertFalse(score_text(text, CASE).get("complete", True))

    def test_negation_does_not_count_as_asserting_a_fact(self):
        text = "It is not 5 seconds with a kit. It takes 10 seconds without a kit."
        self.assertFalse(score_text(text, CASE).get("complete", True))

    def test_question_echo_and_url_are_not_answer_evidence(self):
        text = "Relevant information about cs2 from the web:\n\nEvidence is incomplete. Do not infer an answer to: Is it 5 seconds with a kit?"
        self.assertEqual(evidence_text(text), "")
        self.assertFalse(score_text("Source: https://example.org/5 seconds with a kit", CASE).get("complete", True))

    def test_unsupported_case_is_not_a_vacuously_correct_factual_answer(self):
        case = {"expectation": "abstain", "facts": {}, "forbidden": []}
        result = score_text("I cannot find evidence for that item in this game.", case)
        self.assertIsNone(result.get("complete", True))
        self.assertTrue(result.get("abstained"))

    def test_empty_denominator_is_unmeasured(self):
        self.assertIsNone(rate(0, 0))
        self.assertEqual(rate(1, 4), 0.25)

    def test_evaluation_cannot_target_production_or_parent(self):
        with tempfile.TemporaryDirectory() as root:
            production = Path(root) / "chroma_db"
            for invalid in (production, production / "child", Path(root)):
                with self.subTest(path=invalid), self.assertRaises(ValueError):
                    check_isolation(invalid, production)
            check_isolation(Path(root) / "evaluation", production)

    def test_manifest_has_verified_cases_and_distinct_paraphrases(self):
        manifest = json.loads(Path(__file__).with_name("retrieval_validation_cases.json").read_text(encoding="utf-8"))
        self.assertEqual(len(manifest["cases"]), 24)
        self.assertEqual(len({c["game"] for c in manifest["cases"]}), 8)
        self.assertEqual(len({c["id"] for c in manifest["cases"]}), 24)
        for case in manifest["cases"]:
            with self.subTest(case=case["id"]):
                self.assertEqual(len(set(case["queries"])), 3)
                if case.get("expectation") != "abstain":
                    self.assertTrue(case["references"])
                    self.assertTrue(score_text(case["gold_answer"], case)["complete"])
                for pattern in [*case["facts"].values(), *case.get("forbidden", [])]:
                    re.compile(pattern)
