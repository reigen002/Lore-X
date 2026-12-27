from contextlib import redirect_stdout
import importlib.util
import io
import json
from pathlib import Path
import unittest
from unittest.mock import patch


def oracle_module():
    path = Path(__file__).with_name("evaluate_oracle_evidence.py")
    if not path.is_file():
        return None
    spec = importlib.util.spec_from_file_location("evaluate_oracle_evidence", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class OracleEvidenceTests(unittest.TestCase):
    def setUp(self):
        self.oracle = oracle_module()
        self.assertIsNotNone(self.oracle, "A separate oracle runner must bypass web and Chroma")

    def test_unreviewed_or_uncited_evidence_is_rejected_before_provider_io(self):
        case = {"id": "test", "game": "game", "queries": ["Where?"], "gold_answer": "Here", "facts": {"here": "here"},
                "references": ["https://example.org/guide"], "evidence_review": {"complete": True, "method": "source check", "checked_on": "2026-10-08"},
                "passages": [{"id": "p1", "text": "Here.", "source": "https://example.org/guide"}]}
        self.oracle.validate_oracle_manifest({"cases": [case]})
        for change in ({"evidence_review": {"complete": False}}, {"passages": [{"id": "p1", "text": "Here.", "source": "https://unreviewed.org"}]}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.oracle.validate_oracle_manifest({"cases": [{**case, **change}]})

    def test_real_assessor_and_renderer_use_only_supplied_passages(self):
        from rpgagents.tools import answer_evidence
        case = {"id": "portal", "game": "minecraft", "queries": ["How much obsidian without corners?"],
                "gold_answer": "Ten obsidian blocks.", "facts": {"quantity": r"\bten obsidian\b"},
                "references": ["https://minecraft.wiki/w/Nether_portal"],
                "passages": [{"id": "p1", "text": "A working Nether portal needs ten obsidian blocks when the corners are omitted.", "source": "https://minecraft.wiki/w/Nether_portal"}]}
        response = json.dumps({"fully_answers": True, "current_status_supported": False, "requirements": [{"question": "minimum blocks without corners", "answer": "ten obsidian blocks", "status": "supported", "evidence": [{"passage_id": "p1", "quote": case["passages"][0]["text"]}]}]})
        with patch.object(answer_evidence, "_request_assessment", return_value=response):
            record = self.oracle.evaluate_case(case)
        self.assertTrue(record["assessment"]["complete"])
        self.assertIn("ten obsidian", record["response"]["result"])
        self.assertEqual(record["input_passages"], case["passages"])
        self.assertFalse(record["web_calls"])
        self.assertEqual(record["assessment_calls"][0]["response"], response)
        self.assertIsNone(record["review"]["correct_and_complete"])

    def test_oracle_rejects_string_queries_and_non_list_passages(self):
        case = json.loads(self.oracle.MANIFEST.read_text(encoding="utf-8"))["cases"][0]
        for change in ({"queries": "Where?"}, {"queries": [12]}, {"passages": {"p1": case["passages"][0]}}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.oracle.validate_oracle_manifest({"cases": [{**case, **change}]})

    def test_provider_error_is_saved_safely_and_is_not_an_oracle_accuracy_success(self):
        from rpgagents.tools import answer_evidence
        case = {"id": "test", "game": "game", "queries": ["Where?"], "gold_answer": "Here.", "facts": {"here": "here"},
                "references": ["https://example.org"], "passages": [{"id": "p1", "text": "Here.", "source": "https://example.org"}]}
        with patch.object(answer_evidence, "_request_assessment", side_effect=RuntimeError("secret provider body")):
            record = self.oracle.evaluate_case(case)
        self.assertEqual(record["assessment"]["error"], "RuntimeError")
        self.assertNotIn("secret provider body", json.dumps(record))
        summary = self.oracle.summarize({"cases": [{**case, "requests": [record]}], "controls": []})
        self.assertEqual(summary["assessment_failures"], 1)
        self.assertEqual(summary["assessment_availability"]["rate"], 0.0)
        self.assertIsNone(summary["reviewed_full_answer_accuracy"]["rate"])

    def test_default_pilot_dry_run_does_not_load_production_modules_or_write_files(self):
        output = io.StringIO()
        with redirect_stdout(output), patch.object(self.oracle, "evaluate_case", side_effect=AssertionError("external I/O attempted")):
            code = self.oracle.main(["--dry-run"])
        details = json.loads(output.getvalue())
        self.assertEqual(code, 0)
        self.assertEqual(details["selected_cases"], 8)
        self.assertEqual(details["maximum_assessment_calls"], 8)
        self.assertIn("pilot", details["scope"].lower())


if __name__ == "__main__":
    unittest.main()
