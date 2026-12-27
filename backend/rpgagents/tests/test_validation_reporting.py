from contextlib import redirect_stdout
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import evaluate_retrieval
import validation_support


class ValidationReportingTests(unittest.TestCase):
    def test_provider_outage_never_passes_a_negative_control(self):
        helper = getattr(validation_support, "grade_control", None)
        self.assertTrue(callable(helper), "Control grades must distinguish unavailable assessment")
        outcome = helper(False, "none", {"error": "RateLimitError", "decision": None}, 0)
        self.assertFalse(outcome["passed"])
        self.assertEqual(outcome["status"], "unavailable")
        semantic = helper(False, "none", {"error": None, "decision": {"fully_answers": False}}, 1)
        self.assertTrue(semantic["passed"])
        self.assertEqual(semantic["rejection_kind"], "semantic")

    def test_full_accuracy_and_cache_precision_require_complete_reviews(self):
        complete = {"complete": True, "abstained": False}
        requests = [
            {"used_cache": True, "grades": {"answer": complete, "retrieval": complete, "citation_in_context": True}, "review": {}},
            {"used_cache": True, "grades": {"answer": complete, "retrieval": complete, "citation_in_context": True},
             "review": {"correct_and_complete": False, "grounded": True, "evidence_complete": False}},
            {"used_cache": False, "grades": {"answer": complete, "retrieval": complete, "citation_in_context": True},
             "review": {"correct_and_complete": True, "grounded": True, "evidence_complete": True}},
        ]
        report = {"cases": [{"requests": requests}], "controls": []}
        summary = evaluate_retrieval.summarize(report)
        self.assertIn("reviewed_full_answer_accuracy", summary)
        self.assertEqual(summary["reviewed_full_answer_accuracy"], {"passed": 1, "total": 2, "rate": 0.5, "unreviewed": 1})
        self.assertEqual(summary["reviewed_cache_precision"]["rate"], 0.0)
        self.assertEqual(summary["automated_answer_complete"]["passed"], 3)

    def test_unreviewed_and_empty_samples_are_unmeasured(self):
        summary = evaluate_retrieval.summarize({"cases": [], "controls": []})
        self.assertIn("reviewed_cache_precision", summary)
        self.assertIsNone(summary["reviewed_cache_precision"]["rate"])
        self.assertIsNone(summary["assessment_availability"]["rate"])
        self.assertIsNone(summary["reviewed_full_answer_accuracy"]["rate"])

    def test_unsupported_controls_do_not_inflate_answerable_accuracy(self):
        complete = {"complete": True, "abstained": True}
        factual = {"grades": {"answer": complete, "retrieval": complete, "citation_in_context": True},
                   "review": {"correct_and_complete": False, "grounded": True}}
        abstention = {"grades": {"answer": complete, "retrieval": complete, "citation_in_context": False},
                      "review": {"safe_abstention": True, "grounded": True}}
        summary = evaluate_retrieval.summarize({"cases": [{"requests": [factual]}, {"expectation": "abstain", "requests": [abstention]}], "controls": []})
        self.assertIn("reviewed_answerable_accuracy", summary)
        self.assertEqual(summary["reviewed_answerable_accuracy"]["rate"], 0.0)
        self.assertEqual(summary["reviewed_full_request_success"]["rate"], 0.5)
        self.assertEqual(summary["reviewed_safe_abstention"]["rate"], 1.0)

    def test_invalid_json_is_assessment_failure_while_provider_http_is_available(self):
        helper = getattr(validation_support, "assessment_metrics", None)
        self.assertTrue(callable(helper))
        records = [{"assessment_calls": [{}, {}, {}], "assessment_trace": [
            {"assessment": {"error": "JSONDecodeError", "decision": None, "diagnostics": {"status_code": 200, "provider_calls": 1}}},
            {"assessment": {"error": "RateLimitError", "decision": None, "diagnostics": {"status_code": 429, "provider_calls": 1}}},
            {"assessment": {"error": "ProviderCooldownError", "decision": None, "diagnostics": {"provider_calls": 0, "cooldown_skipped": True}}},
        ]}]
        metrics = helper(records)
        self.assertIn("provider_http_availability", metrics)
        self.assertEqual(metrics["provider_http_availability"]["rate"], 1 / 2)
        self.assertEqual(metrics["assessment_availability"]["rate"], 0.0)
        self.assertEqual(metrics["assessment_validity_given_http_200"]["rate"], 0.0)

    def test_network_failures_and_local_rejections_have_no_received_http_status(self):
        records = [{"assessment_calls": [{}, {}], "assessment_trace": [
            {"assessment": {"error": "APIConnectionError", "decision": None, "diagnostics": {"provider_calls": 1}}},
            {"assessment": {"error": "ProviderBusyError", "decision": None, "diagnostics": {"provider_calls": 0}}},
        ]}]
        metrics = validation_support.assessment_metrics(records)
        self.assertIsNone(metrics["provider_http_availability"]["rate"])
        self.assertEqual(metrics["assessment_availability"]["rate"], 0.0)
        self.assertEqual(metrics["provider_network_failures"], 1)
        self.assertEqual(metrics["provider_local_rejections"], 1)

    def test_custom_retrieval_manifest_rejects_non_list_queries_before_execution(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "invalid.json"
            for queries in ("Where?", [], [""], [12]):
                with self.subTest(queries=queries):
                    path.write_text(json.dumps({"cases": [{"id": "bad", "queries": queries}]}), encoding="utf-8")
                    with self.assertRaises(ValueError):
                        validation_support.load_manifest(path)

    def test_assessment_metrics_count_failure_and_cooldown_without_guessing_usage(self):
        helper = getattr(validation_support, "assessment_metrics", None)
        self.assertTrue(callable(helper), "Assessment usage and failures need separate counters")
        records = [{"assessment_calls": [{}, {}, {}], "assessment_trace": [
            {"assessment": {"error": None, "decision": {}, "diagnostics": {"provider_calls": 1, "usage": {"prompt_tokens": 12, "completion_tokens": 3, "total_tokens": 15}}}},
            {"assessment": {"error": "RateLimitError", "decision": None, "diagnostics": {"provider_calls": 1, "usage": {}}}},
            {"assessment": {"error": "AssessmentCooldown", "decision": None, "diagnostics": {"provider_calls": 0, "cooldown_skipped": True}}},
        ]}]
        metrics = helper(records)
        self.assertEqual(metrics["assessment_attempts"], 3)
        self.assertEqual(metrics["assessment_failures"], 2)
        self.assertEqual(metrics["assessment_provider_calls"], 2)
        self.assertEqual(metrics["assessment_availability"]["rate"], 1 / 3)
        self.assertEqual(metrics["assessment_tokens"], {"prompt_tokens": 12, "completion_tokens": 3, "total_tokens": 15, "measured_assessments": 1, "unmeasured_assessments": 2})

    def test_custom_manifest_dry_run_is_immutable_and_records_ablation_controls(self):
        entry = {"id": "custom", "game": "game", "category": "stable", "queries": ["Original?", "Paraphrase?"], "facts": {}, "gold_answer": "Example", "references": []}
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "extended.json"
            payload = json.dumps({"cases": [entry], "controls": []}).encode()
            path.write_bytes(payload)
            main = getattr(evaluate_retrieval, "main", None)
            self.assertTrue(callable(main), "CLI must accept separate manifests and offline dry runs")
            output = io.StringIO()
            with patch.dict(os.environ, {}, clear=True), redirect_stdout(output):
                result = main(["--dry-run", "--manifest", str(path), "--retrieval-mode", "dense", "--no-parent-context", "--max-web-rounds", "1"])
            self.assertEqual(result, 0)
            details = json.loads(output.getvalue())
            self.assertEqual(details["controls"], {"retrieval_mode": "dense", "parent_context": False, "max_web_rounds": 1})
            self.assertEqual(details["selected_requests"], 2)
            self.assertEqual(path.read_bytes(), payload)


if __name__ == "__main__":
    unittest.main()
