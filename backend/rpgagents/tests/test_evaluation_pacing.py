from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import evaluate_oracle_evidence
import evaluate_retrieval
import validation_support


class FakeClock:
    def __init__(self):
        self.now = 100.0
        self.sleeps = []

    def clock(self):
        return self.now

    def sleep(self, seconds):
        self.sleeps.append(seconds)
        self.now += seconds


class EvaluationPacingTests(unittest.TestCase):
    def pacer(self, clock):
        from rpgagents.tools.answer_evidence import _duration_seconds
        helper = getattr(validation_support, "AssessmentPacer", None)
        self.assertTrue(callable(helper), "Live evaluators need one bounded quota clock")
        return helper(_duration_seconds, clock=clock.clock, sleep=clock.sleep)

    def test_observed_token_reset_uses_remaining_deadline_and_short_sleep_chunks(self):
        clock = FakeClock()
        pacer = self.pacer(clock)
        pacer.after({"headers": {"x-ratelimit-reset-tokens": "1m5.5s"}, "provider_calls": 1})
        clock.now += 10
        self.assertEqual(pacer.before(), 55.5)
        self.assertEqual(clock.sleeps, [30.0, 25.5])
        self.assertEqual(pacer.total_seconds, 55.5)
        self.assertEqual(pacer.before(), 0.0)
        pacer.after({"headers": {}, "provider_calls": 1})
        self.assertEqual(pacer.before(), 0.0)

    def test_no_quota_information_never_invents_wait_and_local_cooldown_is_respected(self):
        clock = FakeClock()
        pacer = self.pacer(clock)
        pacer.after({})
        self.assertEqual(pacer.before(), 0.0)
        pacer.after({"headers": {"x-ratelimit-reset-tokens": "6s", "retry-after": "8"},
                     "cooldown_seconds": 9, "provider_calls": 0, "cooldown_skipped": True})
        self.assertEqual(pacer.before(), 9.0)
        self.assertEqual(clock.sleeps, [9.0])

    def test_exhausted_daily_request_quota_stops_without_sleeping_for_a_day(self):
        clock = FakeClock()
        pacer = self.pacer(clock)
        pacer.after({"headers": {"x-ratelimit-remaining-requests": "0", "x-ratelimit-reset-requests": "1d"}, "provider_calls": 1})
        with self.assertRaises(RuntimeError):
            pacer.before()
        self.assertEqual(clock.sleeps, [])
        self.assertIn("request quota", pacer.stop_reason)

    def test_shared_pacer_covers_assessments_across_observer_contexts_and_separates_service_time(self):
        from rpgagents.tools import answer_evidence
        clock = FakeClock()
        pacer = self.pacer(clock)
        passages = [answer_evidence.EvidencePassage("p1", "The item is here.", "https://example.org")]
        payload = json.dumps({"fully_answers": True, "current_status_supported": False, "requirements": [
            {"question": "Where is the item?", "answer": "here", "status": "supported", "evidence": [{"passage_id": "p1", "quote": "The item is here."}]}]})

        def provider_response(game, query, supplied):
            clock.now += 2
            answer_evidence._assessment_diagnostics.get().update(
                provider_calls=1, status_code=200, headers={"x-ratelimit-reset-tokens": "5s"})
            return payload

        with patch.object(answer_evidence, "_request_assessment", side_effect=provider_response):
            with validation_support.observe_assessments(answer_evidence, pacer=pacer) as first:
                assessment = answer_evidence.assess_evidence("game", "Where is the item?", passages)
            with validation_support.observe_assessments(answer_evidence, pacer=pacer) as second:
                assessment = answer_evidence.assess_evidence("game", "Where is the item?", passages)
        self.assertTrue(assessment.complete)
        self.assertEqual(first["pacing_seconds"], 0.0)
        self.assertEqual(second["pacing_seconds"], 5.0)
        self.assertEqual(second["assessment_trace"][0]["service_seconds"], 2.0)
        self.assertEqual(len(second["assessment_calls"]), 1)

    def test_both_offline_dry_runs_label_pacing_without_loading_live_services(self):
        for module in (evaluate_retrieval, evaluate_oracle_evidence):
            output = io.StringIO()
            with self.subTest(module=module.__name__), redirect_stdout(output):
                code = module.main(["--dry-run", "--pace-assessments", "--case", "cs2_defuse"])
            details = json.loads(output.getvalue())
            self.assertEqual(code, 0)
            self.assertTrue(details["pacing"]["enabled"])
            self.assertEqual(details["pacing"]["max_wait_seconds"], 120)

    def test_swallowed_pre_call_stop_is_preserved_at_observer_exit(self):
        from rpgagents.tools import answer_evidence
        clock = FakeClock()
        pacer = self.pacer(clock)
        pacer.after({"headers": {"x-ratelimit-remaining-requests": "0",
                                 "x-ratelimit-reset-requests": "1d"}})
        passages = [answer_evidence.EvidencePassage("p1", "The item is here.", "guide.txt")]
        with patch.object(answer_evidence, "_request_assessment") as provider:
            with self.assertRaises(validation_support.AssessmentPacingStopped) as caught:
                with validation_support.observe_assessments(answer_evidence, pacer=pacer) as trace:
                    # GameSearchTool catches general exceptions during retrieval.
                    try:
                        answer_evidence.assess_evidence("game", "Where?", passages)
                    except Exception:
                        pass
        provider.assert_not_called()
        self.assertIs(caught.exception.trace, trace)
        self.assertEqual(trace["assessment_calls"], [])
        self.assertIn("request quota", trace["assessment_trace"][0]["pacing_stop_reason"])

    def test_successful_final_assessment_is_not_lost_when_it_exhausts_quota(self):
        from rpgagents.tools import answer_evidence
        clock = FakeClock()
        pacer = self.pacer(clock)
        text = "The item is here."
        passages = [answer_evidence.EvidencePassage("p1", text, "guide.txt")]
        payload = json.dumps({"fully_answers": True, "current_status_supported": False,
            "requirements": [{"question": "Where?", "answer": "here", "status": "supported",
                "evidence": [{"passage_id": "p1", "quote": text}]}]})

        def response(*args):
            answer_evidence._assessment_diagnostics.get().update(provider_calls=1, status_code=200,
                headers={"x-ratelimit-remaining-requests": "0"})
            return payload

        with patch.object(answer_evidence, "_request_assessment", side_effect=response) as provider:
            with validation_support.observe_assessments(answer_evidence, pacer=pacer) as trace:
                assessed = answer_evidence.assess_evidence("game", "Where?", passages)
        self.assertTrue(assessed.complete)
        self.assertIsNotNone(pacer.stop_reason)
        self.assertEqual(len(trace["assessment_calls"]), 1)
        provider.assert_called_once()

    def stopped_evaluation(self, *, after_return):
        from rpgagents.tools import answer_evidence, game_search_tool
        clock = FakeClock()
        pacer = self.pacer(clock)
        if after_return:
            pacer.after({"headers": {"x-ratelimit-remaining-requests": "0"}})
        passage = answer_evidence.EvidencePassage("p1", "The item is here.", "https://example.org")
        case = {"id": "stopped", "game": "game", "queries": ["First?"] if after_return else ["First?", "Second?"],
                "gold_answer": "The item is here.", "facts": {"location": r"\bhere\b"},
                "references": ["https://example.org"]}
        manifest = {"cases": [case], "controls": []}
        payload = json.dumps({"fully_answers": True, "current_status_supported": False,
            "requirements": [{"question": "Where?", "answer": "here", "status": "supported",
                "evidence": [{"passage_id": "p1", "quote": passage.text}]}]})

        def provider_response(*args):
            answer_evidence._assessment_diagnostics.get().update(provider_calls=1, status_code=200,
                headers={"x-ratelimit-remaining-requests": "0"})
            return payload

        def request(game, query):
            try:
                game_search_tool.assess_evidence(game, query, [passage])
            except validation_support.AssessmentPacingStopped:
                if not after_return:
                    raise
            return {"query": query, "http_status": 200, "response": {"result": "Observed response"},
                    "retrievals": ["Observed retrieval"], "web_calls": [{"query": query}],
                    "reranking": [{"scores": [0.9]}], "logs": ["Observed request"],
                    "used_cache": False, "seconds": 2.0}

        args = SimpleNamespace(live=True, pace_assessments=True, retrieval_mode="hybrid",
                               no_parent_context=False, max_web_rounds=2, case=None)
        with tempfile.TemporaryDirectory() as temporary, redirect_stdout(io.StringIO()), \
                patch.object(game_search_tool, "GameSearchTool"), \
                patch.object(evaluate_retrieval, "AssessmentPacer", return_value=pacer), \
                patch.object(evaluate_retrieval.LiveCacheReuseTests, "request", side_effect=request), \
                patch.object(evaluate_retrieval, "restore"), \
                patch.object(evaluate_retrieval, "snapshot", return_value=[]), \
                patch.object(evaluate_retrieval, "digest_files", return_value={}), \
                patch.object(evaluate_retrieval, "source_hashes", return_value={}), \
                patch.object(answer_evidence, "_request_assessment", side_effect=provider_response), \
                patch("fastapi.testclient.TestClient"), \
                patch.dict(sys.modules, {"rpgagents.api": SimpleNamespace(app=object())}):
            run_dir = Path(temporary)
            manifest_path = run_dir / "input.json"
            manifest_bytes = json.dumps(manifest).encode()
            manifest_path.write_bytes(manifest_bytes)
            with self.assertRaises(validation_support.AssessmentPacingStopped):
                evaluate_retrieval.execute_isolated(args, manifest, [case], manifest_path,
                    manifest_bytes, run_dir, run_dir / "production", {}, {})
            return json.loads((run_dir / "report.json").read_text(encoding="utf-8"))

    def test_stopped_request_keeps_completed_http_record_and_observed_work(self):
        report = self.stopped_evaluation(after_return=True)
        record = report["cases"][0]["requests"][0]
        self.assertEqual(report["summary"]["request_http_availability"], {"passed": 1, "total": 1, "rate": 1.0})
        self.assertEqual(record["response"], {"result": "Observed response"})
        self.assertEqual(record["retrievals"], ["Observed retrieval"])
        self.assertEqual(record["web_calls"], [{"query": "First?"}])
        self.assertEqual(record["reranking"], [{"scores": [0.9]}])
        self.assertEqual(record["logs"], ["Observed request"])
        self.assertEqual(record["error"], "AssessmentPacingStopped")
        self.assertFalse(report["execution_complete"])

    def test_stop_before_return_never_reuses_previous_request_record(self):
        report = self.stopped_evaluation(after_return=False)
        records = report["cases"][0]["requests"]
        self.assertEqual(len(records), 2)
        self.assertEqual(records[1]["query"], "Second?")
        self.assertNotIn("http_status", records[1])
        self.assertEqual(records[1]["web_calls"], [])
        self.assertEqual(report["summary"]["request_http_availability"], {"passed": 1, "total": 1, "rate": 1.0})
        self.assertEqual(report["summary"]["provider_http_availability"], {"passed": 1, "total": 1, "rate": 1.0})
        self.assertFalse(report["execution_complete"])


if __name__ == "__main__":
    unittest.main()
