import json
import subprocess
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch

import httpx
from groq import Groq

from rpgagents.tools import answer_evidence
from rpgagents.tools.answer_evidence import EvidencePassage, RetrievalResult, assess_evidence


class ProviderAvailabilityTests(unittest.TestCase):
    def setUp(self):
        self.passages = [EvidencePassage("p1", "Defusing takes 5 seconds with a kit.", "guide.txt")]
        self.decision = {"fully_answers": True, "current_status_supported": False,
            "requirements": [{"question": "Time with a kit", "answer": "5 seconds", "status": "supported",
                "evidence": [{"passage_id": "p1", "quote": self.passages[0].text}]}]}
        self.now = 100.0
        self.sleeps = []
        self.calls = []
        self.responses = []
        self.clients = []
        self.handler = None
        self.real_groq = Groq
        runtime = tempfile.TemporaryDirectory()
        self.addCleanup(runtime.cleanup)
        patches = [patch.dict("os.environ", {"GROQ_API_KEY": "test-key-private", "LORE_X_RUNTIME_DIR": runtime.name}),
                   patch("time.time", side_effect=lambda: self.now),
                   patch.object(answer_evidence, "PROVIDER_MAX_WAIT_SECONDS", 1.0, create=True),
                   patch("time.monotonic", side_effect=lambda: self.now),
                   patch("time.sleep", side_effect=self.sleep),
                   patch("groq.Groq", side_effect=self.client)]
        for item in patches:
            item.start()
            self.addCleanup(item.stop)
        self.addCleanup(lambda: [client.close() for client in self.clients])

    def sleep(self, seconds):
        self.sleeps.append(seconds)
        self.now += seconds

    def client(self, **kwargs):
        client = self.real_groq(**kwargs, http_client=httpx.Client(transport=httpx.MockTransport(self.transport)))
        self.clients.append(client)
        return client

    def transport(self, request):
        self.calls.append(json.loads(request.content))
        return self.handler(request) if self.handler else self.responses.pop(0)

    def success(self, *, headers=None, content=None):
        return httpx.Response(200, headers=headers, json={
            "id": "completion-test", "object": "chat.completion", "created": 1,
            "model": answer_evidence.ASSESSMENT_MODEL,
            "choices": [{"index": 0, "finish_reason": "stop", "message": {
                "role": "assistant", "content": content if content is not None else json.dumps(self.decision)}}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120},
        })

    def limited(self, headers=None):
        return httpx.Response(429, headers=headers, json={"error": {
            "message": "private raw body test-key-private", "type": "rate_limit_exceeded"}})

    def assess(self, query="Time with a kit?"):
        return assess_evidence("CS2", query, self.passages)

    def diagnostics(self, assessment):
        self.assertIsInstance(getattr(assessment, "diagnostics", None), dict)
        return assessment.diagnostics

    def test_success_records_status_allowlisted_quota_headers_and_token_usage(self):
        self.responses = [self.success(headers={"x-ratelimit-remaining-tokens": "1000",
            "x-ratelimit-reset-tokens": "7.66s", "authorization": "private-header"})]
        result = self.assess()
        self.assertTrue(result.complete)
        diagnostics = self.diagnostics(result)
        self.assertEqual(diagnostics["status_code"], 200)
        self.assertEqual(diagnostics["provider_calls"], 1)
        self.assertEqual(diagnostics["headers"], {"x-ratelimit-remaining-tokens": "1000",
                                                "x-ratelimit-reset-tokens": "7.66s"})
        self.assertEqual(diagnostics["usage"], {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120})
        serialized = json.dumps(result.to_dict())
        self.assertNotIn("private-header", serialized)
        self.assertNotIn("test-key-private", serialized)

    def test_assessor_payload_omits_internal_chunk_metadata_but_preserves_evidence_scope(self):
        metadata = {"source": "guide.txt", "title": "Guide", "parent_id": "long-internal-chunk-id",
            "chunk_index": 14, "chunk_count": 77, "section_heading": "Already in source text",
            "game_id": "counter_strike_2", "platform": "PC", "mode": "competitive",
            "version": "2", "season": "24", "retrieved_at": "2026-10-08T00:00:00Z",
            "published_at": "2026-10-01T00:00:00Z", "updated_at": "2026-10-02T00:00:00Z",
            "content_kind": "page"}
        original = metadata.copy()
        self.passages = [EvidencePassage("p1", self.passages[0].text, "guide.txt", "Guide", metadata)]
        self.responses = [self.success()]
        assessed = self.assess()
        self.assertTrue(assessed.complete)
        supplied = json.loads(self.calls[0]["messages"][1]["content"])["passages"][0]
        self.assertEqual(supplied["text"], self.passages[0].text)
        self.assertEqual(supplied["source"], "guide.txt")
        self.assertEqual(supplied["title"], "Guide")
        self.assertEqual(supplied["metadata"], {key: metadata[key] for key in (
            "game_id", "platform", "mode", "version", "season", "retrieved_at",
            "published_at", "updated_at", "content_kind")})
        self.assertEqual(metadata, original)
        self.assertEqual(assessed.to_dict()["passages"][0]["metadata"], original)

    def test_rate_limit_preserves_error_class_without_logging_raw_body(self):
        self.responses = [self.limited({"retry-after": "120"})]
        with self.assertLogs(answer_evidence.logger, level="WARNING") as logs:
            result = self.assess()
        self.assertFalse(result.complete)
        self.assertEqual(result.error, "RateLimitError")
        diagnostics = self.diagnostics(result)
        self.assertEqual(diagnostics["status_code"], 429)
        self.assertEqual(diagnostics["error_class"], "RateLimitError")
        self.assertEqual(diagnostics["cooldown_seconds"], 120.0)
        self.assertEqual(len(self.calls), 1)
        self.assertNotIn("private raw body", json.dumps(result.to_dict()) + str(logs.output))
        self.assertNotIn("test-key-private", json.dumps(result.to_dict()) + str(logs.output))

    def test_json_object_assessment_avoids_strict_schema_rejection_and_second_quota_charge(self):
        def provider(request):
            payload = json.loads(request.content)
            if payload["response_format"]["type"] == "json_schema":
                return httpx.Response(400, json={"error": {"code": "json_validate_failed"}})
            if len(self.calls) > 1:
                return self.limited({"retry-after": "120"})
            return self.success()
        self.handler = provider
        result = self.assess()
        self.assertTrue(result.complete)
        self.assertIn("5 seconds", RetrievalResult("CS2", "Time?", "cache", result).answer())
        self.assertEqual(len(self.calls), 1)
        self.assertEqual(self.calls[0]["response_format"], {"type": "json_object"})
        self.assertIn('"additionalProperties": false', self.calls[0]["messages"][0]["content"])
        self.assertEqual(result.diagnostics["provider_calls"], 1)

    def test_json_object_assessment_rejects_malformed_schema_and_invented_quotes(self):
        for content in ("not json", json.dumps({"fully_answers": True}),
                        json.dumps(dict(self.decision, requirements=[{
                            "question": "Time?", "status": "supported", "evidence": [{
                                "passage_id": "p1", "quote": "Invented answer"}]}]))):
            with self.subTest(content=content):
                self.calls.clear()
                self.responses = [self.success(content=content)]
                result = self.assess()
                self.assertFalse(result.complete)
                self.assertIsNotNone(result.error)
                self.assertEqual(len(self.calls), 1)
                answer = RetrievalResult("CS2", "Time?", "none", result).answer()
                self.assertIn("unavailable", answer)
                self.assertNotIn("Invented answer", answer)

    def test_rate_limit_and_cooldown_answers_explain_when_to_retry(self):
        self.responses = [self.limited({"retry-after": "120"})]
        for result in (self.assess(), self.assess()):
            with self.subTest(error=result.error):
                answer = RetrievalResult("CS2", "Time?", "none", result).answer()
                self.assertIn("rate limit", answer.lower())
                self.assertIn("120 seconds", answer)
                self.assertNotIn("5 seconds", answer)
                self.assertNotIn("test-key-private", answer)
        self.assertEqual(len(self.calls), 1)

    def test_other_bad_requests_are_not_retried(self):
        for body in ({"error": {"code": "model_not_found"}}, {"error": {"code": "json_validate_failed"}},
                     {"error": {"message": "json_validate_failed"}},
                     {"error": "json_validate_failed"}):
            with self.subTest(body=body):
                self.calls.clear()
                self.responses = [httpx.Response(400, json=body), self.success()]
                result = self.assess()
                self.assertEqual(result.error, "BadRequestError")
                self.assertEqual(len(self.calls), 1)

    def test_json_generation_failure_with_exhausted_quota_is_not_retried(self):
        self.responses = [httpx.Response(400, headers={"x-ratelimit-remaining-tokens": "0",
            "x-ratelimit-reset-tokens": "2m"}, json={"error": {"code": "json_validate_failed"}}), self.success()]
        result = self.assess()
        self.assertFalse(result.complete)
        self.assertEqual(len(self.calls), 1)
        self.assertEqual(result.diagnostics["cooldown_seconds"], 120.0)

    def test_long_retry_after_skips_next_request_without_sleeping_or_retrying(self):
        self.responses = [self.limited({"retry-after": "120"}), self.success()]
        self.assess()
        skipped = self.assess()
        self.assertEqual(len(self.calls), 1)
        self.assertEqual(self.sleeps, [])
        self.assertFalse(skipped.complete)
        self.assertEqual(skipped.error, "ProviderCooldownError")
        diagnostics = self.diagnostics(skipped)
        self.assertEqual(diagnostics["provider_calls"], 0)
        self.assertTrue(diagnostics["cooldown_skipped"])
        self.assertEqual(diagnostics["source_error_class"], "RateLimitError")

    def test_rate_limit_survives_fresh_worker_and_runtime_directory_is_isolated(self):
        self.responses = [self.limited({"retry-after": "120"}), self.success()]
        self.assess()
        with tempfile.TemporaryDirectory() as other, patch.dict("os.environ", {"LORE_X_RUNTIME_DIR": other}):
            self.assertTrue(self.assess().complete)
        self.now += 10
        child = subprocess.run([sys.executable, "-c", """
from unittest.mock import patch
from rpgagents.tools.answer_evidence import _provider_slot, ProviderCooldownError
details = {}
try:
    with patch('time.time', return_value=110), _provider_slot('test-key-private', details):
        raise AssertionError('Second worker bypassed cooldown')
except ProviderCooldownError:
    print(details['cooldown_seconds'])
"""], timeout=20, capture_output=True, text=True)
        self.assertEqual(child.returncode, 0, child.stderr)
        self.assertEqual(float(child.stdout), 110.0)
        skipped = self.assess()
        self.assertEqual(skipped.error, "ProviderCooldownError")
        self.assertEqual(self.diagnostics(skipped)["cooldown_seconds"], 110.0)
        self.assertEqual(len(self.calls), 2)

    def test_short_cooldown_waits_once_then_allows_a_new_call(self):
        self.responses = [self.success(headers={"x-ratelimit-remaining-tokens": "0",
            "x-ratelimit-reset-tokens": "0.25s"}), self.success()]
        self.assertTrue(self.assess().complete)
        result = self.assess()
        self.assertTrue(result.complete)
        self.assertEqual(self.sleeps, [0.25])
        self.assertEqual(len(self.calls), 2)
        self.assertEqual(self.diagnostics(result)["waited_seconds"], 0.25)

    def test_short_provider_rate_limit_waits_and_recovers_with_same_evidence(self):
        self.responses = [self.limited({"retry-after": "19"}), self.success()]
        result = self.assess()
        self.assertTrue(result.complete)
        self.assertIn("5 seconds", RetrievalResult("CS2", "Time?", "none", result).answer())
        self.assertEqual(len(self.calls), 2)
        self.assertEqual(self.calls[0], self.calls[1])
        self.assertEqual(self.sleeps, [19.0])
        self.assertEqual(result.diagnostics["provider_calls"], 2)
        self.assertEqual(result.diagnostics["rate_limit_retries"], 1)
        self.assertEqual(result.diagnostics["waited_seconds"], 19.0)
        self.assertNotIn("private raw body", json.dumps(result.to_dict()))

    def test_short_rate_limit_recovery_stops_after_one_retry_and_keeps_new_delay(self):
        self.responses = [self.limited({"retry-after": "19"}), self.limited({"retry-after": "9"}), self.success()]
        result = self.assess()
        self.assertFalse(result.complete)
        self.assertEqual(result.error, "RateLimitError")
        self.assertEqual(len(self.calls), 2)
        self.assertEqual(self.sleeps, [19.0])
        answer = RetrievalResult("CS2", "Time?", "none", result).answer()
        self.assertIn("9 seconds", answer)
        self.assertNotIn("5 seconds", answer)

    def test_daily_request_reset_outlasts_short_retry_after(self):
        self.responses = [self.limited({"retry-after": "2", "x-ratelimit-remaining-requests": "0",
            "x-ratelimit-reset-requests": "6h12m3.5s"}), self.success()]
        initial = self.assess()
        self.now += 3
        skipped = self.assess()
        self.assertEqual(len(self.calls), 1)
        self.assertFalse(skipped.complete)
        self.assertEqual(self.diagnostics(initial)["cooldown_seconds"], 22323.5)
        self.now += 22323.5
        self.assertTrue(self.assess().complete)
        self.assertEqual(len(self.calls), 2)

    def test_success_with_exhausted_quota_prevents_next_call_until_reset(self):
        self.responses = [self.success(headers={"x-ratelimit-remaining-tokens": "0",
            "x-ratelimit-reset-tokens": "2m3s"}), self.success()]
        self.assertTrue(self.assess().complete)
        self.assertFalse(self.assess().complete)
        self.assertEqual(len(self.calls), 1)
        self.assertEqual(self.sleeps, [])

    def test_malformed_quota_headers_are_omitted_and_use_bounded_default_cooldown(self):
        self.responses = [self.limited({"retry-after": "test-key-private",
            "x-ratelimit-reset-requests": "infinity", "x-ratelimit-remaining-tokens": "raw-body"}), self.success()]
        result = self.assess()
        self.assertEqual(self.diagnostics(result)["headers"], {})
        self.assertEqual(self.diagnostics(result)["cooldown_seconds"], 30.0)
        self.assertFalse(self.assess().complete)
        self.assertEqual(len(self.calls), 1)
        self.assertNotIn("test-key-private", json.dumps(result.to_dict()))

    def test_provider_error_answer_explains_availability_and_hides_unverified_text(self):
        self.responses = [self.limited({"retry-after": "120"})]
        result = self.assess()
        answer = RetrievalResult("CS2", "Time?", "none", result).answer()
        self.assertIn("unavailable", answer.lower())
        self.assertIn("try again", answer.lower())
        self.assertNotIn("5 seconds", answer)
        self.assertNotIn("specific", answer)

    def test_oversized_request_fails_closed_without_retry_or_invented_reset(self):
        self.responses = [httpx.Response(413, json={"error": {
            "message": "private oversized request test-key-private", "type": "invalid_request_error"}}), self.success()]
        with self.assertLogs(answer_evidence.logger, level="WARNING") as logs:
            result = self.assess()
        self.assertFalse(result.complete)
        self.assertEqual(result.error, "APIStatusError")
        self.assertEqual(len(self.calls), 1)
        diagnostics = self.diagnostics(result)
        self.assertEqual(diagnostics["status_code"], 413)
        self.assertEqual(diagnostics["provider_calls"], 1)
        self.assertNotIn("cooldown_seconds", diagnostics)
        self.assertNotIn("private oversized", json.dumps(result.to_dict()) + str(logs.output))
        self.assertTrue(self.assess().complete)
        self.assertEqual(len(self.calls), 2)

    def test_invalid_assessment_keeps_usage_and_does_not_contaminate_later_diagnostics(self):
        self.responses = [self.success(content="not json"), self.success()]
        failed = self.assess()
        self.assertEqual(failed.error, "JSONDecodeError")
        self.assertEqual(self.diagnostics(failed)["usage"]["total_tokens"], 120)
        success = self.assess()
        self.assertTrue(success.complete)
        self.assertNotIn("error_class", self.diagnostics(success))
        self.assertIsNot(failed.diagnostics, success.diagnostics)

    def test_empty_assessments_keep_independent_serializable_diagnostics(self):
        first = assess_evidence("CS2", "First?", [])
        second = assess_evidence("CS2", "Second?", [])
        self.diagnostics(first)["retrieval"] = {"mode": "hybrid"}
        self.assertEqual(second.to_dict()["diagnostics"], {})
        self.assertEqual(self.calls, [])
        self.assertEqual(json.loads(json.dumps(first.to_dict()))["diagnostics"], {"retrieval": {"mode": "hybrid"}})

    def test_concurrent_request_has_bounded_backpressure_and_separate_diagnostics(self):
        entered, release = threading.Event(), threading.Event()
        results = []
        def block_provider(request):
            entered.set()
            if not release.wait(timeout=5):
                raise RuntimeError("Test provider was not released")
            return self.success()
        self.handler = block_provider
        with patch.object(answer_evidence, "PROVIDER_MAX_WAIT_SECONDS", 0.0, create=True):
            thread = threading.Thread(target=lambda: results.append(self.assess("First request")))
            thread.start()
            try:
                self.assertTrue(entered.wait(timeout=5))
                busy = self.assess("Second request")
            finally:
                release.set()
                thread.join(timeout=5)
        self.assertEqual(len(self.calls), 1)
        self.assertEqual(busy.error, "ProviderBusyError")
        self.assertEqual(self.diagnostics(busy)["provider_calls"], 0)
        self.assertTrue(results[0].complete)
        self.assertEqual(self.diagnostics(results[0])["provider_calls"], 1)
        self.assertNotIn("error_class", results[0].diagnostics)

    def test_timeouts_and_connection_failures_fail_closed_without_sdk_retries(self):
        for transport_error, expected in ((httpx.ReadTimeout, "APITimeoutError"), (httpx.ConnectError, "APIConnectionError")):
            with self.subTest(error=expected):
                def fail(request):
                    raise transport_error("private transport details", request=request)
                self.handler = fail
                self.calls.clear()
                result = self.assess()
                self.assertFalse(result.complete)
                self.assertEqual(result.error, expected)
                self.assertEqual(len(self.calls), 1)
                self.assertNotIn("status_code", self.diagnostics(result))
                self.assertEqual(self.diagnostics(result)["provider_calls"], 1)
                self.assertNotIn("cooldown_seconds", self.diagnostics(result))
                answer = RetrievalResult("CS2", "Time?", "none", result).answer()
                self.assertIn("unavailable", answer)
                self.assertNotIn("5 seconds", answer)
                self.assertNotIn("private transport details", json.dumps(result.to_dict()))

    def test_service_unavailable_records_503_without_retry_or_unchecked_answer(self):
        self.responses = [httpx.Response(503, json={"error": {"message": "private unavailable service"}})]
        result = self.assess()
        self.assertEqual(result.error, "InternalServerError")
        self.assertFalse(result.complete)
        self.assertEqual(self.diagnostics(result)["status_code"], 503)
        self.assertEqual(len(self.calls), 1)
        self.assertNotIn("cooldown_seconds", self.diagnostics(result))
        answer = RetrievalResult("CS2", "Time?", "none", result).answer()
        self.assertIn("unavailable", answer)
        self.assertNotIn("5 seconds", answer)
        self.assertNotIn("private unavailable service", json.dumps(result.to_dict()))

    def test_malformed_completion_envelope_keeps_received_status_and_fails_closed(self):
        self.responses = [httpx.Response(200, json={"private": "invalid completion envelope"})]
        result = self.assess()
        self.assertFalse(result.complete)
        self.assertIsNotNone(result.error)
        self.assertEqual(self.diagnostics(result)["status_code"], 200)
        self.assertEqual(len(self.calls), 1)
        self.assertIn("unavailable", RetrievalResult("CS2", "Time?", "none", result).answer())
        self.assertNotIn("invalid completion envelope", json.dumps(result.to_dict()))


if __name__ == "__main__":
    unittest.main()
