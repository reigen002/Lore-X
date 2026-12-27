"""Offline API compatibility with actual managed retrieval and disposable stores."""
from contextlib import closing
import importlib.util
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

import chromadb
from chromadb.config import Settings
from fastapi.testclient import TestClient
from rpgagents.answers import SearchAnswer

from rpgagents import main
from rpgagents.conversation_store import ConversationStore
from rpgagents.tools.answer_evidence import EvidenceAssessment, EvidencePassage, RetrievalResult, validate_assessment
from rpgagents.tools.game_search_tool import GameSearchTool
from rpgagents.tools.web_search_tool import WebSearchTool
from test_persistent_cache import FixtureEmbedding


class HybridApiContractTests(unittest.TestCase):
    def test_ambiguous_followup_clarifies_without_search_and_keeps_chat_and_trace(self):
        with patch.object(WebSearchTool, "search") as web, patch("groq.Groq") as llm, self.assertLogs(
                "rpgagents.tools.game_search_tool", level="INFO") as logs:
            chat = self.client.post("/chat?details=true", json={"game_name":"Fixture Game", "message":"How do I beat him?"})
            self.assertEqual(chat.status_code, 200)
            self.assertEqual(chat.json()["outcome"], "abstained")
            self.assertIn("?", chat.json()["answer"])
            history = self.store.get_messages(chat.json()["conversation_id"])
            self.assertEqual([r["content"] for r in history], ["How do I beat him?", chat.json()["answer"]])
            self.assertIn(chat.headers["x-lorex-request-id"], " ".join(logs.output))
            self.assertNotIn("beat him", " ".join(logs.output))
            web.assert_not_called()
            llm.assert_not_called()

    def test_web_outage_is_distinct_from_a_successful_search_with_no_results(self):
        from types import SimpleNamespace
        from unittest.mock import Mock
        ddgs = Mock()
        ddgs.return_value.text.side_effect = TimeoutError("private search details")
        with patch.dict("sys.modules", {"ddgs": SimpleNamespace(DDGS=ddgs)}), patch.dict(
            "os.environ", {"SERPER_API_KEY": ""}
        ), patch("requests.get", side_effect=TimeoutError("private transport details")) as get:
            body = {"game_name": "No Fixtures", "query": "Where is the golden key?"}
            failed = self.client.post("/ask?details=true", json=body)
            self.assertEqual(failed.json()["outcome"], "retrieval_failure")
            self.assertNotIn("private", failed.text)
            self.assertIn("Search", failed.json()["result"])
            get.side_effect = None
            get.return_value = SimpleNamespace(text="<html></html>", status_code=200)
            empty = self.client.post("/ask?details=true", json=body)
            self.assertEqual(empty.json()["outcome"], "abstained")

    def test_followups_use_the_last_grounded_topic_and_preserve_original_turns(self):
        seen = []
        def search(game, query):
            seen.append(query)
            passage = EvidencePassage("p1", "Use the Silver Key to open the gate.", "guide.txt")
            assessment = validate_assessment({"fully_answers": True, "current_status_supported": False,
                "requirements": [{"question": "What opens the gate?", "answer": "Silver Key", "status": "supported",
                    "evidence": [{"passage_id": "p1", "quote": passage.text}]}]}, [passage])
            return RetrievalResult(game, query, "cache", assessment)

        with patch.object(GameSearchTool, "search", side_effect=search):
            question = "What item opens the gate?"
            followup = "Where do I find it?"
            body = {"game_name": "Fixture Game", "message": question}
            first = self.client.post("/chat?details=true", json=body).json()
            cid = first["conversation_id"]
            self.api.conversation_store = ConversationStore(self.store.db_path)
            body["conversation_id"] = cid
            self.client.post("/chat", json={**body, "message": followup})
            self.client.post("/chat", json={**body, "message": "Where is the River Shrine?"})
            self.client.post("/chat", json={"game_name": "Fixture Game", "message": followup})
            self.client.post("/ask", json={"game_name": "Fixture Game", "query": followup})
        self.assertEqual(seen, [question, "Where do I find Silver Key?", "Where is the River Shrine?", followup, followup])
        history = self.client.get(f"/conversations/{cid}/messages?details=true").json()
        self.assertEqual(history[2]["content"], followup)
        self.assertEqual(first["outcome"], "answered")
        self.assertEqual(first["route"], "cache")
        self.assertEqual(history[1]["outcome"], "answered")
        self.assertNotIn("topic", history[1])
        self.assertNotIn("outcome", self.client.get(f"/conversations/{cid}/messages").json()[1])

    def test_details_distinguish_retrieval_provider_abstention_and_partial_evidence(self):
        passage = EvidencePassage("p", "The crystal costs 15 shards.", "guide.txt")
        partial = validate_assessment({"fully_answers": False, "current_status_supported": False,
            "requirements": [{"question": "Cost?", "status": "supported", "answer": "15 shards",
                              "evidence": [{"passage_id": "p", "quote": passage.text}]},
                             {"question": "Location?", "status": "missing", "evidence": []}]}, [passage])
        for outcome, assessment in (
            ("incomplete", partial), ("abstained", EvidenceAssessment([])),
            ("provider_unavailable", EvidenceAssessment([], error="RateLimitError",
                diagnostics={"cooldown_seconds": 18.5, "raw": "private"})),
            ("retrieval_failure", EvidenceAssessment([], error="DatabaseError", diagnostics={"stage": "retrieval"})),
        ):
            with self.subTest(outcome=outcome), patch.object(GameSearchTool, "search",
                    return_value=RetrievalResult("Fixture Game", "cost", "web", assessment)):
                response = self.client.post("/ask?details=true", json={"game_name": "Fixture Game", "query": "cost"})
                self.assertEqual(response.status_code, 200)
                self.assertEqual(response.json().get("outcome"), outcome)
                self.assertNotIn("private", response.text)
                if outcome == "provider_unavailable":
                    self.assertEqual(response.json()["retry_after_seconds"], 19)
                else:
                    self.assertNotIn("retry_after_seconds", response.json())

    def test_conversation_followup_stops_at_unavailable_turn(self):
        queries = []
        def search(game, query):
            queries.append(query)
            if len(queries) == 1:
                p = EvidencePassage("p", "The Silver Key opens the gate.", "guide.txt")
                assessment = validate_assessment({"fully_answers": True, "current_status_supported": False,
                    "requirements": [{"question": query, "status": "supported", "answer": "the gate",
                        "evidence": [{"passage_id": "p", "quote": p.text}]}]}, [p])
            else:
                assessment = EvidenceAssessment([], error="APITimeoutError")
            return RetrievalResult(game, query, "cache", assessment)
        body = {"game_name": "Fixture Game"}
        with patch.object(GameSearchTool, "search", side_effect=search):
            for message in ("Tell me about the Silver Key", "Where can I find it?", "How do I use it?"):
                response = self.client.post("/chat?details=true", json={**body, "message": message})
                body["conversation_id"] = response.json()["conversation_id"]
        self.assertEqual(queries[1:], ["Where can I find Silver Key?", "How do I use it?"])
        self.assertEqual(response.json()["outcome"], "provider_unavailable")

    def test_unbound_cached_answer_is_repaired_by_web_with_the_same_chat_contract(self):
        import json
        calls = []

        def provider(game, query, passages):
            calls.append(passages)
            passage = next((p for p in passages if p.source == 'updated.txt'), passages[0])
            return json.dumps({'fully_answers': True, 'current_status_supported': False,
                'requirements': [{'question': 'What does the crystal cost?',
                    'answer': '99 shards' if len(calls) == 1 else '15 shards', 'status': 'supported',
                    'evidence': [{'passage_id': passage.id, 'quote': passage.text}]}]})

        with patch('rpgagents.tools.answer_evidence._request_assessment', side_effect=provider), patch.object(
            WebSearchTool, 'search', return_value=[{'href': 'updated.txt', 'content': 'The crystal costs 15 shards.'}]
        ):
            response = self.client.post('/chat', json={'game_name': 'Fixture Game', 'message': 'crystal cost'})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(set(response.json()), {'conversation_id', 'game_name', 'answer', 'timestamp'})
        self.assertIn('15 shards', response.json()['answer'])
        self.assertIn('Source: updated.txt', response.json()['answer'])
        self.assertNotIn('99 shards', response.json()['answer'])
        self.assertEqual(len(calls), 2)
        self.assertEqual([(row['role'], row['content']) for row in self.store.get_messages(response.json()['conversation_id'])],
                         [('user', 'crystal cost'), ('assistant', response.json()['answer'])])

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        root = Path(directory.name)
        self.store = ConversationStore(str(root / 'history.sqlite3'))
        spec = importlib.util.spec_from_file_location('rpgagents._managed_api',
            Path(__file__).resolve().parents[1] / 'src/rpgagents/api.py')
        self.api = importlib.util.module_from_spec(spec)
        with patch('rpgagents.conversation_store.ConversationStore', return_value=self.store):
            spec.loader.exec_module(self.api)
        self.client = TestClient(self.api.app, raise_server_exceptions=False, base_url="http://localhost", client=("127.0.0.1", 50000))
        self.addCleanup(self.client.close)
        vectors = chromadb.PersistentClient(path=str(root / 'chroma'), settings=Settings(anonymized_telemetry=False))
        self.addCleanup(vectors._system.stop)
        self.tool = GameSearchTool.model_construct()
        self.tool._chroma_client = vectors
        self.tool._embeddings = FixtureEmbedding()
        self.tool._registry_path = str(root / 'registry.sqlite3')
        self.tool.index_documents('Fixture Game', ['The crystal costs 15 shards.'], ['guide.txt'])
        for guard in (patch.object(main, 'GameSearchTool', return_value=self.tool),
                      patch.object(GameSearchTool, '_ingest_local_files'),
                      patch.dict('os.environ', {'RETRIEVAL_RERANK': '0'})):
            guard.start()
            self.addCleanup(guard.stop)

    @staticmethod
    def assess(game, query, passages, **kwargs):
        passage = passages[0]
        return validate_assessment({'fully_answers': True, 'current_status_supported': False,
            'requirements': [{'question': query, 'status': 'supported', 'evidence': [
                {'passage_id': passage.id, 'quote': passage.text}]}]}, passages)

    def test_ask_chat_and_committed_history_keep_existing_envelopes(self):
        with patch('rpgagents.tools.game_search_tool.assess_evidence', side_effect=self.assess), patch.object(
                WebSearchTool, 'search', side_effect=AssertionError('Unexpected web search')):
            ask = self.client.post('/ask', json={'game_name': 'Fixture Game', 'query': 'crystal cost'})
            chat = self.client.post('/chat', json={'game_name': 'Fixture Game', 'message': 'crystal cost'})
        self.assertEqual(ask.status_code, 200)
        self.assertEqual(set(ask.json()), {'game', 'query', 'result', 'timestamp'})
        self.assertEqual(set(chat.json()), {'conversation_id', 'game_name', 'answer', 'timestamp'})
        self.assertEqual(chat.json()['answer'], ask.json()['result'])
        self.assertIn('15 shards', ask.json()['result'])
        history = ConversationStore(self.store.db_path).get_messages(chat.json()['conversation_id'])
        self.assertEqual([(row['role'], row['content']) for row in history],
                         [('user', 'crystal cost'), ('assistant', ask.json()['result'])])

    def test_provider_outage_is_separate_from_retrieval_and_does_not_trigger_web(self):
        with patch('rpgagents.tools.game_search_tool.assess_evidence', side_effect=lambda game, query, passages, **kw:
                EvidenceAssessment(passages, error='RateLimitError')), patch.object(WebSearchTool, 'search') as web:
            response = self.client.post('/chat', json={'game_name': 'Fixture Game', 'message': 'crystal cost'})
        self.assertEqual(response.status_code, 200)
        self.assertIn('rate limit', response.json()['answer'])
        self.assertNotIn('15 shards', response.json()['answer'])
        web.assert_not_called()
        history = self.store.get_messages(response.json()['conversation_id'])
        self.assertEqual([row['role'] for row in history], ['user', 'assistant'])

    def test_blank_inputs_and_failed_generation_keep_write_semantics(self):
        self.assertEqual(self.client.post('/chat', json={'game_name': 'Fixture Game', 'message': '  '}).status_code, 422)
        self.assertEqual(self.store.list_conversations(), [])
        with patch.object(self.api, 'search_answer', side_effect=RuntimeError('private fixture provider data')):
            response = self.client.post('/chat', json={'game_name': 'Fixture Game', 'message': 'crystal cost'})
        self.assertEqual(response.status_code, 500)
        self.assertEqual(response.json(), {'detail': 'Unable to process your request. Please try again later.'})
        with closing(sqlite3.connect(self.store.db_path)) as db:
            self.assertEqual(db.execute('SELECT role,content FROM messages').fetchall(), [('user', 'crystal cost')])
