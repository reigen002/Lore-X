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

from rpgagents import main
from rpgagents.conversation_store import ConversationStore
from rpgagents.tools.answer_evidence import EvidenceAssessment, validate_assessment
from rpgagents.tools.game_search_tool import GameSearchTool
from rpgagents.tools.web_search_tool import WebSearchTool
from test_persistent_cache import FixtureEmbedding


class HybridApiContractTests(unittest.TestCase):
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
        self.client = TestClient(self.api.app, raise_server_exceptions=False)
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
        with patch.object(self.api, 'quick_search', side_effect=RuntimeError('private fixture provider data')):
            response = self.client.post('/chat', json={'game_name': 'Fixture Game', 'message': 'crystal cost'})
        self.assertEqual(response.status_code, 500)
        self.assertEqual(response.json(), {'detail': 'Unable to process your request. Please try again later.'})
        with closing(sqlite3.connect(self.store.db_path)) as db:
            self.assertEqual(db.execute('SELECT role,content FROM messages').fetchall(), [('user', 'crystal cost')])
