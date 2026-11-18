"""Managed document lifecycle through the real application retrieval adapter."""
from pathlib import Path
import builtins
import io
import tempfile
import unittest
from unittest.mock import patch

import chromadb
from chromadb.config import Settings

from rpgagents.tools.answer_evidence import validate_assessment
from rpgagents.tools.game_search_tool import GameSearchTool
from rpgagents.tools.web_search_tool import WebSearchTool
from test_persistent_cache import FixtureEmbedding


class ManagedSearchTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.client = chromadb.PersistentClient(path=str(self.root / 'chroma'), settings=Settings(anonymized_telemetry=False))
        self.addCleanup(self.client._system.stop)
        self.tool = GameSearchTool.model_construct()
        self.tool._chroma_client = self.client
        self.tool._embeddings = FixtureEmbedding()
        self.tool._registry_path = str(self.root / 'documents.sqlite3')
        self.real_ingest = GameSearchTool._ingest_local_files
        for guard in (patch.dict('os.environ', {'RETRIEVAL_RERANK': '0', 'RETRIEVAL_MODE': 'hybrid'}),
                      patch.object(GameSearchTool, '_ingest_local_files')):
            guard.start()
            self.addCleanup(guard.stop)

    @staticmethod
    def assess(game, query, passages, **kwargs):
        if not passages:
            from rpgagents.tools.answer_evidence import EvidenceAssessment
            return EvidenceAssessment([])
        passage = passages[0]
        return validate_assessment({'fully_answers': True, 'current_status_supported': False,
            'requirements': [{'question': query, 'status': 'supported', 'evidence': [
                {'passage_id': passage.id, 'quote': passage.text}]}]}, passages)

    def test_managed_update_delete_and_disabled_reranking_reach_application(self):
        self.tool.index_documents('Fixture Game', ['The crystal costs 12 shards.'], ['guide.txt'])
        index = self.tool._document_index('fixture_game')
        original_ids = [row['id'] for row in index.records()]
        self.tool.index_documents('Fixture Game', ['The crystal costs 15 shards.'], ['guide.txt'])
        self.assertEqual([row['id'] for row in index.records()], original_ids)
        with patch('rpgagents.tools.game_search_tool.assess_evidence', side_effect=self.assess), patch.object(
                GameSearchTool, '_rerank_scores', side_effect=AssertionError('Disabled ranker loaded')), patch.object(
                WebSearchTool, 'search', return_value=[]) as web:
            answer = self.tool.search('Fixture Game', 'crystal shard cost').answer()
            self.assertIn('15 shards', answer)
            self.assertNotIn('12 shards', answer)
            web.assert_not_called()
            self.assertTrue(self.tool.delete_document('Fixture Game', 'guide.txt'))
            deleted = self.tool.search('Fixture Game', 'crystal shard cost').answer()
            self.assertNotIn('15 shards', deleted)
            self.assertEqual(index.records(), [])
            self.assertEqual(self.tool._get_collection('game_fixture_game').count(), 0)

    def test_registry_corruption_is_a_retrieval_failure_not_a_provider_call(self):
        self.tool.index_documents('Fixture Game', ['The crystal costs 12 shards.'], ['guide.txt'])
        Path(self.tool._registry_path).write_bytes(b'not a SQLite database')
        with patch('rpgagents.tools.game_search_tool.assess_evidence') as provider, patch.object(
                WebSearchTool, 'search') as web:
            result = self.tool.search('Fixture Game', 'crystal cost')
        self.assertIsNotNone(result.assessment.error)
        self.assertEqual(result.assessment.diagnostics.get('stage'), 'retrieval')
        provider.assert_not_called()
        web.assert_not_called()

    def test_refresh_removes_missing_local_sources_in_both_indexes(self):
        self.tool.index_documents('Fixture Game', ['First source fact.', 'Second source fact.'], ['a.txt', 'b.txt'])
        self.tool.refresh_documents('Fixture Game', [
            {'source': 'a.txt', 'text': 'First source corrected fact.'}], delete_missing=True)
        index = self.tool._document_index('fixture_game')
        self.assertEqual({row['metadata']['source'] for row in index.records()}, {'a.txt'})
        collection = self.tool._get_collection('game_fixture_game')
        self.assertEqual(collection.get(where={'source': 'b.txt'})['ids'], [])

    def test_app_and_registry_use_identical_canonical_game_namespace(self):
        self.tool.index_documents('Straße--  Game', ['A canonical namespace fact.'], ['a.txt'])
        self.assertEqual({collection.name for collection in self.client.list_collections()}, {'game_strasse_game'})
        self.assertEqual(len(self.tool._document_index('strasse_game').records()), 1)

    def test_missing_registry_after_restart_cannot_fall_back_to_legacy_vectors(self):
        self.tool.index_documents('Fixture Game', ['The crystal costs 15 shards.'], ['guide.txt'])
        Path(self.tool._registry_path).unlink()
        self.tool._indexes.clear()
        with patch('rpgagents.tools.game_search_tool.assess_evidence') as provider, patch.object(WebSearchTool, 'search') as web:
            result = self.tool.search('Fixture Game', 'crystal cost')
        self.assertIsNotNone(result.assessment.error)
        self.assertEqual(result.assessment.diagnostics['stage'], 'retrieval')
        provider.assert_not_called()
        web.assert_not_called()

    def test_opening_legacy_geometry_never_deletes_or_reembeds_existing_collection(self):
        collection = self.client.create_collection('game_legacy', embedding_function=FixtureEmbedding(),
            metadata={'hnsw:space': 'l2'})
        collection.upsert(ids=['legacy'], documents=['Existing legacy fact.'], metadatas=[{'source': 'a.txt'}])
        opened = self.tool._get_collection('game_legacy')
        self.assertEqual(opened.id, collection.id)
        self.assertEqual(opened.metadata['hnsw:space'], 'l2')
        self.assertEqual(opened.get(ids=['legacy'])['documents'], ['Existing legacy fact.'])

    def test_implicit_raw_file_ingestion_cannot_overwrite_updates_or_resurrect_deletions(self):
        raw = self.root / 'data/raw/fixture_game'
        raw.mkdir(parents=True)
        (raw / 'guide.txt').write_text('The crystal costs 12 shards.', encoding='utf-8')
        self.tool.index_documents('Fixture Game', ['The corrected crystal costs 15 shards.'], ['guide.txt'])
        with patch.object(GameSearchTool, '_ingest_local_files', self.real_ingest), patch(
                'rpgagents.tools.game_search_tool.__file__', str(self.root / 'a/b/c/tool.py')), patch(
                'rpgagents.tools.game_search_tool.assess_evidence', side_effect=self.assess), patch.object(
                WebSearchTool, 'search', return_value=[]):
            result = self.tool.search('Fixture Game', 'crystal cost')
            self.assertIn('15 shards', result.answer())
            self.assertNotIn('12 shards', result.answer())
            self.tool.delete_document('Fixture Game', 'guide.txt')
            deleted = self.tool.search('Fixture Game', 'crystal cost')
        self.assertNotIn('12 shards', deleted.answer())
        self.assertEqual(self.tool._document_index('fixture_game').records(), [])

    def test_missing_vector_collection_keeps_independent_bm25_retrieval_available(self):
        self.tool.index_documents('Fixture Game', ['The crystal costs 15 shards.'], ['guide.txt'])
        self.client.delete_collection('game_fixture_game')
        self.tool._indexes.clear()
        with patch.dict('os.environ', {'RETRIEVAL_MODE': 'bm25'}), patch(
                'rpgagents.tools.game_search_tool.assess_evidence', side_effect=self.assess), patch.object(
                WebSearchTool, 'search', return_value=[]) as web:
            result = self.tool.search('Fixture Game', 'crystal cost')
        self.assertEqual(result.route, 'cache')
        self.assertIn('15 shards', result.answer())
        web.assert_not_called()

    def test_managed_vectors_cannot_masquerade_as_legacy_when_registry_and_marker_are_lost(self):
        self.tool.index_documents('Fixture Game', ['The crystal costs 15 shards.'], ['guide.txt'])
        Path(self.tool._registry_path).unlink()
        Path(self.tool._registry_path + '.initialized').unlink()
        self.tool._indexes.clear()
        with patch('rpgagents.tools.game_search_tool.assess_evidence', side_effect=self.assess) as provider, patch.object(
                WebSearchTool, 'search') as web:
            result = self.tool.search('Fixture Game', 'crystal cost')
        self.assertIsNotNone(result.assessment.error)
        self.assertEqual(result.assessment.diagnostics.get('stage'), 'retrieval')
        provider.assert_not_called()
        web.assert_not_called()

    def test_managed_identity_stays_fail_closed_if_vector_document_metadata_is_also_missing(self):
        self.tool.index_documents('Fixture Game', ['The crystal costs 15 shards.'], ['guide.txt'])
        collection = self.tool._get_collection('game_fixture_game')
        ids = collection.get()['ids']
        collection.update(ids=ids, metadatas=[{'document_id': None} for _ in ids])
        Path(self.tool._registry_path).unlink()
        Path(self.tool._registry_path + '.initialized').unlink()
        self.tool._indexes.clear()
        with patch('rpgagents.tools.game_search_tool.assess_evidence') as provider:
            result = self.tool.search('Fixture Game', 'crystal cost')
        self.assertIsNotNone(result.assessment.error)
        self.assertEqual(result.assessment.diagnostics.get('stage'), 'retrieval')
        provider.assert_not_called()

    def test_large_raw_directory_does_not_disable_existing_managed_answers(self):
        raw = self.root / 'data/raw/fixture_game'
        raw.mkdir(parents=True)
        for index in range(101):
            (raw / f'raw{index}.txt').write_text('An unrelated raw fact.', encoding='utf-8')
        self.tool.index_documents('Fixture Game', ['The crystal costs 15 shards.'], ['guide.txt'])
        with patch.object(GameSearchTool, '_ingest_local_files', self.real_ingest), patch(
                'rpgagents.tools.game_search_tool.__file__', str(self.root / 'a/b/c/tool.py')), patch(
                'rpgagents.tools.game_search_tool.assess_evidence', side_effect=self.assess):
            result = self.tool.search('Fixture Game', 'crystal cost')
        self.assertIn('15 shards', result.answer())

    def test_explicit_delete_during_implicit_file_read_wins_over_delayed_discovery(self):
        raw = self.root / 'data/raw/fixture_game'
        raw.mkdir(parents=True)
        article = raw / 'guide.txt'
        article.write_text('The old crystal costs 12 shards.', encoding='utf-8')
        tool = self.tool
        real_open = builtins.open

        class ConcurrentDelete(io.StringIO):
            def read(self, *args):
                index = tool._document_index('fixture_game')
                index.upsert('guide.txt', 'The corrected crystal costs 15 shards.')
                index.delete('guide.txt')
                return super().read(*args)

        def open_file(path, *args, **kwargs):
            if Path(path) == article:
                return ConcurrentDelete('The old crystal costs 12 shards.')
            return real_open(path, *args, **kwargs)

        with patch.object(GameSearchTool, '_ingest_local_files', self.real_ingest), patch(
                'rpgagents.tools.game_search_tool.__file__', str(self.root / 'a/b/c/tool.py')), patch(
                'builtins.open', side_effect=open_file), patch(
                'rpgagents.tools.game_search_tool.assess_evidence', side_effect=self.assess), patch.object(
                WebSearchTool, 'search', return_value=[]):
            result = self.tool.search('Fixture Game', 'crystal cost')
        self.assertNotIn('12 shards', result.answer())
        self.assertEqual(self.tool._document_index('fixture_game').records(), [])


if __name__ == '__main__':
    unittest.main()
