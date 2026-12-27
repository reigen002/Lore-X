from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import chromadb
from chromadb.config import Settings

from rpgagents.tools.document_index import DocumentIndex
from test_persistent_cache import FixtureEmbedding


class IndexCliTests(unittest.TestCase):
    def test_cli_honors_configured_registry_instead_of_creating_an_unrelated_one(self):
        from rpgagents.index_cli import open_index
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            client = chromadb.PersistentClient(path=str(root / 'vectors'), settings=Settings(anonymized_telemetry=False))
            try:
                with patch.dict('os.environ', {'DOCUMENT_REGISTRY_PATH': str(root / 'custom.sqlite3')}), patch(
                        'chromadb.utils.embedding_functions.SentenceTransformerEmbeddingFunction', return_value=FixtureEmbedding()):
                    index = open_index(SimpleNamespace(game='fixture', chroma=str(root / 'vectors'), registry=None))
                self.assertEqual(index.registry_path, root / 'custom.sqlite3')
                self.assertFalse((root / 'vectors.documents.sqlite3').exists())
            finally:
                client._system.stop()

    def test_cli_upsert_refresh_delete_and_reconcile_change_real_temporary_stores(self):
        from rpgagents.index_cli import main
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            client = chromadb.PersistentClient(path=str(root / 'vectors'), settings=Settings(anonymized_telemetry=False))
            try:
                collection = client.get_or_create_collection('game_fixture', embedding_function=FixtureEmbedding())
                index = DocumentIndex(root / 'registry.sqlite3', collection, 'fixture')
                article = root / 'guide.txt'
                article.write_text('The crystal costs 15 shards.', encoding='utf-8')
                manifest = root / 'refresh.json'
                manifest.write_text(json.dumps([{'source': 'a.txt', 'text': 'The crystal costs 18 shards.'}]))
                with patch('rpgagents.index_cli.open_index', return_value=index), redirect_stdout(io.StringIO()):
                    self.assertEqual(main(['--game', 'fixture', 'upsert', '--source', 'a.txt', '--file', str(article)]), 0)
                    self.assertIn('15 shards', index.records()[0]['text'])
                    self.assertEqual(main(['--game', 'fixture', 'refresh', '--manifest', str(manifest)]), 0)
                    self.assertIn('18 shards', index.records()[0]['text'])
                    self.assertEqual(main(['--game', 'fixture', 'delete', '--source', 'a.txt']), 0)
                    self.assertEqual(index.records(), [])
                    self.assertEqual(main(['--game', 'fixture', 'reconcile', '--max-documents', '2']), 0)
                self.assertEqual(collection.count(), 0)
            finally:
                client._system.stop()

    def test_failed_refresh_has_nonzero_exit_status(self):
        from rpgagents.index_cli import main
        with tempfile.TemporaryDirectory() as directory:
            manifest = Path(directory) / 'refresh.json'
            manifest.write_text('[]')
            with patch('rpgagents.index_cli.open_index') as factory, redirect_stdout(io.StringIO()):
                factory.return_value.refresh.return_value = {'failed': 1, 'errors': [{'error': 'RuntimeError'}]}
                self.assertEqual(main(['--game', 'fixture', 'refresh', '--manifest', str(manifest)]), 1)

    def test_reimport_never_replaces_managed_updates_or_resurrects_tombstones(self):
        from rpgagents.index_cli import main
        with tempfile.TemporaryDirectory() as directory:
            client = chromadb.PersistentClient(path=str(Path(directory) / 'vectors'), settings=Settings(anonymized_telemetry=False))
            try:
                collection = client.create_collection('game_fixture', embedding_function=FixtureEmbedding())
                collection.upsert(ids=['legacy_0'], documents=['The old crystal costs 12 shards.'],
                    metadatas=[{'source': 'a.txt', 'game_id': 'fixture'}])
                index = DocumentIndex(Path(directory) / 'registry.sqlite3', collection, 'fixture')
                collection.upsert(ids=['snippet_0'], documents=['Search engine teaser only.'],
                    metadatas=[{'source': 'b.txt', 'game_id': 'fixture', 'content_kind': 'snippet'}])
                with patch('rpgagents.index_cli.open_index', return_value=index), redirect_stdout(io.StringIO()):
                    self.assertEqual(main(['--game', 'fixture', 'import-legacy', '--dry-run']), 0)
                    self.assertEqual(index.records(), [])
                    self.assertEqual(main(['--game', 'fixture', 'import-legacy']), 0)
                    self.assertEqual([r['metadata']['source'] for r in index.records()], ['a.txt'])
                    index.upsert('a.txt', 'The corrected crystal costs 15 shards.')
                    self.assertEqual(main(['--game', 'fixture', 'import-legacy']), 0)
                    self.assertEqual(index.records()[0]['text'], 'The corrected crystal costs 15 shards.')
                    index.delete('a.txt')
                    self.assertEqual(main(['--game', 'fixture', 'import-legacy']), 0)
                    self.assertEqual(index.records(), [])
                self.assertEqual(collection.get(ids=['legacy_0'])['documents'], ['The old crystal costs 12 shards.'])
            finally:
                client._system.stop()
