"""Durable lifecycle contracts against real temporary Chroma, without models."""
import importlib
import importlib.util
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

import chromadb
from chromadb.api.types import Documents, EmbeddingFunction
from chromadb.config import Settings


class FixtureEmbedding(EmbeddingFunction[Documents]):
    def __init__(self):
        self.embedded = 0

    def __call__(self, input):
        self.embedded += len(input)
        return [[1.0, float(len(text) % 11 + 1) / 12] for text in input]

    @staticmethod
    def name():
        return "document_index_fixture"

    def get_config(self):
        return {}

    @staticmethod
    def build_from_config(config):
        return FixtureEmbedding()


class DocumentIndexTests(unittest.TestCase):
    def setUp(self):
        self.assertIsNotNone(importlib.util.find_spec("rpgagents.tools.document_index"),
                             "durable document lifecycle has not been implemented")
        self.module = importlib.import_module("rpgagents.tools.document_index")
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.path = Path(self.temporary.name) / "registry.sqlite3"
        self.client = chromadb.PersistentClient(
            path=str(Path(self.temporary.name) / "chroma"),
            settings=Settings(anonymized_telemetry=False),
        )
        self.addCleanup(self.client._system.stop)
        self.embedding = FixtureEmbedding()
        self.collection = self.client.create_collection("game_fixture", embedding_function=self.embedding)
        self.index = self.module.DocumentIndex(self.path, self.collection, "Test Game")

    def test_bm25_snapshot_reused_across_instances_and_invalidated_by_pending_changes(self):
        from rpgagents.tools.retrieval import HybridRetriever
        from rpgagents.tools.hybrid_retrieval import _bm25

        def search(index, query):
            return HybridRetriever(self.collection, index.records, snapshot_key=index.snapshot_key).search(query, "bm25")

        self.index.upsert("guide", "Silver key", {"title": "Old chest"})
        self.index.upsert("map", "Silver map and silver chest")
        other = self.module.DocumentIndex(self.path, self.collection, "Test Game")
        query = "silver chest"
        baseline = [r["id"] for r in _bm25(query, self.index.records())]
        first = search(self.index, query)
        self.assertEqual([r["id"] for r in first], baseline)
        first[0]["metadata"]["title"] = "Tampered"
        with patch.object(other, "records", side_effect=AssertionError("rescanned SQLite")):
            self.assertNotEqual(search(other, query)[0]["metadata"].get("title"), "Tampered")
        self.index.upsert("guide", "Silver key", {"title": "Vault"})
        self.assertEqual(search(other, "Vault")[0]["text"], "Silver key")
        with patch.object(self.index, "_apply", side_effect=RuntimeError("offline")), self.assertRaises(RuntimeError):
            self.index.upsert("guide", "Gold key")
        self.assertEqual(search(other, "key"), [])
        self.index.reconcile()
        self.assertEqual(search(other, "key")[0]["text"], "Gold key")
        self.index.delete("guide")
        self.assertEqual(search(other, "key"), [])
        self.path.unlink()
        with self.assertRaises(sqlite3.DatabaseError):
            search(other, query)

    def test_writer_excludes_another_process(self):
        import subprocess
        import sys
        with self.index._writes:
            child = subprocess.run([sys.executable, "-c", """
import sys
from filelock import FileLock, Timeout
try:
    with FileLock(sys.argv[1], timeout=0.05):
        sys.exit(1)
except Timeout:
    sys.exit(0)
""", str(self.path) + ".lock"], timeout=10)
        self.assertEqual(child.returncode, 0)

    def test_source_identity_survives_content_and_metadata_changes(self):
        identity = self.index.upsert("guide.txt", "Original fact.", {"title": "Guide"})
        self.assertEqual(identity, self.index.upsert(" guide.txt ", "Corrected fact."))
        self.assertNotEqual(identity, self.module.canonical_document_id("Other Game", "guide.txt"))
        self.assertEqual(self.module.normalize_game_id(" Test-Game "), "test_game")
        self.assertNotEqual(identity, self.module.canonical_document_id("Test Game", "Guide.txt"))
        self.assertEqual(self.index.records()[0]["text"], "Corrected fact.")

    def test_fresh_registry_cannot_claim_managed_vectors_and_delete_them_as_orphans(self):
        self.index.upsert('guide', 'Preserved authoritative fact.')
        fresh = Path(self.temporary.name) / 'wrong-registry.sqlite3'
        with self.assertRaises(RuntimeError):
            self.module.DocumentIndex(fresh, self.collection, 'Test Game')
        self.assertFalse(fresh.exists())
        self.assertEqual(self.collection.get()['documents'], ['Preserved authoritative fact.'])

    def test_discovery_only_upsert_never_changes_registered_or_retired_sources(self):
        identity = self.index.upsert_if_unknown('guide', 'Discovered original fact.')
        self.assertEqual(identity, self.module.canonical_document_id('Test Game', 'guide'))
        self.index.upsert('guide', 'Explicit corrected fact.')
        self.assertIsNone(self.index.upsert_if_unknown('guide', 'Old discovery text.'))
        self.assertEqual(self.index.records()[0]['text'], 'Explicit corrected fact.')
        self.index.delete('guide')
        self.assertIsNone(self.index.upsert_if_unknown('guide', 'Old discovery text.'))
        self.assertEqual(self.index.records(), [])

    def test_http_identity_normalizes_host_ports_and_fragments_but_keeps_query(self):
        first = self.index.upsert("HTTPS://Example.COM:443/Guide?version=1#first", "Fact.")
        same = self.index.upsert("https://example.com/Guide?version=1#second", "Revised fact.")
        self.assertEqual(first, same)
        self.assertEqual(self.index.records()[0]["metadata"]["source"], "https://example.com/Guide?version=1")
        self.assertNotEqual(first, self.module.canonical_document_id("Test Game", "https://example.com/Guide?version=2"))
        self.assertNotEqual(first, self.module.canonical_document_id("Test Game", "https://example.com/guide?version=1"))

    def test_healthy_reconciliation_does_not_report_repairs_or_reembed(self):
        self.index.upsert("guide", "Correct fact.")
        embedded = self.embedding.embedded
        report = self.index.reconcile()
        self.assertEqual(report["checked"], 1)
        self.assertEqual(report["repaired"], 0)
        self.assertEqual(self.embedding.embedded, embedded)

    def test_idempotence_and_metadata_updates_do_not_embed_again(self):
        self.index.upsert("guide", "A factual sentence.", {"title": "First"})
        count = self.embedding.embedded
        revision = self.index.records()[0]["metadata"]["revision"]
        self.index.upsert("guide", "A factual sentence.", {"title": "First"})
        self.assertEqual(self.index.records()[0]["metadata"]["revision"], revision)
        self.index.upsert("guide", "A factual sentence.", {"title": "Second"})
        self.assertEqual(self.embedding.embedded, count)
        self.assertEqual(self.collection.get()["metadatas"][0]["title"], "Second")
        self.assertEqual(self.index.records()[0]["metadata"]["title"], "Second")

    def test_metadata_only_replacement_removes_obsolete_keys_without_embedding(self):
        self.index.upsert("guide", "A factual sentence.",
                          {"title": "Old title", "platform": "pc", "season": 1, "retained": "old"})
        embedded = self.embedding.embedded
        self.index.upsert("guide", "A factual sentence.", {"retained": "current"})
        self.assertEqual(self.embedding.embedded, embedded)
        self.assertEqual(self.collection.get()["metadatas"], [self.index.records()[0]["metadata"]])
        self.assertEqual(self.index.reconcile()["repaired"], 0)
        self.assertEqual(self.embedding.embedded, embedded)

    def test_changed_text_replacement_removes_obsolete_metadata_keys(self):
        self.index.upsert("guide", "Original fact.",
                          {"title": "Old title", "platform": "pc", "season": 1})
        self.index.upsert("guide", "Corrected fact.", {})
        self.assertEqual(self.collection.get()["documents"], ["Corrected fact."])
        self.assertEqual(self.collection.get()["metadatas"], [self.index.records()[0]["metadata"]])
        self.assertEqual(self.index.reconcile()["repaired"], 0)

    def test_shorter_revision_removes_obsolete_chunks_and_preserves_first_id(self):
        self.index.upsert("guide", "# First\nOld fact.\n# Second\nObsolete fact.")
        before = self.index.records()
        self.assertEqual(len(before), 2)
        self.index.upsert("guide", "Corrected fact.")
        after = self.index.records()
        self.assertEqual([row["id"] for row in after], [before[0]["id"]])
        self.assertEqual(self.collection.get()["documents"], ["Corrected fact."])

    def test_failed_upsert_hides_old_revision_and_recovers_after_restart(self):
        self.index.upsert("guide", "Original fact.")
        with patch.object(type(self.collection), "upsert", side_effect=RuntimeError("vector outage")):
            with self.assertRaisesRegex(RuntimeError, "vector outage"):
                self.index.upsert("guide", "Corrected fact.")
        self.assertEqual(self.index.records(), [])
        self.assertEqual(self.collection.get()["documents"], ["Original fact."])
        restarted = self.module.DocumentIndex(self.path, self.collection, "Test Game")
        self.assertEqual(restarted.reconcile()["failed"], 0)
        self.assertEqual([r["text"] for r in restarted.records()], ["Corrected fact."])
        self.assertEqual(self.collection.get()["documents"], ["Corrected fact."])

    def test_partial_chunk_write_is_pending_until_all_chunks_are_applied(self):
        original = type(self.collection).upsert
        calls = []

        def partial(collection, **kwargs):
            calls.append(len(kwargs["ids"]))
            if len(calls) == 2:
                raise RuntimeError("second batch failed")
            return original(collection, **kwargs)

        text = "\n".join(f"# Section {i}\nFact number {i}." for i in range(140))
        with patch.object(type(self.collection), "upsert", new=partial):
            with self.assertRaisesRegex(RuntimeError, "second batch"):
                self.index.upsert("large", text)
        self.assertEqual(self.index.records(), [])
        self.index.reconcile()
        self.assertEqual(len(self.index.records()), 140)
        self.assertLessEqual(max(calls), 128)

    def test_failed_delete_is_immediately_hidden_and_tombstone_recovers(self):
        self.index.upsert("guide", "Retired fact.")
        with patch.object(type(self.collection), "delete", side_effect=RuntimeError("vector outage")):
            with self.assertRaisesRegex(RuntimeError, "vector outage"):
                self.index.delete("guide")
        self.assertEqual(self.index.records(), [])
        self.assertEqual(self.collection.count(), 1)
        self.index.reconcile()
        self.assertEqual(self.collection.count(), 0)
        self.assertFalse(self.index.delete("unknown"))
        self.assertFalse(self.index.delete("guide"))
        self.index.upsert("guide", "Restored fact.")
        self.assertEqual(self.index.records()[0]["text"], "Restored fact.")

    def test_reconcile_repairs_missing_corrupt_stale_and_orphan_vectors(self):
        self.index.upsert("first", "First correct fact.")
        self.index.upsert("second", "Second correct fact.")
        rows = self.index.records()
        self.collection.delete(ids=[rows[0]["id"]])
        self.collection.upsert(ids=[rows[1]["id"]], documents=["CORRUPTED"],
                               metadatas=[dict(rows[1]["metadata"], revision=0)])
        self.collection.upsert(ids=["orphan"], documents=["Orphan fact."],
                               metadatas=[{"game_id": "test_game", "document_id": "doc_missing"}])
        self.collection.upsert(ids=["doc_" + "0" * 64 + "_9"], documents=["Untagged managed orphan."],
                               metadatas=[{"game_id": "test_game"}])
        self.collection.upsert(ids=["foreign"], documents=["Foreign fact."],
                               metadatas=[{"game_id": "other_game", "document_id": "doc_foreign"}])
        result = self.index.reconcile()
        self.assertEqual(result["failed"], 0)
        data = self.collection.get(include=["documents", "metadatas"])
        self.assertEqual(set(data["ids"]), {r["id"] for r in rows} | {"foreign"})
        self.assertEqual({key: text for key, text in zip(data["ids"], data["documents"])
                          if key != "foreign"}, {r["id"]: r["text"] for r in rows})
        self.assertEqual(self.index.records(), rows)

    def test_reconcile_reports_outage_without_losing_pending_state(self):
        self.index.upsert("guide", "Original fact.")
        self.collection.delete(ids=[self.index.records()[0]["id"]])
        with patch.object(type(self.collection), "upsert", side_effect=RuntimeError("offline")):
            report = self.index.reconcile()
        self.assertEqual(report["failed"], 1)
        self.assertEqual(self.index.records(), [])
        self.index.reconcile()
        self.assertEqual(self.index.records()[0]["text"], "Original fact.")

    def test_refresh_validates_before_mutation_and_deletes_only_when_requested(self):
        self.index.upsert("retained", "Retained fact.")
        with self.assertRaises(ValueError):
            self.index.refresh([{"source": "new", "text": "New fact."}, {"source": "bad", "text": ""}])
        self.assertEqual(len(self.index.records()), 1)
        self.index.refresh([{"source": "new", "text": "New fact."}])
        self.assertEqual(len(self.index.records()), 2)
        self.index.refresh([{"source": "new", "text": "Revised fact."}], delete_missing=True)
        self.assertEqual([r["text"] for r in self.index.records()], ["Revised fact."])
        with self.assertRaises(ValueError):
            self.index.refresh([{"source": "a", "text": "a"}, {"source": "b", "text": "b"}], max_documents=1)
        for limit in (0, -1, True, 10001):
            with self.subTest(limit=limit), self.assertRaises(ValueError):
                self.index.reconcile(max_documents=limit)

    def test_refresh_delete_missing_limit_does_not_partially_delete(self):
        self.index.refresh([{"source": f"guide-{i}", "text": "Fact."} for i in range(3)])
        with self.assertRaises(ValueError):
            self.index.refresh([], max_documents=2, delete_missing=True)
        self.assertEqual(len(self.index.records()), 3)

    def test_shared_registry_keeps_game_namespaces_separate(self):
        other = self.module.DocumentIndex(self.path, self.collection, "Other Game")
        self.index.upsert("guide", "First game's fact.")
        other.upsert("guide", "Other game's fact.")
        self.index.refresh([], delete_missing=True)
        self.assertEqual(self.index.records(), [])
        self.assertEqual([r["text"] for r in other.records()], ["Other game's fact."])
        self.assertEqual(self.collection.get()["documents"], ["Other game's fact."])

    def test_registry_corruption_is_not_silently_recreated(self):
        corrupt = Path(self.temporary.name) / "corrupt.sqlite3"
        corrupt.write_bytes(b"not a sqlite database")
        with self.assertRaises(sqlite3.DatabaseError):
            self.module.DocumentIndex(corrupt, self.collection, "Test Game")
        self.assertEqual(corrupt.read_bytes(), b"not a sqlite database")

    def test_missing_registry_is_not_silently_recreated_after_restart(self):
        self.index.upsert("guide", "Managed fact.")
        self.path.unlink()
        with self.assertRaises(sqlite3.DatabaseError):
            self.module.DocumentIndex(self.path, self.collection, "Test Game")
        self.assertFalse(self.path.exists())

    def test_managed_namespace_survives_pending_writes_and_tombstones(self):
        self.assertFalse(self.index.has_documents())
        with patch.object(type(self.collection), "upsert", side_effect=RuntimeError("offline")):
            with self.assertRaises(RuntimeError):
                self.index.upsert("guide", "Fact.")
        self.assertTrue(self.index.has_documents())
        self.index.delete("guide")
        self.assertEqual(self.index.records(), [])
        self.assertTrue(self.index.has_documents())

    def test_has_source_includes_pending_active_and_deleted_canonical_identity(self):
        self.assertFalse(self.index.has_source("unknown"))
        source = "HTTPS://Example.COM:443/Guide?version=1#first"
        canonical_alias = "https://example.com/Guide?version=1#second"
        with patch.object(type(self.collection), "upsert", side_effect=RuntimeError("offline")):
            with self.assertRaises(RuntimeError):
                self.index.upsert(source, "Pending fact.")
        self.assertTrue(self.index.has_source(canonical_alias))
        self.assertFalse(self.index.has_source("https://example.com/Guide?version=2"))
        self.index.reconcile()
        self.assertTrue(self.index.has_source(canonical_alias))
        self.assertEqual(len(self.index.records()), 1)
        self.index.delete(canonical_alias)
        self.assertTrue(self.index.has_source(source))
        self.assertEqual(self.index.records(), [])

    def test_invalid_or_oversized_inputs_fail_before_vector_mutation(self):
        for source, text, metadata in (("", "Fact.", None), ("x" * 4097, "Fact.", None),
                                       ("guide", " ", None), ("guide", "x" * 1000001, None),
                                       ("guide", "\n".join(f"# Section {i}\nFact." for i in range(1001)), None),
                                       ("guide", "Fact.", {"nested": {"x": 1}})):
            with self.subTest(source=source[:20]), self.assertRaises(ValueError):
                self.index.upsert(source, text, metadata)
        self.assertEqual(self.collection.count(), 0)
        self.assertEqual(self.index.records(), [])


if __name__ == "__main__":
    unittest.main()
