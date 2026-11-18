"""Offline contracts for independent retrieval lanes and bounded reranking."""
import threading
import tempfile
import time
import unittest
from unittest.mock import patch

from rpgagents.tools.retrieval import CrossEncoderReranker, HybridRetriever, RetrievalConfig


def row(key, text, game="game", **metadata):
    return {"id": key, "document_id": "doc-" + key, "text": text,
            "metadata": {"game_id": game, "revision": 1, "content_hash": "hash-" + key, **metadata}}


class Collection:
    def __init__(self, rows=(), dense_ids=(), error=None):
        self.rows = {r["id"]: r for r in rows}
        self.dense_ids = list(dense_ids)
        self.error = error
        self.calls = []

    def count(self):
        return len(self.rows)

    def query(self, *, query_texts, n_results, include):
        self.calls.append(n_results)
        if self.error:
            raise self.error
        rows = [self.rows[key] for key in self.dense_ids[:n_results]]
        return {"ids": [[r["id"] for r in rows]], "documents": [[r["text"] for r in rows]],
                "metadatas": [[r["metadata"] for r in rows]], "distances": [[0.3] * len(rows)]}


class RetrievalTests(unittest.TestCase):
    def retriever(self, rows, dense_ids=(), config=None, **kwargs):
        collection = Collection(rows, dense_ids)
        return HybridRetriever(collection, lambda: rows, config, **kwargs)

    def test_lexical_rescues_exact_term_outside_semantic_candidates(self):
        rows = [row("dense", "The ferry departs after sunset."),
                row("exact", "The Ashen Sigil requires twelve shards.")]
        retriever = self.retriever(rows, ["dense"])
        results = retriever.search("Ashen Sigil")
        self.assertEqual({r["id"] for r in results}, {"dense", "exact"})
        self.assertEqual(retriever.last_diagnostics["lexical_ids"], ["exact"])
        self.assertEqual(results[0]["text"], "The ferry departs after sunset.")

    def test_dense_keeps_paraphrase_without_keyword_overlap(self):
        rows = [row("semantic", "The ferry departs after sunset."), row("other", "Boat night decoration.")]
        retriever = self.retriever(rows, ["semantic"])
        self.assertIn("semantic", [r["id"] for r in retriever.search("boat at night")])

    def test_rrf_hand_values_and_duplicate_dense_ids(self):
        rows = [row("a", "sigil sigil"), row("b", "travel"), row("c", "sigil")]
        retriever = self.retriever(rows, ["b", "b", "a"], RetrievalConfig(rrf_k=10))
        results = retriever.search("sigil")
        self.assertEqual([r["id"] for r in results], ["a", "b", "c"])
        self.assertAlmostEqual(results[0]["score"], 1 / 12 + 1 / 11)
        self.assertAlmostEqual(results[1]["score"], 1 / 11)
        self.assertAlmostEqual(results[2]["score"], 1 / 12)
        self.assertNotIn("confidence", results[0])

    def test_modes_and_all_candidate_limits_are_independent(self):
        rows = [row(str(i), "sigil " + "adventure " * i) for i in range(6)]
        retriever = self.retriever(rows, ["5", "4", "3"],
                                   RetrievalConfig(dense_limit=2, lexical_limit=3, fused_limit=4, result_limit=2))
        self.assertEqual([r["id"] for r in retriever.search("sigil", "vector")], ["5", "4"])
        self.assertEqual([r["id"] for r in retriever.search("sigil", "bm25")], ["0", "1"])
        retriever.search("sigil")
        self.assertEqual(retriever.last_diagnostics["dense_ids"], ["5", "4"])
        self.assertEqual(len(retriever.last_diagnostics["lexical_ids"]), 3)
        self.assertEqual(retriever.last_diagnostics["fused_count"], 4)
        with self.assertRaises(ValueError):
            retriever.search("sigil", "typo")

    def test_stale_deleted_corrupt_and_foreign_vectors_cannot_authorize_dense_results(self):
        active = row("active", "fresh source")
        bad_text = row("text", "fresh text")
        bad_revision = row("revision", "fresh revision")
        foreign = row("foreign", "fresh game")
        active_rows = [active, bad_text, bad_revision, foreign]
        vectors = [active, row("deleted", "removed"), {**bad_text, "text": "corruption"},
                   {**bad_revision, "metadata": {**bad_revision["metadata"], "revision": 0}},
                   {**foreign, "metadata": {**foreign["metadata"], "game_id": "elsewhere"}}]
        retriever = HybridRetriever(Collection(vectors, [r["id"] for r in vectors]), lambda: active_rows)
        self.assertEqual([r["id"] for r in retriever.search("fresh", "vector")], ["active"])
        self.assertEqual(retriever.last_diagnostics["dense_rejected"], 4)

    def test_mixed_game_snapshot_is_rejected_and_inactive_rows_are_excluded(self):
        rows = [row("one", "sigil"), row("two", "sigil", game="other")]
        with self.assertRaises(ValueError):
            self.retriever(rows).search("sigil")
        rows = [row("one", "sigil"), {**row("pending", "sigil"), "status": "pending"},
                {**row("deleted", "sigil"), "deleted": True}]
        self.assertEqual([r["id"] for r in self.retriever(rows).search("sigil", "bm25")], ["one"])

    def test_dense_outage_keeps_lexical_results_and_safe_diagnostics(self):
        rows = [row("exact", "Ashen Sigil")]
        retriever = HybridRetriever(Collection(rows, error=RuntimeError("secret")), lambda: rows)
        self.assertEqual(retriever.search("Ashen")[0]["id"], "exact")
        self.assertEqual(retriever.last_diagnostics["dense_error"], "RuntimeError")
        self.assertNotIn("secret", str(retriever.last_diagnostics))

    def test_empty_and_blank_never_call_dense_and_snapshot_is_fresh(self):
        rows = []
        retriever = self.retriever(rows)
        self.assertEqual(retriever.search("any"), [])
        self.assertEqual(retriever.search("  "), [])
        self.assertEqual(retriever.collection.calls, [])
        rows.append(row("new", "Ashen Sigil"))
        self.assertEqual(retriever.search("Ashen", "bm25")[0]["id"], "new")

    def test_invalid_bounds_are_rejected(self):
        for field in ("dense_limit", "lexical_limit", "fused_limit", "rerank_limit", "result_limit", "rrf_k"):
            for value in (0, -1, float("nan"), float("inf"), True, 1.5):
                with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                    RetrievalConfig(**{field: value})

    def test_reranking_disabled_does_not_construct_or_load_model(self):
        rows = [row("one", "sigil")]
        with patch("rpgagents.tools.retrieval.CrossEncoderReranker", side_effect=AssertionError("loaded")):
            self.assertEqual(self.retriever(rows).search("sigil")[0]["id"], "one")

    def test_injected_reranker_is_bounded_and_preserves_tail(self):
        class Reverse:
            def rerank(self, query, rows):
                self.seen = len(rows)
                return list(reversed(rows))
        rows = [row(str(i), "sigil " + "other " * i) for i in range(4)]
        ranker = Reverse()
        retriever = self.retriever(rows, config=RetrievalConfig(rerank_limit=2, result_limit=4), reranker=ranker)
        self.assertEqual([r["id"] for r in retriever.search("sigil", "hybrid_rerank")], ["1", "0", "2", "3"])
        self.assertEqual(ranker.seen, 2)

    def test_reranker_outage_or_invalid_rows_fall_back_without_losing_candidates(self):
        class Broken:
            def rerank(self, query, rows):
                raise RuntimeError("secret")
        rows = [row("one", "sigil")]
        retriever = self.retriever(rows, config=RetrievalConfig(rerank=True), reranker=Broken())
        self.assertEqual(retriever.search("sigil")[0]["id"], "one")
        self.assertEqual(retriever.last_diagnostics["rerank_error"], "RuntimeError")

    def test_invalid_ranker_output_cannot_replace_original_evidence(self):
        class Corrupt:
            def rerank(self, query, rows):
                return [{**r, "text": "invented text", "metadata": {"game_id": "other"}} for r in rows]
        rows = [row("one", "sigil")]
        retriever = self.retriever(rows, config=RetrievalConfig(rerank=True), reranker=Corrupt())
        result = retriever.search("sigil")
        self.assertEqual(result[0]["text"], "sigil")
        self.assertEqual(result[0]["metadata"]["game_id"], "game")

    def test_registry_failure_propagates_instead_of_masquerading_as_empty_store(self):
        def broken():
            raise OSError("registry unavailable")
        with self.assertRaises(OSError):
            HybridRetriever(Collection(), broken).search("sigil")

    def test_real_chroma_paraphrase_lexical_rescue_and_unregistered_vector_filter(self):
        import chromadb
        from chromadb.api.types import Documents, EmbeddingFunction
        from chromadb.config import Settings

        class FixtureEmbedding(EmbeddingFunction[Documents]):
            def __init__(self):
                pass
            def __call__(self, input):
                # Controlled semantic geometry, independent of lexical matching.
                return [[1.0, 0.0] if "boat" in text or "ferry" in text else [0.0, 1.0] for text in input]
            @staticmethod
            def name():
                return "retrieval_engine_offline_fixture"
            def get_config(self):
                return {}
            @staticmethod
            def build_from_config(config):
                return FixtureEmbedding()

        with tempfile.TemporaryDirectory() as directory:
            client = chromadb.PersistentClient(path=directory, settings=Settings(anonymized_telemetry=False))
            try:
                collection = client.create_collection("retrieval-fixture", embedding_function=FixtureEmbedding())
                semantic = row("semantic", "The ferry departs after sunset.")
                exact = row("exact", "The Ashen Sigil requires twelve shards.")
                removed = row("removed", "A boat from a deleted source.")
                vectors = [semantic, removed]
                collection.upsert(ids=[r["id"] for r in vectors], documents=[r["text"] for r in vectors],
                                  metadatas=[r["metadata"] for r in vectors])
                retriever = HybridRetriever(collection, lambda: [semantic, exact])
                dense = retriever.search("boat at night", "vector")
                self.assertEqual([r["id"] for r in dense], ["semantic"])
                hybrid = retriever.search("Ashen Sigil")
                self.assertEqual({r["id"] for r in hybrid}, {"semantic", "exact"})
                self.assertEqual(retriever.last_diagnostics["lexical_ids"], ["exact"])
                self.assertEqual(retriever.last_diagnostics["dense_rejected"], 1)
            finally:
                client._system.stop()


class CrossEncoderTests(unittest.TestCase):
    def test_invalid_runtime_bounds_are_rejected_before_model_loading(self):
        for kwargs in ({"timeout_seconds": float("nan")}, {"timeout_seconds": 0},
                       {"max_length": 0}, {"batch_size": True}, {"max_candidates": -1}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                CrossEncoderReranker(**kwargs)

    def test_candidate_bound_is_enforced_without_loading(self):
        ranker = CrossEncoderReranker(max_candidates=1)
        with patch("rpgagents.tools.retrieval._create_cross_encoder", side_effect=AssertionError("loaded")):
            with self.assertRaises(ValueError):
                ranker.rerank("query", [row("one", "first"), row("two", "second")])
            self.assertEqual(ranker.rerank("query", []), [])

    def test_cpu_local_model_is_cached_and_prediction_is_bounded(self):
        constructors = []
        predictions = []
        class Model:
            def __init__(self, name, **kwargs):
                constructors.append((name, kwargs))
            def predict(self, pairs, **kwargs):
                predictions.append((pairs, kwargs))
                return [0.1, 0.9]
        rows = [row("one", "first"), row("two", "second")]
        with patch("rpgagents.tools.retrieval._create_cross_encoder", side_effect=Model):
            first = CrossEncoderReranker(model_name="test-cached", max_length=128, batch_size=2)
            second = CrossEncoderReranker(model_name="test-cached", max_length=128, batch_size=2)
            self.assertEqual([r["id"] for r in first.rerank("query", rows)], ["two", "one"])
            self.assertEqual([r["id"] for r in second.rerank("query", rows)], ["two", "one"])
        self.assertEqual(len(constructors), 1)
        self.assertEqual(constructors[0][1], {"device": "cpu", "max_length": 128, "local_files_only": True})
        self.assertEqual(predictions[0][1]["batch_size"], 2)

    def test_timeout_includes_loading_and_repeated_calls_do_not_queue_workers(self):
        entered = threading.Event()
        release = threading.Event()
        starts = []
        def load(*args, **kwargs):
            starts.append(1)
            entered.set()
            release.wait(2)
            raise RuntimeError("offline")
        with patch("rpgagents.tools.retrieval._create_cross_encoder", side_effect=load):
            ranker = CrossEncoderReranker(model_name="test-slow", timeout_seconds=0.03)
            started = time.monotonic()
            try:
                with self.assertRaises(TimeoutError):
                    ranker.rerank("q", [row("one", "first")])
                self.assertTrue(entered.is_set())
                for _ in range(5):
                    with self.assertRaises(TimeoutError):
                        CrossEncoderReranker(model_name="another-model", timeout_seconds=0.03).rerank(
                            "q", [row("one", "first")])
                self.assertLess(time.monotonic() - started, 0.4)
                self.assertEqual(len(starts), 1)
            finally:
                release.set()
                try:
                    CrossEncoderReranker._active.result(timeout=2)
                except RuntimeError:
                    pass


if __name__ == "__main__":
    unittest.main()
