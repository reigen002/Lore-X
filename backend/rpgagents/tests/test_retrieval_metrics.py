"""Hand-computed metric checks; no models, services or production stores."""
import copy
import math
import os
from pathlib import Path
import unittest

from evaluate_offline_retrieval import (deduplicate_documents, load_benchmark,
                                      ranking_metrics, sample_process_rss, validate_benchmark)


class RetrievalMetricsTests(unittest.TestCase):
    def test_rss_counts_real_process_resident_memory(self):
        self.assertGreater(sample_process_rss(os.getpid()), 1024 * 1024)

    def test_partial_ranking_uses_all_positive_judgments_as_recall_denominator(self):
        actual = ranking_metrics(["noise", "b", "a"], {"a": 3, "b": 1, "c": 2})
        self.assertAlmostEqual(actual["recall_at_5"], 2 / 3)
        self.assertAlmostEqual(actual["recall_at_10"], 2 / 3)
        self.assertEqual(actual["mrr_at_10"], 0.5)
        dcg = 1 / math.log2(3) + 7 / math.log2(4)
        ideal = 7 + 3 / math.log2(3) + 1 / math.log2(4)
        self.assertAlmostEqual(actual["ndcg_at_10"], dcg / ideal)

    def test_cutoffs_are_real_and_unreturned_relevant_documents_still_count(self):
        ranking = [f"n{i}" for i in range(5)] + ["a"] + [f"z{i}" for i in range(4)] + ["b"]
        actual = ranking_metrics(ranking, {"a": 1, "b": 3})
        self.assertEqual(actual["recall_at_5"], 0)
        self.assertEqual(actual["recall_at_10"], 0.5)
        self.assertAlmostEqual(actual["mrr_at_10"], 1 / 6)

    def test_empty_ranking_is_zero_and_perfect_ranking_is_one(self):
        self.assertTrue(all(value == 0 for value in ranking_metrics([], {"a": 1}).values()))
        self.assertTrue(all(value == 1 for value in ranking_metrics(["a", "b"], {"a": 3, "b": 1}).values()))

    def test_no_positive_labels_and_bad_grades_raise(self):
        for labels in ({}, {"a": 0}, {"a": -1}, {"a": 4}, {"a": True}):
            with self.subTest(labels=labels), self.assertRaises(ValueError):
                ranking_metrics([], labels)

    def test_duplicate_rankings_are_invalid(self):
        with self.assertRaises(ValueError):
            ranking_metrics(["a", "a"], {"a": 1})

    def test_chunks_deduplicate_at_first_document_rank(self):
        rows = [{"id": "x1", "document_id": "x"}, {"id": "y1", "document_id": "y"},
                {"id": "x2", "document_id": "x"}]
        self.assertEqual(deduplicate_documents(rows), ["x", "y"])

    def test_fixture_has_authored_provenance_and_required_coverage(self):
        data = load_benchmark(Path(__file__).with_name("retrieval_benchmark.json"))
        self.assertTrue(data["authored_fixture"])
        self.assertGreaterEqual(len(data["documents"]), 60)
        self.assertLessEqual(len(data["documents"]), 100)
        self.assertGreaterEqual(len(data["queries"]), 30)
        self.assertLessEqual(len(data["queries"]), 50)
        self.assertGreaterEqual(len({d["game_id"] for d in data["documents"]}), 4)
        self.assertTrue(any(len(q["qrels"]) > 1 for q in data["queries"]))
        self.assertEqual({grade for q in data["queries"] for grade in q["qrels"].values()}, {1, 2, 3})

    def test_fixture_rejects_unknown_duplicate_or_wrong_namespace_documents(self):
        original = load_benchmark(Path(__file__).with_name("retrieval_benchmark.json"))
        broken = copy.deepcopy(original)
        broken["queries"][0]["qrels"]["unknown"] = 1
        with self.assertRaises(ValueError):
            validate_benchmark(broken)
        broken = copy.deepcopy(original)
        broken["documents"].append(copy.deepcopy(broken["documents"][0]))
        with self.assertRaises(ValueError):
            validate_benchmark(broken)
        broken = copy.deepcopy(original)
        foreign = next(d for d in broken["documents"] if d["game_id"] != broken["queries"][0]["game_id"])
        broken["queries"][0]["qrels"][foreign["document_id"]] = 1
        with self.assertRaises(ValueError):
            validate_benchmark(broken)


if __name__ == "__main__":
    unittest.main()
