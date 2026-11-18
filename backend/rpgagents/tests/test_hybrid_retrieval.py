"""Behavioral checks for lexical recovery, rank fusion and source-bound context."""
import unittest

from rpgagents.tools.hybrid_retrieval import hybrid_candidates


class Collection:
    """Small storage double; dense ranking is external to the code under test."""
    def __init__(self, rows, dense_ids):
        self.rows = rows
        self.dense_ids = dense_ids
        self.query_calls = 0

    def count(self):
        return len(self.rows)

    def get(self, *, include, limit=None, offset=0):
        rows = self.rows[offset:offset + limit] if limit else self.rows[offset:]
        return {"ids": [r[0] for r in rows], "documents": [r[1] for r in rows],
                "metadatas": [r[2] for r in rows]}

    def query(self, *, query_texts, n_results, include):
        self.query_calls += 1
        rows = [next(r for r in self.rows if r[0] == key) for key in self.dense_ids[:n_results]]
        return {"ids": [[r[0] for r in rows]], "documents": [[r[1] for r in rows]],
                "metadatas": [[r[2] for r in rows]], "distances": [[0.2] * len(rows)]}


def row(key, text, source="guide.txt", index=None, **metadata):
    meta = {"source": source, "game_id": "test_game", **metadata}
    if index is not None:
        meta["chunk_index"] = index
    return key, text, meta


class HybridRetrievalTests(unittest.TestCase):
    def test_lexical_channel_recovers_exact_item_outside_dense_candidates(self):
        collection = Collection([
            row("d1", "General combat advice and ordinary weapons."),
            row("d2", "Exploration and adventure tips."),
            row("exact", "The Ashen Sigil requires 12 shards."),
        ], ["d1", "d2"])
        result = hybrid_candidates(collection, "Ashen Sigil shard requirement", limit=2, expand=False)
        self.assertIn("exact", result["ids"][0])
        self.assertIn("12 shards", " ".join(result["documents"][0]))

    def test_dense_channel_preserves_semantic_match_without_keyword_overlap(self):
        collection = Collection([
            row("semantic", "The ferry departs after sunset."),
            row("lexical", "Boat night night night decoration."),
        ], ["semantic"])
        result = hybrid_candidates(collection, "When is the boat available at night?", limit=2, expand=False)
        self.assertIn("semantic", result["ids"][0])

    def test_fusion_deduplicates_identity_and_rewards_agreement(self):
        collection = Collection([
            row("shared", "Moonveil minimum Strength requirement is 12."),
            row("dense", "Other weapons and ability tips."),
            row("lexical", "Moonveil decorative appearance."),
        ], ["shared", "dense"])
        result = hybrid_candidates(collection, "Moonveil minimum Strength", limit=3, expand=False)
        self.assertEqual(result["ids"][0][0], "shared")
        self.assertEqual(len(result["ids"][0]), len(set(result["ids"][0])))

    def test_lane_agreement_does_not_evict_the_best_lexical_only_candidate(self):
        shared = [row(f"shared{i:02d}", "Sigil requirements advice.") for i in range(29)]
        rows = [row("a-dense-only", "Adventure overview."), *shared,
                row("z-exact", "Ashen Sigil requires 12 shards.")]
        collection = Collection(rows, ["a-dense-only", *[r[0] for r in shared]])
        result = hybrid_candidates(collection, "Ashen Sigil shards", limit=30, expand=False)
        self.assertIn("z-exact", result["ids"][0])
        self.assertLessEqual(len(result["ids"][0]), 60)

    def test_title_is_searchable_without_becoming_quoted_source_text(self):
        collection = Collection([
            row("generic", "Exploration overview."),
            row("title", "Minimum Strength: 12.", title="Moonveil requirements"),
        ], ["generic"])
        result = hybrid_candidates(collection, "Moonveil requirements", limit=2, expand=False)
        self.assertIn("title", result["ids"][0])
        self.assertEqual(result["documents"][0][result["ids"][0].index("title")], "Minimum Strength: 12.")

    def test_context_keeps_neighboring_facts_from_the_same_source_and_section(self):
        collection = Collection([
            row("a0", "Moonveil attribute requirements:", index=0, parent_id="attributes"),
            row("a1", "Strength: 12. Dexterity: 18.", index=1, parent_id="attributes"),
            row("a2", "Intelligence: 23.", index=2, parent_id="attributes"),
            row("b", "Intelligence: 99.", source="other.txt", index=2),
            row("next", "Different weapon: Intelligence 80.", index=3, parent_id="other-section"),
        ], ["a1"])
        result = hybrid_candidates(collection, "Strength", limit=1)
        self.assertIn("Moonveil", result["documents"][0][0])
        self.assertIn("Intelligence: 23", result["documents"][0][0])
        self.assertNotIn("99", result["documents"][0][0])
        self.assertNotIn("80", result["documents"][0][0])
        self.assertEqual(result["metadatas"][0][0]["source"], "guide.txt")

    def test_context_never_combines_different_versions_or_refreshes(self):
        collection = Collection([
            row("v0", "Old cost: 900.", index=0, parent_id="cost", season="23"),
            row("v1", "Current cost: 100.", index=1, parent_id="cost", season="24"),
            row("v2", "Outdated cost: 800.", index=2, parent_id="cost", season="24", retrieved_at="old"),
        ], ["v1"])
        result = hybrid_candidates(collection, "Current cost", limit=1)
        self.assertEqual(result["documents"][0], ["Current cost: 100."])

    def test_parent_ablation_returns_only_the_matching_chunk(self):
        collection = Collection([
            row("s0", "Moonveil requirements:", index=0),
            row("s1", "Strength: 12.", index=1),
        ], ["s1"])
        result = hybrid_candidates(collection, "Strength", limit=1, expand=False)
        self.assertEqual(result["documents"][0], ["Strength: 12."])

    def test_dense_ablation_does_not_add_lexical_candidates(self):
        collection = Collection([
            row("dense", "General advice."), row("exact", "Ashen Sigil requires 12 shards."),
        ], ["dense"])
        result = hybrid_candidates(collection, "Ashen Sigil shards", limit=2, mode="dense", expand=False)
        self.assertEqual(result["ids"][0], ["dense"])

    def test_legacy_source_local_ids_can_expand_without_metadata_migration(self):
        collection = Collection([
            row("test_game_abc_0", "Ashen Sigil requirements:"),
            row("test_game_abc_1", "Cost: 12 shards."),
        ], ["test_game_abc_1"])
        result = hybrid_candidates(collection, "Cost", limit=1)
        self.assertIn("Ashen Sigil requirements", result["documents"][0][0])

    def test_lexical_snapshot_sees_refreshed_source_without_a_second_cache(self):
        collection = Collection([row("cost", "Ashen Sigil costs 12 shards.")], ["cost"])
        first = hybrid_candidates(collection, "Ashen Sigil shards", limit=1)
        collection.rows = [row("cost", "Ashen Sigil costs 15 shards.")]
        second = hybrid_candidates(collection, "Ashen Sigil shards", limit=1)
        self.assertIn("12 shards", first["documents"][0][0])
        self.assertIn("15 shards", second["documents"][0][0])
        self.assertNotIn("12 shards", second["documents"][0][0])

    def test_empty_collection_never_calls_embedding_query(self):
        collection = Collection([], [])
        self.assertEqual(hybrid_candidates(collection, "Any fact")["documents"], [[]])
        self.assertEqual(collection.query_calls, 0)

    def test_lexical_scan_reaches_later_pages_when_an_earlier_record_has_no_text(self):
        rows = [row(f"ordinary{i}", "Ordinary exploration advice.") for i in range(499)]
        rows += [row("empty", ""), row("exact", "Ashen Sigil requires 12 shards.")]
        result = hybrid_candidates(Collection(rows, ["ordinary0"]), "Ashen Sigil", limit=2, expand=False)
        self.assertIn("exact", result["ids"][0])

    def test_unknown_mode_is_rejected_instead_of_silently_altering_experiment(self):
        with self.assertRaises(ValueError):
            hybrid_candidates(Collection([], []), "Fact", mode="typo")
