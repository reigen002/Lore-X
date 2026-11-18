"""Real Chroma storage contracts using a temporary path and fixture embeddings."""

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import chromadb
from chromadb.api.types import Documents, EmbeddingFunction
from chromadb.config import Settings

from rpgagents.tools.answer_evidence import validate_assessment
from rpgagents.tools.game_search_tool import GameSearchTool
from rpgagents.tools.web_search_tool import WebSearchTool


class FixtureEmbedding(EmbeddingFunction[Documents]):
    def __init__(self):
        pass

    def __call__(self, input):
        return [[1.0, float(len(text) % 11 + 1) / 12] for text in input]

    @staticmethod
    def name():
        return "lore_x_offline_fixture"

    def get_config(self):
        return {}

    @staticmethod
    def build_from_config(config):
        return FixtureEmbedding()


class PersistentCacheTests(unittest.TestCase):
    @patch.dict("os.environ", {"RETRIEVAL_MODE": "hybrid", "RETRIEVAL_PARENT_CONTEXT": "1", "RETRIEVAL_MAX_WEB_ROUNDS": "2"})
    def test_game_isolation_source_replacement_and_cache_hit_use_real_temporary_chroma(self):
        with tempfile.TemporaryDirectory() as directory:
            client = chromadb.PersistentClient(path=str(Path(directory) / "chroma"), settings=Settings(anonymized_telemetry=False))
            try:
                tool = GameSearchTool.model_construct()
                tool._chroma_client = client
                tool._embeddings = FixtureEmbedding()
                shared_source = "shared-guide.txt"
                original = "## First\nFirst old fact.\n## Second\nSecond old fact."
                self.assertEqual(tool.index_documents("Test Game", [original], [shared_source]), "Indexed 2 chunks for 'test_game'")
                tool.index_documents("Test Game", ["An unrelated retained fact."], ["other.txt"])
                tool.index_documents("Other Game", ["Other game's exclusive fact."], [shared_source])
                test_collection = tool._get_collection("game_test_game")
                other_collection = tool._get_collection("game_other_game")
                other_snapshot = other_collection.get(include=["documents", "metadatas"])
                previous = test_collection.get(where={"source": shared_source}, include=["metadatas"])
                first_id = next(key for key, metadata in zip(previous["ids"], previous["metadatas"]) if metadata["chunk_index"] == 0)
                self.assertEqual(tool.index_documents("Test Game", ["A corrected complete fact."], [shared_source]), "Indexed 1 chunks for 'test_game'")
                refreshed = test_collection.get(where={"source": shared_source}, include=["documents", "metadatas"])
                self.assertEqual(refreshed["documents"], ["A corrected complete fact."])
                self.assertEqual(refreshed["ids"], [first_id])
                self.assertEqual(test_collection.count(), 2)
                self.assertEqual(other_collection.get(include=["documents", "metadatas"]), other_snapshot)
                self.assertEqual(test_collection.get(where={"source": "other.txt"})["documents"], ["An unrelated retained fact."])
                # Reindexing the same source updates stable rows, not duplicate rows.
                tool.index_documents("Test Game", ["A corrected complete fact."], [shared_source])
                self.assertEqual(test_collection.count(), 2)

                def assess(game, query, passages, **kwargs):
                    passage = next(p for p in passages if p.text == "A corrected complete fact.")
                    return validate_assessment({"fully_answers": True, "current_status_supported": False,
                        "requirements": [{"question": "Corrected fact", "status": "supported", "evidence": [
                            {"passage_id": passage.id, "quote": passage.text}]}]}, passages)

                with patch.object(GameSearchTool, "_ingest_local_files"), patch.object(
                    GameSearchTool, "_rerank_scores", side_effect=lambda query, passages: [1.0] * len(passages)
                ), patch("rpgagents.tools.game_search_tool.assess_evidence", side_effect=assess), patch.object(WebSearchTool, "search") as web:
                    result = tool.search("Test Game", "Tell me the corrected fact")
                self.assertEqual(result.route, "cache")
                self.assertEqual(result.answer(), "A corrected complete fact.\nSource: shared-guide.txt")
                self.assertNotIn("old fact", result.answer())
                self.assertNotIn("exclusive", result.answer())
                self.assertEqual(other_collection.get(include=["documents", "metadatas"]), other_snapshot)
                self.assertEqual(test_collection.count(), 2)
                web.assert_not_called()
            finally:
                # Stop only this fixture's system before Windows removes its files.
                client._system.stop()
