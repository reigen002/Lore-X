import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from rpgagents.conversation_store import ConversationStore
from rpgagents.tools.game_search_tool import GameSearchTool


PROJECT_ROOT = Path(__file__).resolve().parents[3]


class ChromaPathTests(unittest.TestCase):
    def test_all_consumers_share_cache_across_launch_directories(self) -> None:
        # Isolate MCP's import-time conversation store from saved user history.
        with tempfile.TemporaryDirectory() as temporary_dir:
            store = ConversationStore(str(Path(temporary_dir) / "conversations.sqlite3"))
            with patch("rpgagents.conversation_store.ConversationStore", return_value=store):
                from rpgagents import mcp_server

            launch_directories = (
                PROJECT_ROOT,
                PROJECT_ROOT / "backend/rpgagents",
                PROJECT_ROOT / "backend/rpgagents/src/rpgagents",
            )
            overrides = (
                (None, PROJECT_ROOT / "chroma_db"),
                ("./chroma_db", PROJECT_ROOT / "chroma_db"),
                ("./custom_cache", PROJECT_ROOT / "custom_cache"),
                (str(Path(temporary_dir) / "custom_cache"), Path(temporary_dir) / "custom_cache"),
            )
            original_cwd = Path.cwd()
            try:
                for override, expected in overrides:
                    with patch.dict(os.environ):
                        os.environ.pop("CHROMA_DB_PATH", None)
                        if override is not None:
                            os.environ["CHROMA_DB_PATH"] = override

                        for launch_directory in launch_directories:
                            with self.subTest(override=override, cwd=launch_directory):
                                os.chdir(launch_directory)
                                # Avoid database writes and embedding downloads; exercise
                                # the actual paths passed by retrieval and MCP consumers.
                                with patch("chromadb.PersistentClient") as client_factory, patch(
                                    "chromadb.utils.embedding_functions.SentenceTransformerEmbeddingFunction",
                                    return_value=None,
                                ):
                                    client_factory.return_value.list_collections.return_value = []
                                    GameSearchTool()
                                    self.assertEqual(Path(client_factory.call_args.kwargs["path"]), expected)
                                    mcp_server.list_cached_games()
                                    self.assertEqual(Path(client_factory.call_args.kwargs["path"]), expected)
                                    info = mcp_server.assistant_info()
                                    self.assertEqual(Path(client_factory.call_args.kwargs["path"]), expected)
                                    self.assertEqual(Path(info["chroma_db_path"]), expected)
            finally:
                os.chdir(original_cwd)


if __name__ == "__main__":
    unittest.main()
