"""HTTP, MCP and SQLite boundaries against a disposable, pre-upgrade database."""
import importlib.util
import json
import os
from pathlib import Path
import sqlite3
import sys
from contextlib import closing
import tempfile
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient
from rpgagents.answers import SearchAnswer
from rpgagents.conversation_store import ConversationStore


class ConversationBoundaryTests(unittest.TestCase):
    def setUp(self):
        root = tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.path = Path(root.name) / "history.sqlite3"
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("CREATE TABLE conversations (id TEXT PRIMARY KEY, game_name TEXT, title TEXT, created_at TEXT, updated_at TEXT)")
            db.execute("INSERT INTO conversations VALUES ('legacy','Skyrim','Old chat','2000','2000')")
        self.store = ConversationStore(str(self.path))
        self.store.add_message("legacy", "user", "Private local question")
        config = patch.dict(os.environ, {"LORE_X_RUNTIME_DIR": root.name,
                         "LORE_X_API_TOKENS": json.dumps({"alice": "a"*40, "bob": "b"*40})})
        config.start()
        self.addCleanup(config.stop)
        self.alice = {"Authorization": "Bearer " + "a"*40}
        self.bob = {"Authorization": "Bearer " + "b"*40}
        self.api = self.load("api")
        self.client = self.connect(self.api)

    def load(self, name):
        path = Path(__file__).resolve().parents[1] / "src" / "rpgagents" / (name + ".py")
        spec = importlib.util.spec_from_file_location("rpgagents._boundary_" + name, path)
        module = importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules, {spec.name: module}), patch(
            "rpgagents.conversation_store.ConversationStore", return_value=self.store
        ), patch("dotenv.load_dotenv"):
            spec.loader.exec_module(module)
        return module

    def connect(self, api, peer="127.0.0.1"):
        client = TestClient(api.app, base_url="http://localhost:8001", client=(peer, 40000))
        self.addCleanup(client.close)
        return client

    def test_overlapping_requests_are_rejected_before_writing_or_spending_quota(self):
        from rpgagents.runtime import conversation_slot, search_slot
        cid = self.client.post("/conversations", headers=self.alice, json={"game_name": "Skyrim"}).json()["id"]
        payload = {"conversation_id": cid, "game_name": "Skyrim", "message": "Where?"}
        with patch.object(self.api, "search_answer") as search, search_slot(), conversation_slot(cid):
            self.assertEqual(self.client.post("/chat", json=payload, headers=self.alice).status_code, 409)
            with patch.dict(os.environ, {"LORE_X_MAX_INFLIGHT": "1"}):
                busy = self.client.post("/ask", json={"game_name": "Test", "query": "Why?"}, headers=self.bob)
                self.assertEqual(busy.status_code, 503)
                self.assertEqual(busy.headers["retry-after"], "1")
                self.assertEqual(self.client.post("/chat", json={**payload, "conversation_id": None},
                                                  headers=self.bob).status_code, 503)
            search.assert_not_called()
        self.assertEqual(self.client.get("/conversations", headers=self.bob).json(), [])
        self.assertEqual(self.client.get(f"/conversations/{cid}/messages", headers=self.alice).json(), [])

    def test_newly_visible_conversation_is_busy_until_first_answer_commits(self):
        other = self.connect(self.api)
        statuses = []

        def search(game, query):
            if query == "First turn":
                cid = other.get("/conversations", headers=self.alice).json()[0]["id"]
                payload = {"conversation_id": cid, "game_name": game, "message": "Second turn"}
                statuses.append(other.post("/chat", headers=self.alice, json=payload).status_code)
                statuses.append(other.post("/chat", headers=self.bob, json=payload).status_code)
            return SearchAnswer("Answer", "answered", "cache")

        with patch.object(self.api, "search_answer", side_effect=search) as calls:
            first = self.client.post("/chat", headers=self.alice, json={"game_name": "Skyrim", "message": "First turn"})
        self.assertEqual(first.status_code, 200)
        self.assertEqual(statuses, [409, 404])
        self.assertEqual(calls.call_count, 1)

    def test_every_private_endpoint_requires_a_valid_token(self):
        for path in ("/conversations", "/conversations/legacy", "/conversations/legacy/messages", "/games/active"):
            for headers in ({}, {"Authorization": "Bearer invalid"}, {"X-Owner": "alice"}):
                self.assertEqual(self.client.get(path, headers=headers).status_code, 401)
        for path in ("/ask", "/chat", "/conversations"):
            with patch.object(self.api, "search_answer", side_effect=AssertionError("unauthorized search")):
                response = self.client.post(path, json={"game_name": "Skyrim", "query": "why?", "message": "why?"})
            self.assertEqual(response.status_code, 401)

    def test_remote_frontend_allowed_for_chat_cannot_read_this_pcs_running_game(self):
        origin = "https://assistant.example"
        with patch.dict(os.environ, {"LORE_X_ORIGINS": origin}):
            client = self.connect(self.load("api"))
            headers = {**self.alice, "Origin": origin}
            self.assertEqual(client.get("/conversations", headers=headers).status_code, 200)
            self.assertEqual(client.get("/games/active", headers=headers).status_code, 403)

    def test_detection_is_local_even_with_valid_token_and_discloses_only_game_state(self):
        path = "/games/active"
        self.assertEqual(self.connect(self.api, "192.0.2.8").get(path, headers=self.alice).status_code, 403)
        self.assertEqual(self.client.get(path, headers={**self.alice, "Host": "other.example"}).status_code, 403)
        with patch.object(self.api, "game_detector") as detector:
            detector.current.return_value = self.api.GameState("detected", "Elden Ring", 3)
            response = self.client.get(path, headers=self.alice)
            self.assertEqual(response.json(), {"game_name": "Elden Ring", "status": "detected", "revision": 3})
            self.assertEqual(response.headers["cache-control"], "no-store")
            detector.current.side_effect = [self.api.GameState("detected", "Elden Ring", 3),
                                            self.api.GameState("idle", None, 4)]
            self.assertEqual(self.client.get(path + "?after=3", headers=self.alice).json(),
                             {"status": "idle", "revision": 4, "game_name": None})

    def test_owner_scope_includes_creation_history_and_attempts_to_continue_another_users_chat(self):
        create = self.client.post("/conversations", headers=self.alice, json={"game_name": "Elden Ring", "owner": "bob"})
        cid = create.json()["id"]
        self.assertEqual(self.client.get("/conversations", headers=self.alice).json(), [create.json()])
        self.assertEqual(self.client.get("/conversations?game_name=Elden%20Ring", headers=self.bob).json(), [])
        for suffix in ("", "/messages"):
            self.assertEqual(self.client.get(f"/conversations/{cid}{suffix}", headers=self.bob).status_code, 404)
        with patch.object(self.api, "search_answer", return_value=SearchAnswer("Answer", "answered", "cache")) as search:
            body = {"conversation_id": cid, "game_name": "Elden Ring", "message": "Where?"}
            for other in (cid, "unknown"):
                self.assertEqual(self.client.post("/chat", json={**body, "conversation_id": other}, headers=self.bob).status_code, 404)
            self.assertEqual(self.client.post("/chat", json={**body, "game_name": "Skyrim"}, headers=self.alice).status_code, 409)
            self.assertEqual(self.client.get(f"/conversations/{cid}/messages", headers=self.alice).json(), [])
            search.assert_not_called()
            response = self.client.post("/chat", json={**body, "game_name": "elden-ring"}, headers=self.alice)
            self.assertEqual(response.json()["conversation_id"], cid)
            self.assertEqual(len(self.client.get(f"/conversations/{cid}/messages", headers=self.alice).json()), 2)
        self.assertEqual(self.store.get_messages(cid), [])
        with self.assertRaises(LookupError):
            self.store.add_message(cid, "user", "not mine")
        self.assertEqual(self.client.get("/conversations", headers=self.bob).json(), [])

    def test_local_upgrade_preserves_old_rows_and_rejects_remote_or_untrusted_browsers(self):
        os.environ.pop("LORE_X_API_TOKENS")
        api = self.load("api")
        local = self.connect(api)
        self.assertEqual(local.get("/conversations/legacy/messages").json()[0]["content"], "Private local question")
        self.assertEqual(self.connect(api, "192.0.2.8").get("/conversations").status_code, 403)
        for headers in ({"Origin": "https://untrusted.example"}, {"Host": "untrusted.example"}):
            self.assertEqual(local.get("/conversations", headers=headers).status_code, 403)
        for _ in range(2):
            self.assertEqual(len(ConversationStore(str(self.path)).list_conversations()), 1)
        with patch.object(api, "search_answer", return_value=SearchAnswer("Answer", "answered", "cache")):
            response = local.post("/chat", json={"game_name": "Terraria", "message": "why?", "conversation_id": "legacy"})
        self.assertEqual(response.status_code, 409)

    def test_mcp_uses_its_configured_owner_only(self):
        cid = self.client.post("/conversations", headers=self.alice, json={"game_name": "Skyrim"}).json()["id"]
        os.environ["LORE_X_MCP_TOKEN"] = "b"*40
        mcp = self.load("mcp_server")
        self.assertEqual(json.loads(mcp.list_game_conversations()), [])
        self.assertIn("error", json.loads(mcp.get_conversation_messages(cid)))
        os.environ["LORE_X_MCP_TOKEN"] = "a"*40
        self.assertEqual(json.loads(self.load("mcp_server").list_game_conversations())[0]["id"], cid)

    def test_invalid_access_configuration_never_falls_back_to_anonymous(self):
        for value in ("", "{}", "bad-json", json.dumps({"a": "x"*40, "b": "x"*40})):
            with self.subTest(value=value), patch.dict(os.environ, {"LORE_X_API_TOKENS": value}):
                with self.assertRaises(ValueError):
                    self.load("api")
