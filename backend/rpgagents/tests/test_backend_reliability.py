"""Offline HTTP/MCP boundary tests with real, disposable SQLite persistence.

Application modules create stores at import time. Load isolated module copies
with the store factory patched *before* execution; never open normal user data.
The Chroma client/embedding constructors are guarded against accidental use.
"""

import asyncio
from contextlib import closing
import importlib.util
import json
from pathlib import Path
import sqlite3
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient
from rpgagents.answers import SearchAnswer
from groq import Groq
import httpx
from mcp.server.fastmcp.exceptions import ResourceError, ToolError

from rpgagents import main
from rpgagents.conversation_store import ConversationStore
from rpgagents.tools import answer_evidence
from rpgagents.tools.answer_evidence import EvidencePassage, RetrievalResult, validate_assessment
from rpgagents.tools.game_search_tool import GameSearchTool
from rpgagents.tools.web_search_tool import WebSearchTool


SOURCE = Path(__file__).resolve().parents[1] / "src/rpgagents"


class BackendReliabilityTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.store = ConversationStore(str(Path(temporary.name) / "conversations.sqlite3"))
        for guard in (
            patch.dict("os.environ", {"RETRIEVAL_MODE": "hybrid", "RETRIEVAL_PARENT_CONTEXT": "1",
                                      "RETRIEVAL_MAX_WEB_ROUNDS": "2", "CACHE_FRESHNESS_TTL_SECONDS": "3600"}),
            patch("chromadb.PersistentClient", side_effect=AssertionError("Normal Chroma access forbidden")),
            patch("chromadb.utils.embedding_functions.SentenceTransformerEmbeddingFunction",
                  side_effect=AssertionError("Embedding downloads forbidden")),
        ):
            guard.start()
            self.addCleanup(guard.stop)
        self.api = self.load_module("api")
        self.client = TestClient(self.api.app, raise_server_exceptions=False, base_url="http://localhost", client=("127.0.0.1", 50000))
        self.addCleanup(self.client.close)

    def load_module(self, name):
        alias = f"rpgagents._reliability_{name}"
        spec = importlib.util.spec_from_file_location(alias, SOURCE / f"{name}.py")
        module = importlib.util.module_from_spec(spec)
        registration = patch.dict(sys.modules, {alias: module})
        registration.start()
        self.addCleanup(registration.stop)
        with patch("rpgagents.conversation_store.ConversationStore", return_value=self.store), patch("dotenv.load_dotenv"):
            spec.loader.exec_module(module)
        return module

    def history(self, conversation_id):
        # Reopen the database to prove committed state, not in-memory results.
        reopened = ConversationStore(self.store.db_path)
        return [(row["role"], row["content"]) for row in reopened.get_messages(conversation_id)]

    def test_invalid_post_inputs_return_422_without_generation_or_writes(self):
        with patch.object(self.api, "search_answer") as generate:
            for route, required, valid in (
                ("/ask", "query", {"game_name": "Elden Ring", "query": "Where?"}),
                ("/chat", "message", {"game_name": "Elden Ring", "message": "Where?"}),
                ("/conversations", "game_name", {"game_name": "Elden Ring"}),
            ):
                for invalid in (None, 123, {}, []):
                    with self.subTest(route=route, invalid=invalid):
                        response = self.client.post(route, json={**valid, required: invalid})
                        self.assertEqual(response.status_code, 422)
                        self.assertIsInstance(response.json()["detail"], list)
                payload = {key: value for key, value in valid.items() if key != required}
                self.assertEqual(self.client.post(route, json=payload).status_code, 422)
            self.assertEqual(self.client.post("/ask", content="{", headers={"content-type": "application/json"}).status_code, 422)
            generate.assert_not_called()
        self.assertEqual(self.store.list_conversations(), [])
        with closing(sqlite3.connect(self.store.db_path)) as connection:
            self.assertEqual(connection.execute("SELECT count(*) FROM messages").fetchone()[0], 0)

    def test_blank_required_text_returns_422_without_generation_or_writes(self):
        with patch.object(self.api, "search_answer") as generate:
            for route, payload, fields in (
                ("/ask", {"game_name": "Valorant", "query": "Timing?"}, ("game_name", "query")),
                ("/chat", {"game_name": "Valorant", "message": "Timing?"}, ("game_name", "message")),
                ("/conversations", {"game_name": "Valorant"}, ("game_name",)),
            ):
                for field in fields:
                    for value in ("", " ", "\t\r\n", "\u00a0"):
                        with self.subTest(route=route, field=field, value=value):
                            response = self.client.post(route, json={**payload, field: value})
                            self.assertEqual(response.status_code, 422)
                            self.assertEqual(response.json()["detail"][0]["loc"], ["body", field])
            generate.assert_not_called()
        self.assertEqual(self.store.list_conversations(), [])
        with closing(sqlite3.connect(self.store.db_path)) as connection:
            self.assertEqual(connection.execute("SELECT count(*) FROM messages").fetchone()[0], 0)

    def test_valid_required_text_is_trimmed_before_search_and_persistence(self):
        with patch.object(self.api, "search_answer", return_value=SearchAnswer("Answer", "answered", "cache")) as generate:
            response = self.client.post("/ask", json={"game_name": " Valorant ", "query": "\tTiming?\n"})
            self.assertEqual(response.status_code, 200)
            self.assertEqual((response.json()["game"], response.json()["query"]), ("Valorant", "Timing?"))
            generate.assert_called_with("Valorant", "Timing?")
            response = self.client.post("/chat", json={"game_name": " Valorant ", "message": " Timing? "})
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.json()["game_name"], "Valorant")
            self.assertEqual(self.history(response.json()["conversation_id"]), [("user", "Timing?"), ("assistant", "Answer")])

    def test_rest_lifecycle_retries_and_indexes_have_durable_observable_state(self):
        expected = {("POST", "/ask"), ("POST", "/chat"), ("POST", "/conversations"), ("GET", "/games/active"),
                    ("GET", "/conversations"), ("GET", "/conversations/{conversation_id}"),
                    ("GET", "/conversations/{conversation_id}/messages")}
        schema = self.client.get("/openapi.json").json()
        domain_routes = {(method.upper(), path) for path, operations in schema["paths"].items()
                         for method in operations if path in {path for _, path in expected}}
        self.assertEqual(domain_routes, expected)
        custom = [route for route in self.api.app.routes if route.path not in ("/openapi.json", "/docs", "/docs/oauth2-redirect", "/redoc")]
        self.assertEqual(len(custom), len(expected) + 3)  # root, health and widget
        created = self.client.post("/conversations", json={"game_name": "Elden Ring", "title": "Weapons"})
        self.assertEqual(created.status_code, 200)
        conversation = created.json()
        self.assertEqual(set(conversation), {"id", "game_name", "title", "created_at", "updated_at"})
        self.assertTrue(all(isinstance(value, str) for value in conversation.values()))
        conversation_id = conversation["id"]
        self.assertEqual(self.client.get(f"/conversations/{conversation_id}").json(), conversation)
        self.assertEqual(self.client.get(f"/conversations/{conversation_id}/messages").json(), [])
        self.assertEqual(self.client.get("/conversations", params={"game_name": "ELDEN RING"}).json(), [conversation])
        self.assertEqual(self.client.get("/conversations", params={"game_name": "Valorant"}).json(), [])
        with patch.object(self.api, "search_answer", return_value=SearchAnswer("A source-backed answer", "answered", "cache")):
            for _ in range(2):
                response = self.client.post("/chat", json={"game_name": "Elden Ring", "message": "Where?", "conversation_id": conversation_id})
                self.assertEqual(response.status_code, 200)
                self.assertEqual(set(response.json()), {"conversation_id", "game_name", "answer", "timestamp"})
                self.assertEqual(response.json()["conversation_id"], conversation_id)
            ask = self.client.post("/ask", json={"game_name": "Elden Ring", "query": "Where?"})
            self.assertEqual(ask.status_code, 200)
            self.assertEqual(set(ask.json()), {"game", "query", "result", "timestamp"})
        expected_history = [("user", "Where?"), ("assistant", "A source-backed answer")] * 2
        self.assertEqual(self.history(conversation_id), expected_history)
        rows = self.client.get(f"/conversations/{conversation_id}/messages").json()
        self.assertEqual([(row["role"], row["content"]) for row in rows], expected_history)
        self.assertEqual(len({row["id"] for row in rows}), 4)
        with closing(sqlite3.connect(self.store.db_path)) as connection:
            self.assertEqual([row[2] for row in connection.execute("PRAGMA index_info(idx_conversations_game)")], ["game_name"])
            self.assertEqual([row[2] for row in connection.execute("PRAGMA index_info(idx_messages_conversation)")], ["conversation_id", "created_at"])

    def test_unknown_read_ids_are_404_but_chat_creates_a_new_conversation(self):
        for suffix in ("", "/messages"):
            response = self.client.get("/conversations/unknown" + suffix)
            self.assertEqual(response.status_code, 404)
            self.assertEqual(response.json(), {"detail": "Conversation not found"})
        with patch.object(self.api, "search_answer", return_value=SearchAnswer("Answer", "answered", "cache")):
            response = self.client.post("/chat", json={"game_name": "Valorant", "message": "Timing?", "conversation_id": "unknown"})
        self.assertEqual(response.status_code, 200)
        conversation_id = response.json()["conversation_id"]
        self.assertNotEqual(conversation_id, "unknown")
        self.assertIsNone(self.store.get_conversation("unknown"))
        self.assertEqual(self.history(conversation_id), [("user", "Timing?"), ("assistant", "Answer")])

    def test_generation_exception_commits_user_and_retry_appends_another_user(self):
        conversation_id = self.store.create_or_get_conversation("Valorant")
        payload = {"game_name": "Valorant", "message": "Timing?", "conversation_id": conversation_id}
        with patch.object(self.api, "search_answer", side_effect=RuntimeError("Generation stopped")):
            response = self.client.post("/chat", json=payload)
        self.assertEqual(response.status_code, 500)
        self.assertEqual(response.json(), {"detail": "Unable to process your request. Please try again later."})
        self.assertEqual(self.history(conversation_id), [("user", "Timing?")])
        with patch.object(self.api, "search_answer", return_value=SearchAnswer("Answer", "answered", "cache")):
            response = self.client.post("/chat", json=payload)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(self.history(conversation_id), [("user", "Timing?"), ("user", "Timing?"), ("assistant", "Answer")])

    def test_sqlite_insert_failures_return_500_and_preserve_only_committed_messages(self):
        for role in ("user", "assistant"):
            with self.subTest(role=role):
                conversation_id = self.store.create_or_get_conversation("Valorant")
                with closing(sqlite3.connect(self.store.db_path)) as connection:
                    connection.execute("DROP TRIGGER IF EXISTS fail_insert")
                    # Values are fixed fixture literals, never user input.
                    connection.execute(f"CREATE TRIGGER fail_insert BEFORE INSERT ON messages WHEN NEW.role = '{role}' BEGIN SELECT RAISE(ABORT, 'fixture insert failure'); END")
                with patch.object(self.api, "search_answer", return_value=SearchAnswer("Answer", "answered", "cache")) as generate:
                    response = self.client.post("/chat", json={"game_name": "Valorant", "message": "Timing?", "conversation_id": conversation_id})
                self.assertEqual(response.status_code, 500)
                self.assertEqual(response.json(), {"detail": "Unable to process your request. Please try again later."})
                self.assertEqual(self.history(conversation_id), [] if role == "user" else [("user", "Timing?")])
                self.assertEqual(generate.call_count, 0 if role == "user" else 1)

    def test_sqlite_crud_errors_are_framework_500_without_bogus_persisted_state(self):
        with closing(sqlite3.connect(self.store.db_path)) as connection:
            connection.execute("DROP TABLE conversations")
        for method, route, kwargs in (
            ("GET", "/conversations", {}),
            ("GET", "/conversations/unknown", {}),
            ("GET", "/conversations/unknown/messages", {}),
            ("POST", "/conversations", {"json": {"game_name": "Valorant"}}),
        ):
            with self.subTest(route=route, method=method):
                response = self.client.request(method, route, **kwargs)
                self.assertEqual(response.status_code, 500)
                self.assertEqual(response.text, "Internal Server Error")
        with closing(sqlite3.connect(self.store.db_path)) as connection:
            self.assertEqual(connection.execute("SELECT count(*) FROM messages").fetchone()[0], 0)

    def test_real_provider_sdk_failures_reach_http_as_unavailable_and_are_persisted(self):
        # Real HTTP handler, quick_search, retrieval, Groq SDK, renderer and SQLite;
        # mocked discovery/reranker/HTTP transport, so this is offline integration.
        tool = GameSearchTool.model_construct()
        tool._chroma_client = MagicMock()
        tool._chroma_client.list_collections.return_value = [SimpleNamespace(name="game_valorant")]
        documents = {"documents": [["Defusing takes 5 seconds with a kit."]], "distances": [[0.1]],
                     "metadatas": [[{"source": "guide.txt", "game_id": "valorant"}]]}
        calls = []
        def transport(request):
            calls.append(self.failure)
            if self.failure == "timeout":
                raise httpx.ReadTimeout("private transport failure", request=request)
            if self.failure == "connection":
                raise httpx.ConnectError("private transport failure", request=request)
            if self.failure == "malformed":
                return httpx.Response(200, json={"private": "malformed envelope"})
            return httpx.Response(int(self.failure), headers={"retry-after": "120"},
                                  json={"error": {"message": "private provider failure"}})
        real_groq = Groq
        clients = []
        def client_factory(**kwargs):
            client = real_groq(**kwargs, http_client=httpx.Client(transport=httpx.MockTransport(transport)))
            clients.append(client)
            return client
        self.addCleanup(lambda: [client.close() for client in clients])
        with patch.object(main, "GameSearchTool", return_value=tool), patch.object(GameSearchTool, "_ingest_local_files"), patch.object(
            GameSearchTool, "_get_collection", return_value=MagicMock()
        ), patch("rpgagents.tools.game_search_tool.hybrid_candidates", return_value=documents), patch.object(
            GameSearchTool, "_rerank_scores", side_effect=lambda query, passages: [1.0] * len(passages)
        ), patch.object(WebSearchTool, "search") as web, patch.dict("os.environ", {"GROQ_API_KEY": "offline-test-key"}), patch("groq.Groq", side_effect=client_factory):
            for self.failure in ("429", "503", "timeout", "connection", "malformed"):
                with self.subTest(failure=self.failure), tempfile.TemporaryDirectory() as runtime, patch.dict(
                    "os.environ", {"LORE_X_RUNTIME_DIR": runtime}
                ):
                    response = self.client.post("/chat", json={"game_name": "Valorant", "message": "Time with a kit?"})
                    self.assertEqual(response.status_code, 200)
                    answer = response.json()["answer"]
                    self.assertIn("verification is temporarily unavailable", answer)
                    if self.failure == "429":
                        self.assertIn("rate limit", answer)
                        self.assertIn("120 seconds", answer)
                    self.assertNotIn("private", response.text)
                    self.assertNotIn("5 seconds", answer)
                    self.assertEqual(self.history(response.json()["conversation_id"]), [("user", "Time with a kit?"), ("assistant", answer)])
            self.assertEqual(calls, ["429", "503", "timeout", "connection", "malformed"])
            web.assert_not_called()

    def test_missing_or_expired_context_and_web_failures_have_safe_http_and_persistence_results(self):
        tool = GameSearchTool.model_construct()
        tool._chroma_client = MagicMock()
        stale = {"documents": [["An old update was released."]], "distances": [[0.1]],
                 "metadatas": [[{"source": "guide.txt", "game_id": "valorant",
                                  "retrieved_at": "2020-01-01T00:00:00Z", "published_at": "2020-01-01T00:00:00Z"}]]}
        missing = json.dumps({"fully_answers": False, "current_status_supported": False,
                              "requirements": [{"question": "Missing fact", "status": "missing", "evidence": []}]})
        source = [{"href": "guide.txt", "content": "Related factual material."}]
        unavailable = "Answer verification is temporarily unavailable. Please try again later."
        unverified = "I couldn't verify an answer from the available sources. Please try a more specific item, version, or question."
        cases = (
            ("empty", [], [[]], unverified, 0),
            ("initial failure", [], [RuntimeError("private search failure")], unavailable, 0),
            ("corrective failure", [], [source, RuntimeError("private search failure")], unavailable, 1),
            ("empty correction", [], [source, []], unverified, 1),
            ("duplicate evidence", [], [source, source], unverified, 1),
            ("exhausted budget", [], [source, [{"href":"another.txt", "content":"More related factual material."}]], unverified, 2),
            ("freshness removed all", [SimpleNamespace(name="game_valorant")], [[]], unverified, 0),
        )
        with patch.object(main, "GameSearchTool", return_value=tool), patch.object(GameSearchTool, "_ingest_local_files"), patch.object(
            GameSearchTool, "_get_collection", return_value=MagicMock()
        ), patch("rpgagents.tools.game_search_tool.hybrid_candidates", return_value=stale), patch.object(
            GameSearchTool, "_rerank_scores", side_effect=lambda query, passages: [1.0] * len(passages)
        ), patch.object(GameSearchTool, "index_documents"), patch.dict("os.environ", {"RETRIEVAL_MAX_WEB_ROUNDS": "2"}):
            for name, collections, responses, expected, assessments in cases:
                with self.subTest(case=name), patch.object(WebSearchTool, "search", side_effect=responses) as web, patch.object(
                    answer_evidence, "_request_assessment", return_value=missing
                ) as provider:
                    tool._chroma_client.list_collections.return_value = collections
                    query = "What is the latest update?" if collections else "Tell me the requested fact"
                    response = self.client.post("/chat", json={"game_name": "Valorant", "message": query})
                    self.assertEqual(response.status_code, 200)
                    self.assertEqual(response.json()["answer"], expected)
                    self.assertNotIn("private", response.text)
                    self.assertNotIn("Related factual material", response.json()["answer"])
                    self.assertNotIn("old update", response.json()["answer"])
                    self.assertEqual(self.history(response.json()["conversation_id"]), [("user", query), ("assistant", expected)])
                    self.assertEqual(web.call_count, len(responses))
                    self.assertEqual(provider.call_count, assessments)

    def test_http_and_mcp_answer_paths_share_results_without_writing_conversations(self):
        mcp_module = self.load_module("mcp_server")
        passage = EvidencePassage("p1", "Defusing takes 5 seconds with a kit.", "guide.txt")
        assessment = validate_assessment({"fully_answers": True, "current_status_supported": False,
            "requirements": [{"question": "Time with a kit?", "status": "supported", "evidence": [
                {"passage_id": "p1", "quote": passage.text}]}]}, [passage])
        result = RetrievalResult("Valorant", "Time with a kit?", "cache", assessment)
        with patch.object(GameSearchTool, "search", return_value=result), patch.object(
            main, "GameSearchTool", return_value=GameSearchTool.model_construct()
        ), patch.object(WebSearchTool, "search") as web:
            response = self.client.post("/ask", json={"game_name": "Valorant", "query": "Time with a kit?"})
            blocks, structured = asyncio.run(mcp_module.mcp.call_tool("ask_game_question", {"game_name": "Valorant", "query": "Time with a kit?"}))
            self.assertEqual(response.status_code, 200)
            self.assertEqual(blocks[0].text, response.json()["result"])
            self.assertEqual(structured, {"result": response.json()["result"]})
            self.assertEqual(response.json()["result"], passage.text + "\nSource: guide.txt")
            web.assert_not_called()
        self.assertEqual(self.store.list_conversations(), [])

    def test_mcp_history_and_unknown_id_follow_documented_protocol_contract(self):
        mcp_module = self.load_module("mcp_server")
        conversation_id = self.store.create_or_get_conversation("Valorant")
        self.store.add_message(conversation_id, "user", "Timing?")
        blocks, _ = asyncio.run(mcp_module.mcp.call_tool("get_conversation_messages", {"conversation_id": f" {conversation_id} "}))
        persisted = json.loads(blocks[0].text)
        self.assertEqual(persisted["conversation"]["id"], conversation_id)
        self.assertEqual([(row["role"], row["content"]) for row in persisted["messages"]], [("user", "Timing?")])
        missing, _ = asyncio.run(mcp_module.mcp.call_tool("get_conversation_messages", {"conversation_id": "unknown"}))
        self.assertEqual(json.loads(missing[0].text), {"error": "Unknown conversation_id: unknown"})
        self.assertEqual(self.history(conversation_id), [("user", "Timing?")])

    def test_store_closes_connections_after_success_and_transaction_failure(self):
        real_connect = sqlite3.connect
        connections = []
        def connect(*args, **kwargs):
            connection = real_connect(*args, **kwargs)
            connections.append(connection)
            return connection
        with patch("rpgagents.conversation_store.sqlite3.connect", side_effect=connect):
            reopened = ConversationStore(self.store.db_path)
            conversation_id = reopened.create_or_get_conversation("Valorant")
            reopened.add_message(conversation_id, "user", "Timing?")
            self.assertEqual([(row["role"], row["content"]) for row in reopened.get_messages(conversation_id)], [("user", "Timing?")])
            with self.assertRaises(sqlite3.OperationalError):
                with reopened._connect() as connection:
                    connection.execute("INSERT INTO messages VALUES (?, ?, ?, ?, ?)",
                                       ("rolled-back", conversation_id, "assistant", "Must roll back", "2026-10-10T00:00:00"))
                    connection.execute("INSERT INTO table_that_does_not_exist VALUES (1)")
            self.assertEqual([(row["role"], row["content"]) for row in reopened.get_messages(conversation_id)], [("user", "Timing?")])
        # Retain the real handles so garbage collection cannot conceal the leak.
        self.addCleanup(lambda: [connection.close() for connection in connections])
        for connection in connections:
            with self.assertRaisesRegex(sqlite3.ProgrammingError, "closed database"):
                connection.execute("SELECT 1")

    def test_api_exceptions_hide_internal_details_and_retain_server_tracebacks(self):
        conversation_id = self.store.create_or_get_conversation("Valorant")
        private = "fixture private backend diagnostic"
        with patch.object(self.api, "search_answer", side_effect=RuntimeError(private)):
            for route, payload in (
                ("/ask", {"game_name": "Valorant", "query": "Timing?"}),
                ("/chat", {"game_name": "Valorant", "message": "Timing?", "conversation_id": conversation_id}),
            ):
                with self.subTest(route=route), self.assertLogs(self.api.logger, level="ERROR") as logs:
                    response = self.client.post(route, json=payload)
                self.assertEqual(response.status_code, 500)
                self.assertEqual(response.json(), {"detail": "Unable to process your request. Please try again later."})
                self.assertNotIn(private, response.text)
                self.assertIn("Traceback", "\n".join(logs.output))
                self.assertIn(private, "\n".join(logs.output))
        self.assertEqual(self.history(conversation_id), [("user", "Timing?")])

    def test_compatibility_fallback_returns_safe_text_and_logs_initialization_failure(self):
        private = "fixture private initialization diagnostic"
        with patch.object(main, "GameSearchTool", side_effect=RuntimeError(private)), self.assertLogs(main.logger, level="ERROR") as logs:
            response = self.client.post("/ask", json={"game_name": "Valorant", "query": "Timing?"})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["result"], "Answer verification is temporarily unavailable. Please try again later.")
        self.assertNotIn(private, response.text)
        self.assertIn("Traceback", "\n".join(logs.output))
        self.assertIn(private, "\n".join(logs.output))
        self.assertEqual(self.store.list_conversations(), [])

    def test_mcp_rejects_blank_required_text_before_search_or_history_access(self):
        mcp_module = self.load_module("mcp_server")
        with patch.object(main, "quick_search", return_value="Answer") as answer, patch(
            "rpgagents.tools.game_search_tool.GameSearchTool"
        ) as tool:
            tool.return_value._run.return_value = "Evidence"
            for name in ("ask_game_question", "search_game_knowledge"):
                for field in ("game_name", "query"):
                    for blank in ("", "\t \n"):
                        payload = {"game_name": "Valorant", "query": "Timing?", field: blank}
                        with self.subTest(tool=name, field=field, value=blank), self.assertRaises(ToolError):
                            asyncio.run(mcp_module.mcp.call_tool(name, payload))
            with self.assertRaises(ToolError):
                asyncio.run(mcp_module.mcp.call_tool("get_conversation_messages", {"conversation_id": " "}))
            answer.assert_not_called()
            tool.assert_not_called()
            blocks, _ = asyncio.run(mcp_module.mcp.call_tool("ask_game_question", {"game_name": " Valorant ", "query": " Timing? "}))
            self.assertEqual(blocks[0].text, "Answer")
            answer.assert_called_once_with("Valorant", "Timing?")
            blocks, _ = asyncio.run(mcp_module.mcp.call_tool("search_game_knowledge", {"game_name": " Valorant ", "query": " Timing? "}))
            self.assertEqual(blocks[0].text, "Evidence")
            tool.return_value._run.assert_called_once_with(game_name="Valorant", query="Timing?")
        self.assertEqual(self.store.list_conversations(), [])

    def test_mcp_internal_tool_and_resource_errors_are_safe_and_logged(self):
        mcp_module = self.load_module("mcp_server")
        private = "fixture private MCP diagnostic"
        faults = (
            ("ask_game_question", {"game_name": "Valorant", "query": "Timing?"}, patch.object(main, "quick_search", side_effect=RuntimeError(private))),
            ("search_game_knowledge", {"game_name": "Valorant", "query": "Timing?"}, patch("rpgagents.tools.game_search_tool.GameSearchTool", side_effect=RuntimeError(private))),
            ("list_cached_games", {}, patch("chromadb.PersistentClient", side_effect=RuntimeError(private))),
            ("list_game_conversations", {}, patch.object(self.store, "list_conversations", side_effect=sqlite3.OperationalError(private))),
            ("get_conversation_messages", {"conversation_id": "unknown"}, patch.object(self.store, "get_conversation", side_effect=sqlite3.OperationalError(private))),
        )
        for name, payload, fault in faults:
            with self.subTest(tool=name), fault, self.assertLogs(mcp_module.__name__, level="ERROR") as logs:
                with self.assertRaises(ToolError) as caught:
                    asyncio.run(mcp_module.mcp.call_tool(name, payload))
            self.assertIn("Unable to process your request", str(caught.exception))
            self.assertNotIn(private, str(caught.exception))
            self.assertIn("Traceback", "\n".join(logs.output))
            self.assertIn(private, "\n".join(logs.output))
        with patch("chromadb.PersistentClient", side_effect=RuntimeError(private)), self.assertLogs(mcp_module.__name__, level="ERROR") as logs:
            with self.assertRaises(ResourceError) as caught:
                asyncio.run(mcp_module.mcp.read_resource("resource://rpg-assistant/info"))
        self.assertNotIn(private, str(caught.exception))
        self.assertIn(private, "\n".join(logs.output))
        self.assertEqual(self.store.list_conversations(), [])


if __name__ == "__main__":
    unittest.main()
