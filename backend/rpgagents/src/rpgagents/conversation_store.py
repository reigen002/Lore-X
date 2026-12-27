import os
import sqlite3
from contextlib import closing, contextmanager
from datetime import datetime
from typing import Any, Dict, Iterator, List, Optional
from uuid import uuid4

from rpgagents.tools.document_index import normalize_game_id
from rpgagents.answers import SearchAnswer


class GameMismatch(ValueError):
    pass


class ConversationNotFound(LookupError):
    pass


class ConversationStore:
    """Persists game conversations and messages in a local SQLite database."""

    def __init__(self, db_path: Optional[str] = None) -> None:
        if db_path is None:
            module_dir = os.path.dirname(os.path.abspath(__file__))
            project_root = os.path.abspath(os.path.join(module_dir, "..", "..", ".."))
            data_dir = os.path.join(project_root, "knowledge")
            os.makedirs(data_dir, exist_ok=True)
            db_path = os.path.join(data_dir, "conversations.sqlite3")

        self.db_path = db_path
        self._initialize()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        # sqlite3's transaction context does not close its connection.
        with closing(sqlite3.connect(self.db_path)) as conn:
            conn.row_factory = sqlite3.Row
            with conn:
                yield conn

    def _initialize(self) -> None:
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS conversations (
                    id TEXT PRIMARY KEY,
                    game_name TEXT NOT NULL,
                    title TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    owner_id TEXT NOT NULL DEFAULT 'local'
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS messages (
                    id TEXT PRIMARY KEY,
                    conversation_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY(conversation_id) REFERENCES conversations(id)
                )
                """
            )
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_conversations_game
                ON conversations(game_name)
                """
            )
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_messages_conversation
                ON messages(conversation_id, created_at)
                """
            )
            if "owner_id" not in {row["name"] for row in conn.execute("PRAGMA table_info(conversations)")}:
                conn.execute("ALTER TABLE conversations ADD COLUMN owner_id TEXT NOT NULL DEFAULT 'local'")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_conversations_owner ON conversations(owner_id, updated_at DESC)")
            conn.execute("""CREATE TABLE IF NOT EXISTS answer_details (
                message_id TEXT PRIMARY KEY REFERENCES messages(id) ON DELETE CASCADE,
                outcome TEXT NOT NULL, route TEXT NOT NULL, topic TEXT)""")

    def create_or_get_conversation(
        self,
        game_name: str,
        conversation_id: Optional[str] = None,
        title: Optional[str] = None,
        *, owner: str = "local",
    ) -> str:
        now = datetime.utcnow().isoformat()

        if conversation_id:
            existing = self.get_conversation(conversation_id, owner=owner)
            if existing is not None:
                if normalize_game_id(existing["game_name"]) != normalize_game_id(game_name):
                    raise GameMismatch()
                return conversation_id
            if owner != "local":
                raise ConversationNotFound()

        conversation_id = str(uuid4())
        title = title or f"{game_name} session"

        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO conversations (id, game_name, title, created_at, updated_at, owner_id)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (conversation_id, game_name, title, now, now, owner),
            )
            conn.commit()

        return conversation_id

    def get_conversation(self, conversation_id: str, *, owner="local") -> Optional[Dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT id, game_name, title, created_at, updated_at FROM conversations WHERE id = ? AND owner_id = ?",
                (conversation_id, owner),
            ).fetchone()

        if row is None:
            return None

        return dict(row)

    def add_message(self, conversation_id: str, role: str, content: str, *, owner="local",
                    answer: SearchAnswer | None = None) -> Dict[str, Any]:
        message_id = str(uuid4())
        created_at = datetime.utcnow().isoformat()

        with self._connect() as conn:
            inserted = conn.execute(
                """
                INSERT INTO messages (id, conversation_id, role, content, created_at)
                SELECT ?, id, ?, ?, ? FROM conversations WHERE id=? AND owner_id=?
                """,
                (message_id, role, content, created_at, conversation_id, owner),
            )
            if not inserted.rowcount:
                raise ConversationNotFound()
            if answer is not None:
                if role != "assistant" or answer.text != content:
                    raise ValueError("Answer metadata does not match the message")
                conn.execute("INSERT INTO answer_details(message_id,outcome,route,topic) VALUES (?,?,?,?)",
                             (message_id, answer.outcome, answer.route, answer.topic))
            conn.execute(
                "UPDATE conversations SET updated_at = ? WHERE id = ?",
                (created_at, conversation_id),
            )
            conn.commit()

        return {
            "id": message_id,
            "conversation_id": conversation_id,
            "role": role,
            "content": content,
            "created_at": created_at,
        }

    def last_topic(self, conversation_id: str, *, owner="local") -> str | None:
        # A dangling user turn, failed answer or pre-upgrade message stops the chain.
        with self._connect() as conn:
            row = conn.execute("""
                SELECT m.role, d.outcome, d.topic FROM messages m
                JOIN conversations c ON c.id=m.conversation_id
                LEFT JOIN answer_details d ON m.id=d.message_id
                WHERE m.conversation_id=? AND c.owner_id=?
                ORDER BY m.created_at DESC, m.rowid DESC LIMIT 1
            """, (conversation_id, owner)).fetchone()
        return row["topic"] if row and row["role"] == "assistant" and row["outcome"] == "answered" else None

    def get_messages(self, conversation_id: str, *, owner="local", details=False) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT id, conversation_id, role, content, created_at, d.outcome, d.route
                FROM messages LEFT JOIN answer_details d ON messages.id=d.message_id
                WHERE conversation_id = ? AND EXISTS (
                    SELECT 1 FROM conversations WHERE id = messages.conversation_id AND owner_id = ?)
                ORDER BY created_at ASC, messages.rowid ASC
                """,
                (conversation_id, owner),
            ).fetchall()

        return [{k: row[k] for k in row.keys() if k not in ("outcome", "route") or (details and row[k] is not None)}
                for row in rows]

    def list_conversations(self, game_name: Optional[str] = None, *, owner="local") -> List[Dict[str, Any]]:
        query = "SELECT id, game_name, title, created_at, updated_at FROM conversations WHERE owner_id=?"
        params: List[Any] = [owner]

        if game_name:
            query += " AND lower(game_name) = lower(?)"
            params.append(game_name)

        query += " ORDER BY updated_at DESC"

        with self._connect() as conn:
            rows = conn.execute(query, params).fetchall()

        return [dict(row) for row in rows]
