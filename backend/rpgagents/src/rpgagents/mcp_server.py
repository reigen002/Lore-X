"""MCP server for the RPG Gaming Assistant (FastMCP / Model Context Protocol).

Exposes game search and conversation tools so MCP clients (e.g. Cursor) can query
the same ChromaDB + web pipeline as the FastAPI backend without HTTP.
"""

from __future__ import annotations

import json
import os
from typing import Any

from dotenv import load_dotenv
from mcp.server.fastmcp import FastMCP

from rpgagents.chroma_path import get_chroma_db_path
from rpgagents.conversation_store import ConversationStore


def _direct_search(game_name: str, query: str) -> str:
    from rpgagents.tools.game_search_tool import GameSearchTool

    return GameSearchTool()._run(game_name=game_name, query=query)


def _quick_search(game_name: str, query: str) -> str:
    from rpgagents.main import quick_search

    return quick_search(game_name, query)

mcp = FastMCP(
    name="RPG Gaming Assistant",
    instructions=(
        "Tools for game guides: search cached docs and the web, list indexed games, "
        "and read stored chat history. Use search_game_knowledge for retrieval-only; "
        "use ask_game_question when you want Groq-formatted answers (needs GROQ_API_KEY)."
    ),
)


def _load_project_env() -> None:
    module_dir = os.path.dirname(os.path.abspath(__file__))
    backend_root = os.path.abspath(os.path.join(module_dir, "..", ".."))
    project_root = os.path.abspath(os.path.join(backend_root, "..", ".."))
    for path in (
        os.path.join(project_root, ".env"),
        os.path.join(backend_root, ".env"),
    ):
        if os.path.isfile(path):
            load_dotenv(path)
            return
    load_dotenv()


_load_project_env()
_store = ConversationStore()


def _list_indexed_game_ids() -> list[str]:
    import chromadb

    db_path = get_chroma_db_path()
    client = chromadb.PersistentClient(path=db_path)
    names = [c.name for c in client.list_collections() if c.name.startswith("game_")]
    return sorted(name.removeprefix("game_").replace("_", " ") for name in names)


@mcp.tool()
def search_game_knowledge(game_name: str, query: str) -> str:
    """Search local ChromaDB cache and web fallback for a game question (no LLM)."""
    return _direct_search(game_name, query)


@mcp.tool()
def ask_game_question(game_name: str, query: str) -> str:
    """Full assistant path: RAG retrieval then Groq formatting (same as /chat API)."""
    return _quick_search(game_name, query)


@mcp.tool()
def list_cached_games() -> list[str]:
    """Return game names that have at least one indexed ChromaDB collection."""
    return _list_indexed_game_ids()


@mcp.tool()
def list_game_conversations(game_name: str | None = None) -> str:
    """List saved conversations, optionally filtered by game name (JSON)."""
    rows = _store.list_conversations(game_name=game_name)
    return json.dumps(rows, indent=2)


@mcp.tool()
def get_conversation_messages(conversation_id: str) -> str:
    """Return all messages for a conversation id (JSON)."""
    conv = _store.get_conversation(conversation_id)
    if conv is None:
        return json.dumps({"error": f"Unknown conversation_id: {conversation_id}"})
    messages = _store.get_messages(conversation_id)
    return json.dumps({"conversation": conv, "messages": messages}, indent=2)


@mcp.resource("resource://rpg-assistant/info")
def assistant_info() -> dict[str, Any]:
    """Static metadata about this MCP server and backend."""
    return {
        "name": "RPG Gaming Assistant MCP",
        "version": "1.0.0",
        "cached_games": _list_indexed_game_ids(),
        "chroma_db_path": get_chroma_db_path(),
    }


def run() -> None:
    """Entry point for `rpgagents-mcp` console script."""
    mcp.run()


if __name__ == "__main__":
    run()
