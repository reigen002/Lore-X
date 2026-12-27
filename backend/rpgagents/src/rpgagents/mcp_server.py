"""MCP server for the RPG Gaming Assistant (FastMCP / Model Context Protocol).

Exposes game search and conversation tools so MCP clients (e.g. Cursor) can query
the same ChromaDB + web pipeline as the FastAPI backend without HTTP.
"""

from __future__ import annotations

import json
import logging
import os
from typing import Any

from dotenv import load_dotenv
from mcp.server.fastmcp import FastMCP

from rpgagents.chroma_path import get_chroma_db_path
from rpgagents.access import mcp_owner
from rpgagents.conversation_store import ConversationStore
from rpgagents.input_validation import RequiredText


logger = logging.getLogger(__name__)


def _safe_call(operation, *args, **kwargs):
    """Keep internal exception details in logs, outside MCP error messages."""
    try:
        return operation(*args, **kwargs)
    except Exception:
        logger.exception("MCP operation failed")
        raise RuntimeError("Unable to process your request. Please try again later.") from None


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
        "and read stored chat history. search_game_knowledge returns assessed evidence; "
        "ask_game_question renders validated source quotations, as the HTTP answer path does. "
        "Both search tools use Groq evidence assessment and need GROQ_API_KEY. "
        "Neither search tool writes conversation messages."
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
_owner = mcp_owner()
_store = ConversationStore()


def _list_indexed_game_ids() -> list[str]:
    import chromadb

    db_path = get_chroma_db_path()
    client = chromadb.PersistentClient(path=db_path)
    names = [c.name for c in client.list_collections() if c.name.startswith("game_")]
    return sorted(name.removeprefix("game_").replace("_", " ") for name in names)


@mcp.tool()
def search_game_knowledge(game_name: RequiredText, query: RequiredText) -> str:
    """Retrieve and assess game evidence, returning the source context view."""
    return _safe_call(_direct_search, game_name, query)


@mcp.tool()
def ask_game_question(game_name: RequiredText, query: RequiredText) -> str:
    """Render assessed source quotations through the shared HTTP answer path."""
    return _safe_call(_quick_search, game_name, query)


@mcp.tool()
def list_cached_games() -> list[str]:
    """Return game names that have at least one indexed ChromaDB collection."""
    return _safe_call(_list_indexed_game_ids)


@mcp.tool()
def list_game_conversations(game_name: str | None = None) -> str:
    """List saved conversations, optionally filtered by game name (JSON)."""
    rows = _safe_call(_store.list_conversations, game_name=game_name, owner=_owner)
    return _safe_call(json.dumps, rows, indent=2)


@mcp.tool()
def get_conversation_messages(conversation_id: RequiredText) -> str:
    """Return all messages for a conversation id (JSON)."""
    conv = _safe_call(_store.get_conversation, conversation_id, owner=_owner)
    if conv is None:
        return json.dumps({"error": f"Unknown conversation_id: {conversation_id}"})
    messages = _safe_call(_store.get_messages, conversation_id, owner=_owner)
    return _safe_call(json.dumps, {"conversation": conv, "messages": messages}, indent=2)


@mcp.resource("resource://rpg-assistant/info")
def assistant_info() -> dict[str, Any]:
    """Static metadata about this MCP server and backend."""
    return {
        "name": "RPG Gaming Assistant MCP",
        "version": "1.0.0",
        "cached_games": _safe_call(_list_indexed_game_ids),
        "chroma_db_path": _safe_call(get_chroma_db_path),
    }


def run() -> None:
    """Entry point for `rpgagents-mcp` console script."""
    mcp.run()


if __name__ == "__main__":
    run()
