"""Resolve the shared ChromaDB directory independently of the launch directory."""

import os
from pathlib import Path


def get_chroma_db_path() -> str:
    """Resolve defaults and relative overrides from the repository root."""
    project_root = Path(__file__).resolve().parents[4]
    db_path = Path(os.getenv("CHROMA_DB_PATH") or "chroma_db").expanduser()
    if not db_path.is_absolute():
        db_path = project_root / db_path
    return str(db_path.resolve())


def get_document_registry_path(chroma_path: str | None = None, override: str | None = None) -> str:
    """Share registry selection between API and maintenance; relative overrides use repo root."""
    configured = override or os.getenv("DOCUMENT_REGISTRY_PATH")
    if configured:
        path = Path(configured).expanduser()
        if not path.is_absolute():
            path = Path(__file__).resolve().parents[4] / path
        return str(path.resolve())
    return str(Path(str(chroma_path or get_chroma_db_path()) + ".documents.sqlite3").resolve())
