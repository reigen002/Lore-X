"""Bound active searches across workers sharing the same local directory."""
from contextlib import contextmanager, ExitStack
from hashlib import sha256
import os
from pathlib import Path

from filelock import FileLock, Timeout


def runtime_directory():
    path = Path(os.getenv("LORE_X_RUNTIME_DIR") or ".lore-x-runtime").expanduser()
    if not path.is_absolute():
        path = Path(__file__).resolve().parents[4] / path
    path = path.resolve()
    path.mkdir(parents=True, exist_ok=True, mode=0o700)
    return path


class SearchBusy(Exception):
    pass


class ConversationBusy(SearchBusy):
    pass


@contextmanager
def conversation_slot(conversation_id):
    # Use only the store-authorized ID. Limit lock files even on Windows where
    # lock files can outlive their handles. A stripe collision is retryable.
    stripe = sha256(conversation_id.encode()).hexdigest()[:3]
    lock = FileLock(runtime_directory() / f"chat-{stripe}.lock", timeout=0)
    try:
        lock.acquire()
    except Timeout:
        raise ConversationBusy from None
    try:
        yield
    finally:
        lock.release()


@contextmanager
def search_slot():
    """Reject excess work before conversation writes, retrieval or model calls."""
    limit = int(os.getenv("LORE_X_MAX_INFLIGHT", "4"))
    if not 1 <= limit <= 64:
        raise ValueError("LORE_X_MAX_INFLIGHT must be between 1 and 64")
    root = runtime_directory()
    with ExitStack() as locks:
        for i in range(limit):
            try:
                locks.enter_context(FileLock(root / f"search-{i}.lock", timeout=0))
                break
            except Timeout:
                continue
        else:
            raise SearchBusy
        yield
