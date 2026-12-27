"""Cooperative deadline for one request. Local inference already in progress is not interrupted."""
from contextlib import contextmanager
from contextvars import ContextVar
import os
import time

_deadline = ContextVar("search_deadline", default=None)


class SearchDeadline(TimeoutError):
    pass


@contextmanager
def search_budget():
    seconds = float(os.getenv("LORE_X_SEARCH_SECONDS", "110"))
    if not 1 <= seconds <= 140:
        raise ValueError("LORE_X_SEARCH_SECONDS must be between 1 and 140")
    token = _deadline.set(time.monotonic() + seconds)
    try:
        yield
    finally:
        _deadline.reset(token)


def remaining(limit: float) -> float:
    end = _deadline.get()
    if end is None:
        return limit
    left = end - time.monotonic()
    if left <= 0:
        raise SearchDeadline()
    return min(left, limit)
