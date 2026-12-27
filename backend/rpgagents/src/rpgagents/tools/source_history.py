"""Local game/domain statistics. No prompts, URLs or player identities are stored."""
from collections import Counter
from contextlib import closing
from hashlib import sha256
import logging
import re
import sqlite3
from urllib.parse import urlsplit

from rpgagents.runtime import runtime_directory

logger = logging.getLogger(__name__)


def domain(url):
    try:
        parts = urlsplit(url)
        if parts.scheme not in ("http", "https") or parts.username is not None or parts.password is not None:
            return ""
        host = (parts.hostname or "").lower().rstrip(".")
        if not re.fullmatch(r"[a-z0-9][a-z0-9.-]{0,248}\.[a-z]{2,63}", host):
            return ""
        return host.removeprefix("www.")
    except ValueError:
        return ""


class SourceHistory:
    """Rank ties and suggest one discovery domain. Never authorize a source or claim."""

    def __init__(self, game_id):
        self.key = sha256(game_id.encode()).hexdigest()
        self.counts = Counter()
        self.scores = {}
        self.preferred_domain = None
        try:
            self.path = runtime_directory() / "sources.sqlite3"
            with closing(sqlite3.connect(self.path, timeout=.25)) as db, db:
                db.execute("""CREATE TABLE IF NOT EXISTS sources (
                    game TEXT, domain TEXT, pages INTEGER, failures INTEGER, citations INTEGER,
                    last_seen INTEGER, PRIMARY KEY(game, domain))""")
                rows = db.execute("""SELECT domain,pages,failures,citations FROM sources
                    WHERE game=? AND last_seen >= strftime('%s','now','-90 days')
                    ORDER BY last_seen DESC, domain LIMIT 128""", (self.key,))
                for host, pages, failures, citations in rows:
                    score = (2 * citations + pages - failures) / (2 * citations + pages + failures + 4)
                    self.scores[host] = score
                    if pages and citations >= 2 and score > self.scores.get(self.preferred_domain, .25):
                        self.preferred_domain = host
        except (sqlite3.Error, OSError):
            logger.warning("Source history unavailable")
            self.path = None

    def observe(self, source, event):
        host = domain(source)
        if host:
            self.counts[host, event] += 1

    def save(self):
        if self.path is None or not self.counts:
            return
        try:
            with closing(sqlite3.connect(self.path, timeout=.25)) as db, db:
                for host in {host for host, _ in self.counts}:
                    db.execute("""INSERT INTO sources VALUES(?,?,?,?,?,strftime('%s','now'))
                        ON CONFLICT(game,domain) DO UPDATE SET pages=pages+excluded.pages,
                        failures=failures+excluded.failures,citations=citations+excluded.citations,
                        last_seen=excluded.last_seen""",
                        (self.key, host, self.counts[host, "page"], self.counts[host, "failure"],
                         self.counts[host, "citation"]))
                db.execute("""DELETE FROM sources WHERE game=? AND domain NOT IN (
                    SELECT domain FROM sources WHERE game=? AND last_seen >= strftime('%s','now','-90 days')
                    ORDER BY last_seen DESC, domain LIMIT 128)""", (self.key, self.key))
        except (sqlite3.Error, OSError):
            logger.warning("Source history update skipped")
