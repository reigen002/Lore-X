"""SQLite desired state with recoverable, bounded application to Chroma.

The stores are deliberately not presented as one transaction. A desired revision
is committed first and is invisible to retrieval until every vector write succeeds.
"""
from contextlib import closing, contextmanager
from hashlib import sha256
import json
import math
from pathlib import Path
import re
import sqlite3
from urllib.parse import urlsplit, urlunsplit

from filelock import FileLock

from rpgagents.tools.hybrid_retrieval import document_chunks, require_legacy_collection

MAX_SOURCE_CHARS = 4096
MAX_TEXT_CHARS = 1_000_000
MAX_CHUNKS = 1000
BATCH_SIZE = 128


def normalize_game_id(game_id):
    if not isinstance(game_id, str) or not game_id.strip() or len(game_id) > 256:
        raise ValueError("game_id must be nonempty text of at most 256 characters")
    return re.sub(r"[\s-]+", "_", game_id.strip().casefold())


def canonical_source(source):
    """Normalize HTTP transport identity; keep path case and query versions."""
    if not isinstance(source, str) or not source.strip() or len(source) > MAX_SOURCE_CHARS:
        raise ValueError("source must be nonempty text of at most 4096 characters")
    source = source.strip()
    if not re.match(r"(?i)^https?://", source):
        return source
    parts = urlsplit(source)
    if not parts.hostname:
        raise ValueError("HTTP source requires a hostname")
    host = parts.hostname.lower()
    if ":" in host:
        host = f"[{host}]"
    port = parts.port
    if port is not None and (parts.scheme, port) not in (("http", 80), ("https", 443)):
        host += f":{port}"
    credentials, separator, _ = parts.netloc.rpartition("@")
    netloc = credentials + separator + host if separator else host
    return urlunsplit((parts.scheme.lower(), netloc, parts.path, parts.query, ""))


def canonical_document_id(game_id, source):
    return "doc_" + sha256(f"{normalize_game_id(game_id)}\n{canonical_source(source)}".encode("utf-8")).hexdigest()


def _limit(value):
    if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= 10000:
        raise ValueError("max_documents must be an integer from 1 to 10000")
    return value


def _json(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False)


class DocumentIndex:
    def __init__(self, registry_path, collection, game_id):
        self.registry_path = Path(registry_path).resolve()
        self.collection = collection
        self.game_id = normalize_game_id(game_id)
        self.registry_path.parent.mkdir(parents=True, exist_ok=True)
        self._writes = FileLock(str(self.registry_path) + ".lock", timeout=10)
        with self._writes:
            existed = self.registry_path.exists()
            marker = self.registry_path.with_name(self.registry_path.name + ".initialized")
            if not existed and marker.exists():
                raise sqlite3.DatabaseError("document registry is missing; restore it before indexing")
            if not existed:
                require_legacy_collection(self.collection, self.game_id)
            with closing(sqlite3.connect(str(self.registry_path))) as db, db:
                if db.execute("PRAGMA quick_check").fetchone()[0] != "ok":
                    raise sqlite3.DatabaseError("document registry integrity check failed")
                if existed:
                    # Never reinterpret an unrelated, empty or damaged file as healthy.
                    if db.execute("PRAGMA user_version").fetchone()[0] != 1:
                        raise sqlite3.DatabaseError("unsupported document registry schema")
                    db.execute("SELECT document_id, game_id, source, text, metadata, content_hash, revision, applied_revision, deleted FROM documents LIMIT 0")
                    db.execute("SELECT id, document_id, position, text, metadata FROM chunks LIMIT 0")
                    db.execute("SELECT game_id, document_cursor, vector_offset FROM maintenance LIMIT 0")
                    if not db.execute("SELECT 1 FROM documents WHERE game_id=? LIMIT 1", (self.game_id,)).fetchone():
                        require_legacy_collection(self.collection, self.game_id)
                else:
                    db.executescript("""
                        CREATE TABLE documents (
                            document_id TEXT PRIMARY KEY, game_id TEXT NOT NULL,
                            source TEXT NOT NULL, text TEXT NOT NULL, metadata TEXT NOT NULL,
                            content_hash TEXT NOT NULL, revision INTEGER NOT NULL,
                            applied_revision INTEGER NOT NULL DEFAULT 0,
                            deleted INTEGER NOT NULL DEFAULT 0,
                            UNIQUE(game_id, source));
                        CREATE TABLE chunks (
                            id TEXT PRIMARY KEY, document_id TEXT NOT NULL,
                            position INTEGER NOT NULL, text TEXT NOT NULL, metadata TEXT NOT NULL);
                        CREATE INDEX chunks_document ON chunks(document_id, position);
                        CREATE TABLE maintenance (game_id TEXT PRIMARY KEY, document_cursor TEXT NOT NULL DEFAULT '', vector_offset INTEGER NOT NULL DEFAULT 0);
                        PRAGMA user_version = 1;
                    """)
                # The triggers run inside the same commits as desired, pending
                # and applied revisions, including writes by other processes.
                db.execute("""CREATE TABLE IF NOT EXISTS generations (
                            game_id TEXT PRIMARY KEY, version BLOB NOT NULL)""")
                for event, row in (("INSERT", "NEW"), ("UPDATE", "NEW"), ("DELETE", "OLD")):
                    db.execute(f"""CREATE TRIGGER IF NOT EXISTS documents_{event}
                                AFTER {event} ON documents BEGIN
                                INSERT INTO generations VALUES ({row}.game_id, randomblob(16))
                                ON CONFLICT(game_id) DO UPDATE SET version=excluded.version;
                                END""")
                db.execute("INSERT OR IGNORE INTO generations VALUES (?, randomblob(16))", (self.game_id,))
            # This survives deletion of the DB, including an all-tombstoned index
            # with no remaining vectors from which loss could otherwise be detected.
            marker.touch(exist_ok=True)

    @contextmanager
    def _db(self):
        # mode=rw prevents an accidentally removed registry becoming an empty database.
        db = sqlite3.connect(self.registry_path.as_uri() + "?mode=rw", uri=True)
        db.row_factory = sqlite3.Row
        try:
            with db:
                yield db
        finally:
            db.close()

    def snapshot_key(self):
        with self._db() as db:
            row = db.execute("SELECT version FROM generations WHERE game_id=?", (self.game_id,)).fetchone()
            if row is None:
                raise sqlite3.DatabaseError("document registry generation missing")
            return self.registry_path, self.game_id, row[0]

    def _prepare(self, source, text, metadata=None):
        source = canonical_source(source)
        if not isinstance(text, str) or not text.strip() or len(text) > MAX_TEXT_CHARS:
            raise ValueError("text must be nonempty and at most 1000000 characters")
        if metadata is None:
            metadata = {}
        if not isinstance(metadata, dict) or any(
            not isinstance(key, str) or not key or
            not isinstance(value, (str, int, float, bool)) or
            isinstance(value, float) and not math.isfinite(value)
            for key, value in metadata.items()
        ):
            raise ValueError("metadata must contain finite scalar values with nonempty string keys")
        if len(_json(metadata)) > 65536:
            raise ValueError("metadata exceeds 65536 characters")
        document_id = canonical_document_id(self.game_id, source)
        chunks = document_chunks(text, document_id)
        if not chunks or len(chunks) > MAX_CHUNKS:
            raise ValueError("document must produce from 1 to 1000 chunks")
        return source, text, dict(metadata), document_id, chunks

    def upsert(self, source, text, metadata=None):
        prepared = self._prepare(source, text, metadata)
        with self._writes:
            return self._upsert(prepared)

    def upsert_if_unknown(self, source, text, metadata=None):
        """Discover a source without racing an explicit update or tombstone."""
        prepared = self._prepare(source, text, metadata)
        with self._writes:
            if self.has_source(prepared[0]):
                return None
            return self._upsert(prepared)

    def retired(self, source):
        with self._db() as db:
            row = db.execute("SELECT deleted FROM documents WHERE game_id=? AND source=?",
                             (self.game_id, canonical_source(source))).fetchone()
        return bool(row and row[0])

    def publish_page(self, source, text, metadata):
        """Automatic refresh respects deletions. Confirm persisted chunks before reuse."""
        prepared = self._prepare(source, text, metadata)
        with self._writes:
            if self.retired(source):
                return False
            self._upsert(prepared, audit_existing=True)
            return True

    def _upsert(self, prepared, *, audit_existing=False):
        source, text, metadata, document_id, chunks = prepared
        content_hash = sha256(text.encode("utf-8")).hexdigest()
        serialized = _json(metadata)
        with self._db() as db:
            old = db.execute("SELECT * FROM documents WHERE document_id=?", (document_id,)).fetchone()
            unchanged = bool(old and not old["deleted"] and old["content_hash"] == content_hash and old["metadata"] == serialized)
            if unchanged:
                if old["revision"] == old["applied_revision"] and not audit_existing:
                    return document_id
                # The desired chunks are already durable. Recheck the actual vectors.
                self._apply(document_id)
                return document_id
            revision = old["revision"] + 1 if old else 1
            db.execute("""INSERT INTO documents
                       (document_id,game_id,source,text,metadata,content_hash,revision,applied_revision,deleted)
                       VALUES (?,?,?,?,?,?,?,0,0) ON CONFLICT(document_id) DO UPDATE SET
                       text=excluded.text,metadata=excluded.metadata,content_hash=excluded.content_hash,
                       revision=excluded.revision,deleted=0""",
                       (document_id, self.game_id, source, text, serialized, content_hash, revision))
            db.execute("DELETE FROM chunks WHERE document_id=?", (document_id,))
            for position, (chunk, context) in enumerate(chunks):
                canonical = dict(metadata, **context)
                canonical.update(source=source, game_id=self.game_id, document_id=document_id,
                                 revision=revision, content_hash=content_hash,
                                 chunk_index=position, chunk_count=len(chunks))
                db.execute("INSERT INTO chunks VALUES (?,?,?,?,?)",
                           (f"{document_id}_{position}", document_id, position, chunk, _json(canonical)))
        self._apply(document_id)
        return document_id

    def delete(self, source):
        document_id = canonical_document_id(self.game_id, source)
        with self._writes:
            with self._db() as db:
                old = db.execute("SELECT * FROM documents WHERE document_id=?", (document_id,)).fetchone()
                if not old:
                    return False
                changed = not old["deleted"]
                if changed:
                    db.execute("UPDATE documents SET deleted=1, revision=revision+1 WHERE document_id=?", (document_id,))
                elif old["revision"] == old["applied_revision"]:
                    return False
            self._apply(document_id)
            return changed

    def has_documents(self):
        """Include tombstones/pending state when detecting a managed namespace."""
        with self._db() as db:
            return db.execute("SELECT 1 FROM documents WHERE game_id=? LIMIT 1", (self.game_id,)).fetchone() is not None

    def has_source(self, source):
        """Recognize managed source identity, including pending and retired sources."""
        document_id = canonical_document_id(self.game_id, source)
        with self._db() as db:
            return db.execute("SELECT 1 FROM documents WHERE game_id=? AND document_id=?",
                              (self.game_id, document_id)).fetchone() is not None

    def records(self):
        with self._db() as db:
            rows = db.execute("""SELECT c.id,c.document_id,c.text,c.metadata FROM chunks c
                               JOIN documents d ON c.document_id=d.document_id
                               WHERE d.game_id=? AND d.deleted=0 AND d.revision=d.applied_revision
                               ORDER BY c.document_id,c.position""", (self.game_id,)).fetchall()
        return [dict(id=row["id"], document_id=row["document_id"], text=row["text"],
                     metadata=json.loads(row["metadata"])) for row in rows]

    def _apply(self, document_id):
        with self._db() as db:
            document = db.execute("SELECT * FROM documents WHERE document_id=? AND game_id=?", (document_id, self.game_id)).fetchone()
            chunks = db.execute("SELECT * FROM chunks WHERE document_id=? ORDER BY position", (document_id,)).fetchall() if not document["deleted"] else []
            # A health audit can discover corruption in a previously applied revision.
            # Invalidate before touching vectors so a failed repair also stays hidden.
            db.execute("UPDATE documents SET applied_revision=0 WHERE document_id=?", (document_id,))
        where = {"$and": [{"game_id": self.game_id}, {"document_id": document_id}]}
        existing = self.collection.get(where=where, include=["documents", "metadatas"], limit=MAX_CHUNKS * 2 + 1)
        by_id = {key: (text, metadata) for key, text, metadata in
                 zip(existing["ids"], existing["documents"], existing["metadatas"])}
        desired = {row["id"]: row for row in chunks}
        changed = [row for row in chunks if row["id"] not in by_id or by_id[row["id"]][0] != row["text"]]
        metadata_only = [row for row in chunks if row["id"] in by_id and by_id[row["id"]][0] == row["text"]
                         and by_id[row["id"]][1] != json.loads(row["metadata"])]

        def replacement_metadata(row):
            canonical = json.loads(row["metadata"])
            previous = by_id.get(row["id"], (None, None))[1] or {}
            # Chroma merges metadata on both update and upsert; None removes keys.
            return {**{key: None for key in previous if key not in canonical}, **canonical}

        for start in range(0, len(changed), BATCH_SIZE):
            batch = changed[start:start + BATCH_SIZE]
            self.collection.upsert(ids=[row["id"] for row in batch], documents=[row["text"] for row in batch],
                                   metadatas=[replacement_metadata(row) for row in batch])
        for start in range(0, len(metadata_only), BATCH_SIZE):
            batch = metadata_only[start:start + BATCH_SIZE]
            self.collection.update(ids=[row["id"] for row in batch], metadatas=[replacement_metadata(row) for row in batch])
        obsolete = sorted(set(by_id) - set(desired))
        for start in range(0, len(obsolete), BATCH_SIZE):
            self.collection.delete(ids=obsolete[start:start + BATCH_SIZE])
        # Oversized corruption is cleaned in bounded passes, never marked complete early.
        if len(existing["ids"]) > MAX_CHUNKS * 2:
            raise RuntimeError("vector rows exceed bounded application; reconcile again")
        # No reader may observe this revision as applied until Chroma returns
        # exactly the expected IDs, texts and metadata. Failure leaves it pending.
        if changed or metadata_only or obsolete:
            saved = self.collection.get(where=where, limit=MAX_CHUNKS + 1, include=["documents", "metadatas"])
            actual = dict(zip(saved["ids"], zip(saved["documents"], saved["metadatas"])))
            expected = {key: (row["text"], json.loads(row["metadata"])) for key, row in desired.items()}
            if actual != expected:
                raise RuntimeError("Vector read-back mismatch")
        with self._db() as db:
            db.execute("UPDATE documents SET applied_revision=revision WHERE document_id=?", (document_id,))
        return bool(changed or metadata_only or obsolete)

    def refresh(self, documents, max_documents=100, delete_missing=False, *, only_unknown=False):
        limit = _limit(max_documents)
        if not isinstance(documents, list) or len(documents) > limit:
            raise ValueError("refresh requires a document list within max_documents")
        if not isinstance(delete_missing, bool):
            raise ValueError("delete_missing must be boolean")
        if only_unknown and delete_missing:
            raise ValueError("Discovery cannot remove existing sources")
        prepared = []
        for row in documents:
            if not isinstance(row, dict) or "source" not in row or "text" not in row:
                raise ValueError("each document needs source and text")
            prepared.append(self._prepare(row["source"], row["text"], row.get("metadata")))
        sources = {row[0] for row in prepared}
        if len(sources) != len(prepared):
            raise ValueError("refresh sources must be unique")
        with self._writes:
            with self._db() as db:
                old = db.execute("SELECT source FROM documents WHERE game_id=? AND deleted=0 ORDER BY source", (self.game_id,)).fetchall() if delete_missing else []
            removed = [row["source"] for row in old if row["source"] not in sources]
            if len(prepared) + len(removed) > limit:
                raise ValueError("refresh writes including deletions exceed max_documents")
            result = {"upserted": 0, "deleted": 0, "failed": 0, "errors": []}
            for item in prepared:
                try:
                    if only_unknown and self.has_source(item[0]):
                        continue
                    self._upsert(item)
                    result["upserted"] += 1
                except Exception as exc:
                    result["failed"] += 1
                    result["errors"].append({"source": item[0], "error": type(exc).__name__})
            for source in removed:
                try:
                    result["deleted"] += int(self.delete(source))
                except Exception as exc:
                    result["failed"] += 1
                    result["errors"].append({"source": source, "error": type(exc).__name__})
            return result

    def reconcile(self, max_documents=100):
        limit = _limit(max_documents)
        with self._writes:
            with self._db() as db:
                db.execute("INSERT OR IGNORE INTO maintenance(game_id) VALUES (?)", (self.game_id,))
                state = db.execute("SELECT * FROM maintenance WHERE game_id=?", (self.game_id,)).fetchone()
                pending = db.execute("SELECT document_id FROM documents WHERE game_id=? AND revision!=applied_revision ORDER BY document_id LIMIT ?", (self.game_id, limit)).fetchall()
                remaining = limit - len(pending)
                healthy = db.execute("""SELECT document_id FROM documents WHERE game_id=? AND revision=applied_revision
                                     ORDER BY document_id<=?,document_id LIMIT ?""", (self.game_id, state["document_cursor"], remaining)).fetchall()
                chosen = pending + healthy
            result = {"checked": len(chosen), "repaired": 0, "failed": 0, "orphans_deleted": 0, "errors": []}
            for row in chosen:
                try:
                    result["repaired"] += int(self._apply(row["document_id"]))
                except Exception as exc:
                    result["failed"] += 1
                    result["errors"].append({"document_id": row["document_id"], "error": type(exc).__name__})
            with self._db() as db:
                if healthy:
                    db.execute("UPDATE maintenance SET document_cursor=? WHERE game_id=?", (healthy[-1]["document_id"], self.game_id))
            # Bounded rotating scan also finds managed rows with missing document
            # metadata. Unmanaged legacy IDs are intentionally preserved.
            try:
                page = self.collection.get(where={"game_id": self.game_id}, include=["metadatas"], limit=BATCH_SIZE,
                                           offset=state["vector_offset"])
                orphan_ids = []
                with self._db() as db:
                    for key, metadata in zip(page["ids"], page["metadatas"]):
                        if not (metadata or {}).get("document_id") and not re.fullmatch(r"doc_[0-9a-f]{64}_\d+", key):
                            continue
                        expected = db.execute("""SELECT 1 FROM chunks c JOIN documents d ON c.document_id=d.document_id
                                               WHERE c.id=? AND d.game_id=? AND d.deleted=0""", (key, self.game_id)).fetchone()
                        if not expected:
                            orphan_ids.append(key)
                if orphan_ids:
                    self.collection.delete(ids=orphan_ids)
                result["orphans_deleted"] = len(orphan_ids)
                offset = state["vector_offset"] + len(page["ids"]) - len(orphan_ids) if len(page["ids"]) == BATCH_SIZE else 0
                with self._db() as db:
                    db.execute("UPDATE maintenance SET vector_offset=? WHERE game_id=?", (offset, self.game_id))
            except Exception as exc:
                result["failed"] += 1
                result["errors"].append({"error": type(exc).__name__})
            return result
