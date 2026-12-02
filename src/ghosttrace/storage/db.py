"""SQLite database schema, connection management, and FTS5 query helpers."""

from __future__ import annotations

import sqlite3
import threading
import time
from pathlib import Path
from typing import Any, Iterator, Literal, Sequence
from urllib.parse import urlparse

from pydantic import BaseModel

from ghosttrace.schemas import CaptureRecord, ChunkRecord, Session

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS sessions (
    session_id TEXT PRIMARY KEY,
    app_name TEXT NOT NULL,
    window_title_start TEXT NOT NULL,
    started_at_ms INTEGER NOT NULL,
    ended_at_ms INTEGER,
    session_topic TEXT,
    updated_at_ms INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS captures (
    capture_id TEXT PRIMARY KEY,
    session_id TEXT NOT NULL,
    prev_capture_id TEXT,
    next_capture_id TEXT,
    captured_at_ms INTEGER NOT NULL,
    phash_hex TEXT,
    app_name TEXT NOT NULL,
    window_title TEXT NOT NULL,
    source_uri TEXT,
    source_locator TEXT,
    extraction_route TEXT NOT NULL,
    structured_json TEXT,
    session_topic_snap TEXT,
    is_deleted INTEGER NOT NULL DEFAULT 0,
    FOREIGN KEY (session_id) REFERENCES sessions(session_id) ON DELETE CASCADE,
    FOREIGN KEY (prev_capture_id) REFERENCES captures(capture_id) ON DELETE SET NULL,
    FOREIGN KEY (next_capture_id) REFERENCES captures(capture_id) ON DELETE SET NULL
);

CREATE INDEX IF NOT EXISTS idx_captures_session_time
    ON captures(session_id, captured_at_ms);

CREATE INDEX IF NOT EXISTS idx_captures_global_time
    ON captures(is_deleted, captured_at_ms);

CREATE INDEX IF NOT EXISTS idx_captures_time
    ON captures(is_deleted, captured_at_ms, capture_id);

CREATE INDEX IF NOT EXISTS idx_captures_app_time
    ON captures(is_deleted, LOWER(app_name), captured_at_ms, capture_id);

CREATE TABLE IF NOT EXISTS chunks (
    chunk_id TEXT PRIMARY KEY,
    capture_id TEXT NOT NULL,
    session_id TEXT NOT NULL,
    chunk_type TEXT NOT NULL CHECK (
        chunk_type IN ('visual_summary', 'entities', 'ui_text', 'ocr_text', 'topic', 'open_tabs')
    ),
    chunk_index INTEGER NOT NULL DEFAULT 0,
    content_text TEXT NOT NULL,
    embedding BLOB,
    embedding_dim INTEGER,
    created_at_ms INTEGER NOT NULL,
    FOREIGN KEY (capture_id) REFERENCES captures(capture_id) ON DELETE CASCADE,
    FOREIGN KEY (session_id) REFERENCES sessions(session_id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_chunks_capture_id ON chunks(capture_id);
CREATE INDEX IF NOT EXISTS idx_chunks_session_id ON chunks(session_id);

CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
    chunk_id UNINDEXED,
    capture_id UNINDEXED,
    chunk_type UNINDEXED,
    content_text,
    content='chunks',
    content_rowid='rowid',
    tokenize='porter unicode61'
);

CREATE TRIGGER IF NOT EXISTS chunks_ai AFTER INSERT ON chunks BEGIN
    INSERT INTO chunks_fts(rowid, chunk_id, capture_id, chunk_type, content_text)
    VALUES (new.rowid, new.chunk_id, new.capture_id, new.chunk_type, new.content_text);
END;

CREATE TRIGGER IF NOT EXISTS chunks_ad AFTER DELETE ON chunks BEGIN
    INSERT INTO chunks_fts(chunks_fts, rowid, chunk_id, capture_id, chunk_type, content_text)
    VALUES ('delete', old.rowid, old.chunk_id, old.capture_id, old.chunk_type, old.content_text);
END;

CREATE TRIGGER IF NOT EXISTS chunks_au AFTER UPDATE ON chunks BEGIN
    INSERT INTO chunks_fts(chunks_fts, rowid, chunk_id, capture_id, chunk_type, content_text)
    VALUES ('delete', old.rowid, old.chunk_id, old.capture_id, old.chunk_type, old.content_text);
    INSERT INTO chunks_fts(rowid, chunk_id, capture_id, chunk_type, content_text)
    VALUES (new.rowid, new.chunk_id, new.capture_id, new.chunk_type, new.content_text);
END;
"""


class _MaterializedCursor:
    """Thread-safe materialized cursor whose rows are fetched atomically under ``RLock``."""

    def __init__(self, cursor: sqlite3.Cursor) -> None:
        self.description = cursor.description
        self.rowcount = cursor.rowcount
        self.lastrowid = cursor.lastrowid
        self.arraysize = cursor.arraysize
        self._rows: list[Any] = cursor.fetchall() if cursor.description is not None else []
        self._idx = 0

    def fetchone(self) -> Any:
        if self._idx >= len(self._rows):
            return None
        row = self._rows[self._idx]
        self._idx += 1
        return row

    def fetchmany(self, size: int | None = None) -> list[Any]:
        n = self.arraysize if size is None else size
        if n <= 0:
            return []
        chunk = self._rows[self._idx : self._idx + n]
        self._idx += len(chunk)
        return chunk

    def fetchall(self) -> list[Any]:
        rest = self._rows[self._idx :]
        self._idx = len(self._rows)
        return rest

    def __iter__(self) -> Iterator[Any]:
        while self._idx < len(self._rows):
            yield self._rows[self._idx]
            self._idx += 1

    def close(self) -> None:
        pass


class _LockedConnection(sqlite3.Connection):
    """Thread-safe ``sqlite3.Connection`` subclass guarded by a re-entrant ``RLock``."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._lock = threading.RLock()

    @property
    def lock(self) -> threading.RLock:
        return self._lock

    def __enter__(self) -> _LockedConnection:
        self._lock.acquire()
        try:
            super().__enter__()
            return self
        except BaseException:
            self._lock.release()
            raise

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> Any:
        try:
            return super().__exit__(exc_type, exc_val, exc_tb)
        finally:
            self._lock.release()

    def execute(self, sql: str, parameters: Any = ()) -> Any:
        with self._lock:
            cur = super().execute(sql, parameters)
            try:
                return _MaterializedCursor(cur)
            finally:
                cur.close()

    def executemany(self, sql: str, seq_of_parameters: Any) -> Any:
        with self._lock:
            cur = super().executemany(sql, seq_of_parameters)
            try:
                return _MaterializedCursor(cur)
            finally:
                cur.close()

    def executescript(self, sql_script: str) -> Any:
        with self._lock:
            cur = super().executescript(sql_script)
            try:
                return _MaterializedCursor(cur)
            finally:
                cur.close()

    def commit(self) -> None:
        with self._lock:
            super().commit()

    def rollback(self) -> None:
        with self._lock:
            super().rollback()

    def close(self) -> None:
        with self._lock:
            super().close()


def resolve_db_path_from_conn(conn: sqlite3.Connection) -> Path | None:
    """Resolve the filesystem database path from an open SQLite connection, or None."""
    try:
        rows = conn.execute("PRAGMA database_list").fetchall()
        for row in rows:
            name = row["name"] if isinstance(row, sqlite3.Row) else row[1]
            file_path = row["file"] if isinstance(row, sqlite3.Row) else row[2]
            if name == "main" and file_path:
                return Path(str(file_path))
    except Exception:
        pass
    return None


def connect_db(db_path: str | Path) -> sqlite3.Connection:
    """Open a thread-safe SQLite connection with WAL mode, NORMAL sync, and busy timeout."""
    db_str = str(db_path)
    if db_str != ":memory:":
        Path(db_str).parent.mkdir(parents=True, exist_ok=True)

    conn = sqlite3.connect(
        db_str,
        timeout=10.0,
        check_same_thread=False,
        factory=_LockedConnection,
    )
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode = WAL;")
    conn.execute("PRAGMA synchronous = NORMAL;")
    conn.execute("PRAGMA busy_timeout = 5000;")
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


def _migrate_chunks_check_constraint(conn: sqlite3.Connection) -> None:
    """Upgrade legacy ``chunks`` table CHECK constraint to allow ``'open_tabs'`` and ``'entities'``."""
    row = conn.execute(
        "SELECT sql FROM sqlite_master WHERE type = 'table' AND name = 'chunks'"
    ).fetchone()
    if row is None or not row["sql"]:
        return
    if "'open_tabs'" in row["sql"] and "'entities'" in row["sql"]:
        return

    conn.execute("PRAGMA foreign_keys = OFF;")
    try:
        with conn:
            conn.executescript(
                """
                DROP TRIGGER IF EXISTS chunks_ai;
                DROP TRIGGER IF EXISTS chunks_ad;
                DROP TRIGGER IF EXISTS chunks_au;
                ALTER TABLE chunks RENAME TO chunks_legacy;
                CREATE TABLE chunks (
                    chunk_id TEXT PRIMARY KEY,
                    capture_id TEXT NOT NULL,
                    session_id TEXT NOT NULL,
                    chunk_type TEXT NOT NULL CHECK (
                        chunk_type IN ('visual_summary', 'entities', 'ui_text', 'ocr_text', 'topic', 'open_tabs')
                    ),
                    chunk_index INTEGER NOT NULL DEFAULT 0,
                    content_text TEXT NOT NULL,
                    embedding BLOB,
                    embedding_dim INTEGER,
                    created_at_ms INTEGER NOT NULL,
                    FOREIGN KEY (capture_id) REFERENCES captures(capture_id) ON DELETE CASCADE,
                    FOREIGN KEY (session_id) REFERENCES sessions(session_id) ON DELETE CASCADE
                );
                INSERT INTO chunks (
                    chunk_id, capture_id, session_id, chunk_type, chunk_index,
                    content_text, embedding, embedding_dim, created_at_ms
                )
                SELECT
                    chunk_id, capture_id, session_id, chunk_type, chunk_index,
                    content_text, embedding, embedding_dim, created_at_ms
                FROM chunks_legacy;
                DROP TABLE chunks_legacy;
                CREATE INDEX IF NOT EXISTS idx_chunks_capture_id ON chunks(capture_id);
                CREATE INDEX IF NOT EXISTS idx_chunks_session_id ON chunks(session_id);
                CREATE TRIGGER chunks_ai AFTER INSERT ON chunks BEGIN
                    INSERT INTO chunks_fts(rowid, chunk_id, capture_id, chunk_type, content_text)
                    VALUES (new.rowid, new.chunk_id, new.capture_id, new.chunk_type, new.content_text);
                END;
                CREATE TRIGGER chunks_ad AFTER DELETE ON chunks BEGIN
                    INSERT INTO chunks_fts(chunks_fts, rowid, chunk_id, capture_id, chunk_type, content_text)
                    VALUES ('delete', old.rowid, old.chunk_id, old.capture_id, old.chunk_type, old.content_text);
                END;
                CREATE TRIGGER chunks_au AFTER UPDATE ON chunks BEGIN
                    INSERT INTO chunks_fts(chunks_fts, rowid, chunk_id, capture_id, chunk_type, content_text)
                    VALUES ('delete', old.rowid, old.chunk_id, old.capture_id, old.chunk_type, old.content_text);
                    INSERT INTO chunks_fts(rowid, chunk_id, capture_id, chunk_type, content_text)
                    VALUES (new.rowid, new.chunk_id, new.capture_id, new.chunk_type, new.content_text);
                END;
                INSERT INTO chunks_fts(chunks_fts) VALUES ('rebuild');
                """
            )
    finally:
        conn.execute("PRAGMA foreign_keys = ON;")


def ensure_fts5_porter_tokenizer(conn: sqlite3.Connection) -> bool:
    """Idempotently migrate ``chunks_fts`` to ``tokenize='porter unicode61'``."""
    row = conn.execute(
        "SELECT sql FROM sqlite_master WHERE type = 'table' AND name = 'chunks_fts'"
    ).fetchone()
    if row is None or not row["sql"]:
        return False
    if "porter" in str(row["sql"]).lower():
        return False

    with conn:
        conn.execute("DROP TRIGGER IF EXISTS chunks_ai")
        conn.execute("DROP TRIGGER IF EXISTS chunks_ad")
        conn.execute("DROP TRIGGER IF EXISTS chunks_au")
        conn.execute("DROP TABLE IF EXISTS chunks_fts")
        conn.execute(
            """
            CREATE VIRTUAL TABLE chunks_fts USING fts5(
                chunk_id UNINDEXED,
                capture_id UNINDEXED,
                chunk_type UNINDEXED,
                content_text,
                content='chunks',
                content_rowid='rowid',
                tokenize='porter unicode61'
            )
            """
        )
        conn.execute(
            """
            CREATE TRIGGER chunks_ai AFTER INSERT ON chunks BEGIN
                INSERT INTO chunks_fts(rowid, chunk_id, capture_id, chunk_type, content_text)
                VALUES (new.rowid, new.chunk_id, new.capture_id, new.chunk_type, new.content_text);
            END
            """
        )
        conn.execute(
            """
            CREATE TRIGGER chunks_ad AFTER DELETE ON chunks BEGIN
                INSERT INTO chunks_fts(chunks_fts, rowid, chunk_id, capture_id, chunk_type, content_text)
                VALUES ('delete', old.rowid, old.chunk_id, old.capture_id, old.chunk_type, old.content_text);
            END
            """
        )
        conn.execute(
            """
            CREATE TRIGGER chunks_au AFTER UPDATE ON chunks BEGIN
                INSERT INTO chunks_fts(chunks_fts, rowid, chunk_id, capture_id, chunk_type, content_text)
                VALUES ('delete', old.rowid, old.chunk_id, old.capture_id, old.chunk_type, old.content_text);
                INSERT INTO chunks_fts(rowid, chunk_id, capture_id, chunk_type, content_text)
                VALUES (new.rowid, new.chunk_id, new.capture_id, new.chunk_type, new.content_text);
            END
            """
        )
        conn.execute("INSERT INTO chunks_fts(chunks_fts) VALUES('rebuild')")
    return True


def init_db(db_path: str | Path) -> sqlite3.Connection:
    """Initialize the GhostTrace database schema and return an open connection."""
    conn = connect_db(db_path)
    conn.executescript(SCHEMA_SQL)
    _migrate_chunks_check_constraint(conn)
    ensure_fts5_porter_tokenizer(conn)
    conn.commit()
    return conn


def create_session(conn: sqlite3.Connection, session: Session) -> None:
    """Insert a new session row."""
    with conn:
        conn.execute(
            """
            INSERT INTO sessions (
                session_id,
                app_name,
                window_title_start,
                started_at_ms,
                ended_at_ms,
                session_topic,
                updated_at_ms
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                session.session_id,
                session.app_name,
                session.window_title_start,
                session.started_at_ms,
                session.ended_at_ms,
                session.session_topic,
                session.updated_at_ms,
            ),
        )


def update_session(
    conn: sqlite3.Connection,
    session_id: str,
    *,
    ended_at_ms: int | None = None,
    session_topic: str | None = None,
    updated_at_ms: int | None = None,
) -> bool:
    """Update mutable fields on an existing session. Returns True if a row was updated."""
    fields: list[str] = []
    values: list[Any] = []

    if ended_at_ms is not None:
        fields.append("ended_at_ms = ?")
        values.append(ended_at_ms)
    if session_topic is not None:
        fields.append("session_topic = ?")
        values.append(session_topic)
    if updated_at_ms is not None:
        fields.append("updated_at_ms = ?")
        values.append(updated_at_ms)

    if not fields:
        return False

    values.append(session_id)
    with conn:
        cursor = conn.execute(
            f"UPDATE sessions SET {', '.join(fields)} WHERE session_id = ?",
            values,
        )
    return cursor.rowcount > 0


def upsert_session(conn: sqlite3.Connection, session: Session) -> None:
    """Insert a session or update its mutable metadata if it already exists."""
    with conn:
        conn.execute(
            """
            INSERT INTO sessions (
                session_id,
                app_name,
                window_title_start,
                started_at_ms,
                ended_at_ms,
                session_topic,
                updated_at_ms
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(session_id) DO UPDATE SET
                ended_at_ms = COALESCE(excluded.ended_at_ms, sessions.ended_at_ms),
                session_topic = COALESCE(excluded.session_topic, sessions.session_topic),
                updated_at_ms = excluded.updated_at_ms
            """,
            (
                session.session_id,
                session.app_name,
                session.window_title_start,
                session.started_at_ms,
                session.ended_at_ms,
                session.session_topic,
                session.updated_at_ms,
            ),
        )


def get_session(conn: sqlite3.Connection, session_id: str) -> Session | None:
    """Fetch a session by ID, or return None if not found."""
    row = conn.execute(
        "SELECT * FROM sessions WHERE session_id = ?",
        (session_id,),
    ).fetchone()
    if row is None:
        return None
    return Session(**dict(row))


def insert_capture_with_chunks(
    conn: sqlite3.Connection,
    capture: CaptureRecord,
    chunks: Sequence[ChunkRecord],
) -> None:
    """Atomically insert a parent capture and its child chunks.

    If ``capture.prev_capture_id`` is set, updates that previous capture's
    ``next_capture_id`` to point to ``capture.capture_id`` within the same transaction.
    """
    with conn:
        conn.execute(
            """
            INSERT INTO captures (
                capture_id,
                session_id,
                prev_capture_id,
                next_capture_id,
                captured_at_ms,
                phash_hex,
                app_name,
                window_title,
                source_uri,
                source_locator,
                extraction_route,
                structured_json,
                session_topic_snap,
                is_deleted
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                capture.capture_id,
                capture.session_id,
                capture.prev_capture_id,
                capture.next_capture_id,
                capture.captured_at_ms,
                capture.phash_hex,
                capture.app_name,
                capture.window_title,
                capture.source_uri,
                capture.source_locator,
                capture.extraction_route,
                capture.structured_json,
                capture.session_topic_snap,
                int(capture.is_deleted),
            ),
        )

        if capture.prev_capture_id is not None:
            conn.execute(
                "UPDATE captures SET next_capture_id = ? WHERE capture_id = ?",
                (capture.capture_id, capture.prev_capture_id),
            )

        conn.executemany(
            """
            INSERT INTO chunks (
                chunk_id,
                capture_id,
                session_id,
                chunk_type,
                chunk_index,
                content_text,
                embedding,
                embedding_dim,
                created_at_ms
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (
                    chunk.chunk_id,
                    chunk.capture_id,
                    chunk.session_id,
                    chunk.chunk_type,
                    chunk.chunk_index,
                    chunk.content_text,
                    chunk.embedding,
                    chunk.embedding_dim,
                    chunk.created_at_ms,
                )
                for chunk in chunks
            ],
        )


def search_chunks_fts(
    conn: sqlite3.Connection,
    query: str,
    *,
    limit: int = 20,
    include_deleted: bool = False,
    min_ts_ms: int | None = None,
    max_ts_ms: int | None = None,
    exclude_capture_id: str | None = None,
    app_name: str | None = None,
    domain_filter: str | None = None,
) -> list[dict[str, Any]]:
    """Run an FTS5 keyword search over ``chunks_fts`` joined with capture metadata."""
    cleaned_query = query.strip()
    if not cleaned_query:
        return []

    clauses: list[str] = ["chunks_fts MATCH ?"]
    params: list[Any] = [cleaned_query]

    if not include_deleted:
        clauses.append("cap.is_deleted = 0")
    clauses.append("LOWER(TRIM(cap.window_title)) NOT IN ('program manager', 'task switching')")
    clauses.append("NOT (LOWER(TRIM(cap.app_name)) = 'explorer.exe' AND TRIM(cap.window_title) = '')")
    if min_ts_ms is not None:
        clauses.append("cap.captured_at_ms >= ?")
        params.append(min_ts_ms)
    if max_ts_ms is not None:
        clauses.append("cap.captured_at_ms <= ?")
        params.append(max_ts_ms)
    if exclude_capture_id is not None:
        clauses.append("cap.capture_id != ?")
        params.append(exclude_capture_id)
    if app_name and app_name.strip():
        clauses.append("LOWER(cap.app_name) = ?")
        params.append(app_name.strip().lower())
    if domain_filter and domain_filter.strip():
        clauses.append("LOWER(COALESCE(cap.source_uri, '')) LIKE ?")
        params.append(f"%{domain_filter.strip().lower()}%")

    where_sql = " AND ".join(clauses)
    sql = f"""
        SELECT
            f.chunk_id,
            f.capture_id,
            f.chunk_type,
            f.content_text,
            bm25(chunks_fts) AS rank,
            c.session_id,
            c.chunk_index,
            c.created_at_ms,
            cap.app_name,
            cap.window_title,
            cap.source_uri,
            cap.captured_at_ms
        FROM chunks_fts AS f
        JOIN chunks AS c ON c.chunk_id = f.chunk_id
        JOIN captures AS cap ON cap.capture_id = f.capture_id
        WHERE {where_sql}
        ORDER BY rank ASC
        LIMIT ?
    """
    params.append(limit)
    rows = conn.execute(sql, params).fetchall()
    return [dict(row) for row in rows]


_TRANSIENT_SHELL_SQL = (
    "AND LOWER(TRIM(window_title)) NOT IN ('program manager', 'task switching') "
    "AND NOT (LOWER(TRIM(app_name)) = 'explorer.exe' AND TRIM(window_title) = '')"
)


class CursorPage(BaseModel):
    """Constant-time B-tree keyset page of chronological captures."""

    items: list[CaptureRecord]
    next_cursor_ms: int | None = None
    next_cursor_id: str | None = None
    has_more: bool = False


def _capture_dedup_signature(row: sqlite3.Row) -> tuple[str, str, str]:
    app = str(row["app_name"] or "").strip().lower()
    title = str(row["window_title"] or "").strip().lower()
    uri = str(row["source_uri"] or "").strip().lower()
    return (app, title, uri)


def list_timeline_cursor(
    conn: sqlite3.Connection,
    *,
    app_name: str | None = None,
    domain_filter: str | None = None,
    min_captured_at_ms: int | None = None,
    max_captured_at_ms: int | None = None,
    cursor_ms: int | None = None,
    cursor_id: str | None = None,
    direction: Literal["before", "after"] | str = "before",
    limit: int = 10,
    collapse_consecutive: bool = True,
) -> CursorPage:
    """Paginate chronological captures in O(log N) via keyset cursors on ``idx_captures_time``."""
    if direction not in {"before", "after"}:
        raise ValueError(f"Invalid cursor direction: {direction!r}")
    if limit <= 0:
        return CursorPage(items=[], next_cursor_ms=None, next_cursor_id=None, has_more=False)

    is_before = direction == "before"
    cmp_op = "<" if is_before else ">"
    order_dir = "DESC" if is_before else "ASC"

    extra_clauses: list[str] = []
    base_params: list[Any] = []
    if app_name and app_name.strip():
        extra_clauses.append("AND LOWER(app_name) = ?")
        base_params.append(app_name.strip().lower())
    if domain_filter and domain_filter.strip():
        extra_clauses.append("AND LOWER(COALESCE(source_uri, '')) LIKE ?")
        base_params.append(f"%{domain_filter.strip().lower()}%")
    if min_captured_at_ms is not None:
        extra_clauses.append("AND captured_at_ms >= ?")
        base_params.append(min_captured_at_ms)
    if max_captured_at_ms is not None:
        extra_clauses.append("AND captured_at_ms <= ?")
        base_params.append(max_captured_at_ms)
    filter_sql = " ".join(extra_clauses)

    chunk_size = max(limit * 3, 20)
    scan_ms = cursor_ms
    scan_id = cursor_id

    items: list[CaptureRecord] = []
    last_sig: tuple[str, str, str] | None = None
    next_cursor_ms: int | None = None
    next_cursor_id: str | None = None
    has_more = False

    while True:
        cursor_clause = ""
        params = list(base_params)
        if scan_ms is not None and scan_id is not None:
            cursor_clause = f"AND (captured_at_ms, capture_id) {cmp_op} (?, ?)"
            params.extend([scan_ms, scan_id])
        elif scan_ms is not None:
            cursor_clause = f"AND captured_at_ms {cmp_op} ?"
            params.append(scan_ms)

        params.append(chunk_size)
        rows = conn.execute(
            f"""
            SELECT *
            FROM captures
            WHERE is_deleted = 0
            {_TRANSIENT_SHELL_SQL}
            {filter_sql}
            {cursor_clause}
            ORDER BY captured_at_ms {order_dir}, capture_id {order_dir}
            LIMIT ?
            """,
            params,
        ).fetchall()

        if not rows:
            has_more = False
            break

        for row in rows:
            row_ms = int(row["captured_at_ms"])
            row_id = str(row["capture_id"])
            sig = _capture_dedup_signature(row)

            if len(items) < limit:
                if collapse_consecutive and last_sig is not None and sig == last_sig:
                    # Advance cursor past collapsed consecutive duplicates so the next page starts cleanly.
                    next_cursor_ms = row_ms
                    next_cursor_id = row_id
                    continue

                data = dict(row)
                data["is_deleted"] = bool(data["is_deleted"])
                items.append(CaptureRecord(**data))
                last_sig = sig
                next_cursor_ms = row_ms
                next_cursor_id = row_id
            else:
                if collapse_consecutive and last_sig is not None and sig == last_sig:
                    next_cursor_ms = row_ms
                    next_cursor_id = row_id
                    continue
                has_more = True
                break

        if has_more or len(rows) < chunk_size:
            break

        scan_ms = int(rows[-1]["captured_at_ms"])
        scan_id = str(rows[-1]["capture_id"])

    if not items:
        return CursorPage(items=[], next_cursor_ms=None, next_cursor_id=None, has_more=False)

    return CursorPage(
        items=items,
        next_cursor_ms=next_cursor_ms,
        next_cursor_id=next_cursor_id,
        has_more=has_more,
    )


_KNOWN_SOURCES_LOCK = threading.Lock()
_KNOWN_SOURCES_CACHE: dict[str, tuple[float, int, dict[str, str], dict[str, str]]] = {}

_GENERIC_SUBDOMAINS = frozenset(
    {"www", "m", "mobile", "app", "web", "docs", "help", "support", "blog", "news", "shop", "store", "auth", "login", "accounts"}
)
_SECOND_LEVEL_TLDS = frozenset({"co", "com", "org", "net", "edu", "gov", "ac"})
_STATIC_APP_ALIASES: dict[str, tuple[str, ...]] = {
    "code.exe": ("vscode", "vs code", "visual studio code"),
    "chrome.exe": ("chrome", "google chrome"),
    "msedge.exe": ("edge", "microsoft edge", "msedge"),
    "brave.exe": ("brave", "brave browser"),
    "firefox.exe": ("firefox", "mozilla firefox"),
    "windowsterminal.exe": ("terminal", "windows terminal", "windowsterminal"),
    "powershell.exe": ("powershell",),
    "pwsh.exe": ("powershell", "pwsh"),
    "snippingtool.exe": ("snippingtool", "snipping tool"),
    "screensketch.exe": ("screensketch", "snipping tool"),
    "whatsapp.root.exe": ("whatsapp", "whatsapp.root"),
    "whatsapp.exe": ("whatsapp",),
    "spotify.exe": ("spotify",),
    "explorer.exe": ("explorer", "file explorer"),
}


def get_known_sources(
    conn: sqlite3.Connection,
    *,
    ttl_sec: float = 30.0,
) -> tuple[dict[str, str], dict[str, str]]:
    """Return ``(known_apps, known_domains)`` discovered from live ``captures`` with a 30s TTL cache."""
    db_path = resolve_db_path_from_conn(conn)
    cache_key = str(db_path) if db_path is not None else f"mem:{id(conn)}"
    now = time.monotonic()

    try:
        cnt_row = conn.execute("SELECT COUNT(*) FROM captures WHERE is_deleted = 0").fetchone()
        cap_count = int(cnt_row[0]) if cnt_row is not None else 0
    except Exception:
        cap_count = -1

    with _KNOWN_SOURCES_LOCK:
        cached = _KNOWN_SOURCES_CACHE.get(cache_key)
        if cached is not None:
            expires_at, cached_count, c_apps, c_domains = cached
            if now < expires_at and cached_count == cap_count:
                return dict(c_apps), dict(c_domains)

    known_apps: dict[str, str] = {}
    known_domains: dict[str, str] = {}

    try:
        app_rows = conn.execute(
            "SELECT DISTINCT LOWER(TRIM(app_name)) AS app_name FROM captures WHERE is_deleted = 0"
        ).fetchall()
    except Exception:
        app_rows = []

    for row in app_rows:
        app_lower = str(row["app_name"] or "").strip().lower()
        if not app_lower or app_lower == "unknown":
            continue
        known_apps[app_lower] = app_lower
        stem = app_lower[:-4] if app_lower.endswith(".exe") else app_lower
        if len(stem) >= 3:
            known_apps.setdefault(stem, app_lower)
            spaced = stem.replace("_", " ").replace("-", " ").replace(".", " ").strip()
            if len(spaced) >= 3:
                known_apps.setdefault(spaced, app_lower)
        for alias in _STATIC_APP_ALIASES.get(app_lower, ()):
            known_apps[alias] = app_lower

    try:
        uri_rows = conn.execute(
            """
            SELECT DISTINCT source_uri
            FROM captures
            WHERE is_deleted = 0
              AND source_uri IS NOT NULL
              AND (LOWER(source_uri) LIKE 'http://%' OR LOWER(source_uri) LIKE 'https://%')
            """
        ).fetchall()
    except Exception:
        uri_rows = []

    brand_hosts: dict[str, set[str]] = {}
    for row in uri_rows:
        raw_uri = str(row["source_uri"] or "").strip().lower()
        if not raw_uri:
            continue
        parsed = urlparse(raw_uri)
        host = (parsed.hostname or "").strip().lower()
        if host.startswith("www."):
            host = host[4:]
        if not host or host in {"localhost", "127.0.0.1"}:
            continue
        known_domains[host] = host
        parts = [p for p in host.split(".") if p]
        if len(parts) >= 3 and parts[-2] in _SECOND_LEVEL_TLDS:
            brand = parts[-3]
        elif len(parts) >= 3 and parts[0] not in _GENERIC_SUBDOMAINS and parts[-2] in {"google", "github", "microsoft"}:
            # e.g., gemini.google.com -> "gemini"
            brand = parts[0]
        elif len(parts) >= 2:
            brand = parts[-2]
        else:
            brand = host

        if len(brand) >= 3:
            brand_hosts.setdefault(brand, set()).add(host)
        if len(parts) >= 3 and parts[0] not in _GENERIC_SUBDOMAINS and len(parts[0]) >= 3:
            brand_hosts.setdefault(parts[0], set()).add(host)

    for brand, hosts in brand_hosts.items():
        if len(hosts) == 1:
            known_domains[brand] = next(iter(hosts))
        else:
            # Multiple TLDs/subdomains for the same brand (e.g. amazon.in + amazon.com) -> prefix match
            known_domains[brand] = f"{brand}."

    with _KNOWN_SOURCES_LOCK:
        _KNOWN_SOURCES_CACHE[cache_key] = (now + ttl_sec, cap_count, dict(known_apps), dict(known_domains))
    return known_apps, known_domains
