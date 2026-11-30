"""SQLite database schema, connection management, and FTS5 query helpers."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any, Sequence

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

CREATE TABLE IF NOT EXISTS chunks (
    chunk_id TEXT PRIMARY KEY,
    capture_id TEXT NOT NULL,
    session_id TEXT NOT NULL,
    chunk_type TEXT NOT NULL CHECK (
        chunk_type IN ('visual_summary', 'ui_text', 'ocr_text', 'topic', 'open_tabs')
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
    content_rowid='rowid'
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


def connect_db(db_path: str | Path) -> sqlite3.Connection:
    """Open a SQLite connection with WAL mode and foreign keys enabled."""
    db_str = str(db_path)
    if db_str != ":memory:":
        Path(db_str).parent.mkdir(parents=True, exist_ok=True)

    conn = sqlite3.connect(db_str)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode = WAL;")
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


def _migrate_chunks_check_constraint(conn: sqlite3.Connection) -> None:
    """Upgrade legacy ``chunks`` table CHECK constraint to allow ``'open_tabs'``."""
    row = conn.execute(
        "SELECT sql FROM sqlite_master WHERE type = 'table' AND name = 'chunks'"
    ).fetchone()
    if row is None or not row["sql"]:
        return
    if "'open_tabs'" in row["sql"]:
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
                        chunk_type IN ('visual_summary', 'ui_text', 'ocr_text', 'topic', 'open_tabs')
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


def init_db(db_path: str | Path) -> sqlite3.Connection:
    """Initialize the GhostTrace database schema and return an open connection."""
    conn = connect_db(db_path)
    conn.executescript(SCHEMA_SQL)
    _migrate_chunks_check_constraint(conn)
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
) -> list[dict[str, Any]]:
    """Run an FTS5 keyword search over ``chunks_fts`` joined with capture metadata."""
    cleaned_query = query.strip()
    if not cleaned_query:
        return []

    deleted_filter = "" if include_deleted else "AND cap.is_deleted = 0"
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
        WHERE chunks_fts MATCH ?
        {deleted_filter}
        ORDER BY rank ASC
        LIMIT ?
    """
    rows = conn.execute(sql, (cleaned_query, limit)).fetchall()
    return [dict(row) for row in rows]
