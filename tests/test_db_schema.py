"""Unit tests for GhostTrace SQLite schema, transactions, and FTS5 triggers."""

from __future__ import annotations

import sqlite3
import struct

import pytest

from ghosttrace.schemas import CaptureRecord, ChunkRecord, Session
from ghosttrace.storage.db import (
    create_session,
    get_session,
    init_db,
    insert_capture_with_chunks,
    search_chunks_fts,
    update_session,
    upsert_session,
)


def _make_session(session_id: str = "sess-1") -> Session:
    return Session(
        session_id=session_id,
        app_name="Code.exe",
        window_title_start="db.py - Visual Studio Code",
        started_at_ms=1_700_000_000_000,
        session_topic="SQLite schema design",
        updated_at_ms=1_700_000_000_000,
    )


def test_init_db_pragmas_tables_and_triggers(tmp_path) -> None:
    db_file = tmp_path / "ghosttrace_test.sqlite3"
    conn = init_db(db_file)
    try:
        journal_mode = conn.execute("PRAGMA journal_mode;").fetchone()[0]
        foreign_keys = conn.execute("PRAGMA foreign_keys;").fetchone()[0]
        assert journal_mode.lower() == "wal"
        assert foreign_keys == 1

        objects = {
            row["name"]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type IN ('table', 'trigger')"
            ).fetchall()
        }
        assert {"sessions", "captures", "chunks", "chunks_fts"}.issubset(objects)
        assert {"chunks_ai", "chunks_ad", "chunks_au"}.issubset(objects)
    finally:
        conn.close()


def test_session_crud_and_upsert(tmp_path) -> None:
    conn = init_db(tmp_path / "sessions.sqlite3")
    try:
        sess = _make_session()
        create_session(conn, sess)

        fetched = get_session(conn, "sess-1")
        assert fetched is not None
        assert fetched.app_name == "Code.exe"
        assert fetched.ended_at_ms is None

        updated = update_session(
            conn,
            "sess-1",
            ended_at_ms=1_700_000_060_000,
            session_topic="FTS5 triggers",
            updated_at_ms=1_700_000_060_000,
        )
        assert updated is True

        fetched_after = get_session(conn, "sess-1")
        assert fetched_after is not None
        assert fetched_after.ended_at_ms == 1_700_000_060_000
        assert fetched_after.session_topic == "FTS5 triggers"

        upsert_session(
            conn,
            Session(
                session_id="sess-1",
                app_name="Code.exe",
                window_title_start="ignored on conflict",
                started_at_ms=1_700_000_000_000,
                session_topic="Updated via upsert",
                updated_at_ms=1_700_000_120_000,
            ),
        )
        fetched_upsert = get_session(conn, "sess-1")
        assert fetched_upsert is not None
        assert fetched_upsert.session_topic == "Updated via upsert"
        assert fetched_upsert.ended_at_ms == 1_700_000_060_000
    finally:
        conn.close()


def test_insert_capture_with_chunks_links_chain_and_stores_blob(tmp_path) -> None:
    conn = init_db(tmp_path / "captures.sqlite3")
    try:
        create_session(conn, _make_session())
        emb_bytes = struct.pack("4f", 0.1, 0.2, 0.3, 0.4)

        cap1 = CaptureRecord(
            capture_id="cap-1",
            session_id="sess-1",
            captured_at_ms=1_700_000_001_000,
            phash_hex="abcdef0123456789",
            app_name="Code.exe",
            window_title="db.py",
            extraction_route="uia+vlm",
            session_topic_snap="SQLite schema",
        )
        chunks1 = [
            ChunkRecord(
                chunk_id="chk-1",
                capture_id="cap-1",
                session_id="sess-1",
                chunk_type="visual_summary",
                chunk_index=0,
                content_text="Editing SQLite WAL configuration in db.py",
                embedding=emb_bytes,
                embedding_dim=4,
                created_at_ms=1_700_000_001_000,
            ),
            ChunkRecord(
                chunk_id="chk-2",
                capture_id="cap-1",
                session_id="sess-1",
                chunk_type="ui_text",
                chunk_index=1,
                content_text="PRAGMA journal_mode = WAL",
                created_at_ms=1_700_000_001_000,
            ),
        ]
        insert_capture_with_chunks(conn, cap1, chunks1)

        cap2 = CaptureRecord(
            capture_id="cap-2",
            session_id="sess-1",
            prev_capture_id="cap-1",
            captured_at_ms=1_700_000_005_000,
            app_name="Code.exe",
            window_title="privacy_gate.py",
            extraction_route="uia",
        )
        insert_capture_with_chunks(conn, cap2, [])

        row1 = conn.execute(
            "SELECT next_capture_id FROM captures WHERE capture_id = 'cap-1'"
        ).fetchone()
        assert row1["next_capture_id"] == "cap-2"

        blob_row = conn.execute(
            "SELECT embedding, embedding_dim FROM chunks WHERE chunk_id = 'chk-1'"
        ).fetchone()
        assert blob_row["embedding"] == emb_bytes
        assert blob_row["embedding_dim"] == 4
    finally:
        conn.close()


def test_insert_capture_with_chunks_is_atomic_on_error(tmp_path) -> None:
    conn = init_db(tmp_path / "atomic.sqlite3")
    try:
        create_session(conn, _make_session())
        cap = CaptureRecord(
            capture_id="cap-bad",
            session_id="sess-1",
            captured_at_ms=1_700_000_001_000,
            app_name="Code.exe",
            window_title="db.py",
            extraction_route="uia",
        )
        duplicate_chunks = [
            ChunkRecord(
                chunk_id="chk-dup",
                capture_id="cap-bad",
                session_id="sess-1",
                chunk_type="ocr_text",
                chunk_index=0,
                content_text="First chunk",
                created_at_ms=1_700_000_001_000,
            ),
            ChunkRecord(
                chunk_id="chk-dup",
                capture_id="cap-bad",
                session_id="sess-1",
                chunk_type="ocr_text",
                chunk_index=1,
                content_text="Duplicate primary key fails",
                created_at_ms=1_700_000_001_000,
            ),
        ]

        with pytest.raises(sqlite3.IntegrityError):
            insert_capture_with_chunks(conn, cap, duplicate_chunks)

        cap_count = conn.execute("SELECT COUNT(*) FROM captures").fetchone()[0]
        chk_count = conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
        assert cap_count == 0
        assert chk_count == 0
    finally:
        conn.close()


def test_fts5_triggers_sync_insert_update_delete_and_soft_delete(tmp_path) -> None:
    conn = init_db(tmp_path / "fts.sqlite3")
    try:
        create_session(conn, _make_session())
        cap = CaptureRecord(
            capture_id="cap-fts",
            session_id="sess-1",
            captured_at_ms=1_700_000_010_000,
            app_name="chrome.exe",
            window_title="SQLite FTS5 Docs",
            source_uri="https://sqlite.org/fts5.html",
            extraction_route="vlm",
        )
        chunk = ChunkRecord(
            chunk_id="chk-fts-1",
            capture_id="cap-fts",
            session_id="sess-1",
            chunk_type="visual_summary",
            chunk_index=0,
            content_text="Reading about external content tables in FTS5",
            created_at_ms=1_700_000_010_000,
        )
        insert_capture_with_chunks(conn, cap, [chunk])

        hits = search_chunks_fts(conn, "external")
        assert len(hits) == 1
        assert hits[0]["chunk_id"] == "chk-fts-1"
        assert hits[0]["source_uri"] == "https://sqlite.org/fts5.html"

        # AFTER UPDATE trigger should remove old token and index new token
        with conn:
            conn.execute(
                "UPDATE chunks SET content_text = ? WHERE chunk_id = ?",
                ("Benchmarking trigram tokenizer performance", "chk-fts-1"),
            )

        assert search_chunks_fts(conn, "external") == []
        updated_hits = search_chunks_fts(conn, "trigram")
        assert len(updated_hits) == 1
        assert updated_hits[0]["chunk_id"] == "chk-fts-1"

        # Soft-deleted capture should be excluded unless include_deleted=True
        with conn:
            conn.execute(
                "UPDATE captures SET is_deleted = 1 WHERE capture_id = 'cap-fts'"
            )
        assert search_chunks_fts(conn, "trigram") == []
        assert len(search_chunks_fts(conn, "trigram", include_deleted=True)) == 1

        # AFTER DELETE trigger should remove entry from chunks_fts
        with conn:
            conn.execute("DELETE FROM chunks WHERE chunk_id = 'chk-fts-1'")
        assert search_chunks_fts(conn, "trigram", include_deleted=True) == []
    finally:
        conn.close()
