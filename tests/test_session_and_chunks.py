"""Unit tests for session tracking, rolling topics, chunking, and deduplication."""

from __future__ import annotations

from ghosttrace.config import IndexingConfig, SessionConfig
from ghosttrace.schemas import CaptureRecord
from ghosttrace.storage.db import get_session, init_db
from ghosttrace.storage.indexer import CaptureIndexer, unpack_embedding
from ghosttrace.storage.session_tracker import SessionTracker


def test_session_continuity_and_timeout_rollover(tmp_path) -> None:
    conn = init_db(tmp_path / "sess_rollover.sqlite3")
    try:
        tracker = SessionTracker(
            conn,
            config=SessionConfig(inactivity_timeout_ms=5_000, max_topic_length=120),
        )
        t0 = 1_700_000_000_000

        s1 = tracker.get_or_create_session(
            "Code.exe", "auth.py - VS Code", t0, topic_hint="Auth refactor"
        )
        s2 = tracker.get_or_create_session(
            "Code.exe", "tokens.py - VS Code", t0 + 3_000, topic_hint=None
        )
        assert s2.session_id == s1.session_id
        assert s2.updated_at_ms == t0 + 3_000
        # Rolling topic inherited when topic_hint is None
        assert s2.session_topic == "Auth refactor"

        # Beyond 5_000ms inactivity timeout -> closes s1 and starts s3
        s3 = tracker.get_or_create_session(
            "Code.exe", "db.py - VS Code", t0 + 10_000, topic_hint="SQLite migration"
        )
        assert s3.session_id != s1.session_id
        closed_s1 = get_session(conn, s1.session_id)
        assert closed_s1 is not None
        assert closed_s1.ended_at_ms == t0 + 3_000
    finally:
        conn.close()


def test_session_rollover_on_app_switch_and_rolling_topic_merge(tmp_path) -> None:
    conn = init_db(tmp_path / "sess_app.sqlite3")
    try:
        tracker = SessionTracker(conn)
        t0 = 1_700_000_000_000

        s1 = tracker.get_or_create_session(
            "Code.exe", "main.py", t0, topic_hint="GhostTrace indexing"
        )
        s1_cont = tracker.get_or_create_session(
            "Code.exe", "db.py", t0 + 1_000, topic_hint="FTS5 triggers"
        )
        assert s1_cont.session_id == s1.session_id
        assert s1_cont.session_topic == "GhostTrace indexing | FTS5 triggers"

        # Switching app closes s1 and starts s2
        s2 = tracker.get_or_create_session(
            "chrome.exe", "SQLite Docs", t0 + 2_000, topic_hint="WAL mode"
        )
        assert s2.session_id != s1.session_id
        closed_s1 = get_session(conn, s1.session_id)
        assert closed_s1 is not None
        assert closed_s1.ended_at_ms == t0 + 1_000
    finally:
        conn.close()


def test_parent_child_chunking_and_capture_linking(tmp_path) -> None:
    conn = init_db(tmp_path / "indexer_link.sqlite3")
    try:
        tracker = SessionTracker(conn)
        indexer = CaptureIndexer(
            conn,
            config=IndexingConfig(embedding_dim=64, chunk_max_chars=500),
        )
        t0 = 1_700_000_000_000
        sess = tracker.get_or_create_session(
            "Code.exe", "indexer.py", t0, topic_hint="Vector indexing"
        )

        cap1 = CaptureRecord(
            capture_id="cap_1",
            session_id=sess.session_id,
            captured_at_ms=t0,
            phash_hex="0000000000000000",
            app_name="Code.exe",
            window_title="indexer.py",
            source_uri="file:///d:/traceback/src/ghosttrace/storage/indexer.py",
            extraction_route="uia+vlm",
            session_topic_snap=sess.session_topic,
        )
        res1 = indexer.index_capture(
            cap1,
            visual_summary="Writing CaptureIndexer class",
            ui_text="def index_capture",
            ocr_text="embedding_dim = 64",
        )
        assert res1.indexed is True
        assert res1.chunk_count == 4

        cap2 = CaptureRecord(
            capture_id="cap_2",
            session_id=sess.session_id,
            captured_at_ms=t0 + 4_000,
            phash_hex="ffffffffffffffff",
            app_name="Code.exe",
            window_title="hybrid_search.py",
            extraction_route="uia+vlm",
            session_topic_snap=sess.session_topic,
        )
        res2 = indexer.index_capture(
            cap2,
            visual_summary="Implementing RRF hybrid search",
        )
        assert res2.indexed is True
        assert res2.chunk_count == 2  # visual_summary + topic

        row1 = conn.execute(
            "SELECT next_capture_id FROM captures WHERE capture_id = 'cap_1'"
        ).fetchone()
        row2 = conn.execute(
            "SELECT prev_capture_id FROM captures WHERE capture_id = 'cap_2'"
        ).fetchone()
        assert row1["next_capture_id"] == "cap_2"
        assert row2["prev_capture_id"] == "cap_1"

        chunk_row = conn.execute(
            "SELECT embedding, embedding_dim FROM chunks WHERE capture_id = 'cap_1' LIMIT 1"
        ).fetchone()
        assert chunk_row["embedding_dim"] == 64
        assert len(unpack_embedding(chunk_row["embedding"])) == 64
    finally:
        conn.close()


def test_phash_and_semantic_duplicate_suppression(tmp_path) -> None:
    conn = init_db(tmp_path / "dedup.sqlite3")
    try:
        tracker = SessionTracker(conn)
        indexer = CaptureIndexer(
            conn,
            config=IndexingConfig(
                embedding_dim=64,
                dedup_phash_max_distance=4,
                dedup_cosine_threshold=0.96,
            ),
        )
        t0 = 1_700_000_000_000
        sess = tracker.get_or_create_session("chrome.exe", "Docs", t0)

        cap1 = CaptureRecord(
            capture_id="cap_a",
            session_id=sess.session_id,
            captured_at_ms=t0,
            phash_hex="0f0f0f0f0f0f0f0f",
            app_name="chrome.exe",
            window_title="Docs",
            extraction_route="vlm",
        )
        assert indexer.index_capture(cap1, visual_summary="Reading API docs").indexed is True

        # 1-bit pHash difference -> skipped as pHash near-duplicate
        cap2 = CaptureRecord(
            capture_id="cap_b",
            session_id=sess.session_id,
            captured_at_ms=t0 + 1_000,
            phash_hex="0f0f0f0f0f0f0f0e",
            app_name="chrome.exe",
            window_title="Docs",
            extraction_route="vlm",
        )
        res_phash = indexer.index_capture(cap2, visual_summary="Reading API docs")
        assert res_phash.indexed is False
        assert res_phash.skipped_reason is not None
        assert "pHash" in res_phash.skipped_reason

        # No pHash, identical text on same window title -> skipped as semantic near-duplicate
        cap3 = CaptureRecord(
            capture_id="cap_c",
            session_id=sess.session_id,
            captured_at_ms=t0 + 2_000,
            phash_hex=None,
            app_name="chrome.exe",
            window_title="Docs",
            extraction_route="uia",
        )
        res_sem = indexer.index_capture(cap3, visual_summary="Reading API docs")
        assert res_sem.indexed is False
        assert res_sem.skipped_reason is not None
        assert "Semantic" in res_sem.skipped_reason
    finally:
        conn.close()


def test_browser_sessions_isolated_by_domain_and_open_tabs_chunk(tmp_path) -> None:
    conn = init_db(tmp_path / "browser_domains.sqlite3")
    try:
        tracker = SessionTracker(conn)
        indexer = CaptureIndexer(conn, config=IndexingConfig(embedding_dim=64))
        t0 = 1_700_000_000_000

        # Capture 1: Myntra inside chrome.exe
        s_myntra = tracker.get_or_create_session(
            "chrome.exe",
            "Roadster Shirt - Google Chrome",
            t0,
            topic_hint="Roadster Shirt - Google Chrome",
            source_uri="https://www.myntra.com/shirts/roadster/123",
        )
        assert s_myntra.session_topic == "Roadster Shirt"

        # Capture 2: Same browser (chrome.exe) but switching to GitHub within 5s -> NEW session!
        s_github = tracker.get_or_create_session(
            "chrome.exe",
            "Harshith2876/Traceback - Google Chrome",
            t0 + 5_000,
            topic_hint="Harshith2876/Traceback - Google Chrome",
            source_uri="https://github.com/Harshith2876/Traceback",
        )
        assert s_github.session_id != s_myntra.session_id
        assert s_github.session_topic == "Harshith2876/Traceback"
        assert "Myntra" not in (s_github.session_topic or "")
        assert "Roadster" not in (s_github.session_topic or "")

        closed_myntra = get_session(conn, s_myntra.session_id)
        assert closed_myntra is not None
        assert closed_myntra.ended_at_ms == t0

        # open_tabs are indexed as separate 'open_tabs' chunks
        cap_gh = CaptureRecord(
            capture_id="cap_gh_1",
            session_id=s_github.session_id,
            captured_at_ms=t0 + 5_000,
            app_name="chrome.exe",
            window_title="Harshith2876/Traceback - Google Chrome",
            source_uri="https://github.com/Harshith2876/Traceback",
            extraction_route="uia",
            session_topic_snap=s_github.session_topic,
        )
        res = indexer.index_capture(
            cap_gh,
            ui_text="GhostTrace zero-disk desktop memory",
            open_tabs=["Roadster Shirt", "Gemini Chat"],
            skip_duplicates=False,
        )
        assert res.indexed is True
        chunk_types = [
            row["chunk_type"]
            for row in conn.execute(
                "SELECT chunk_type FROM chunks WHERE capture_id = 'cap_gh_1'"
            ).fetchall()
        ]
        assert "ui_text" in chunk_types
        assert "open_tabs" in chunk_types
    finally:
        conn.close()
