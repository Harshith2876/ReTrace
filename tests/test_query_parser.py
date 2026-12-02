"""Unit tests for QueryPlan compiler, SQL pre-filtering, fast path, FTS5 Porter migration, and UI highlighting."""

from __future__ import annotations

import sqlite3
from datetime import datetime
from pathlib import Path

from ghosttrace import cli
from ghosttrace.config import IndexingConfig, load_config
from ghosttrace.recall.hybrid_search import HybridSearcher
from ghosttrace.recall.query_parser import parse_query_plan
from ghosttrace.schemas import CaptureRecord
from ghosttrace.storage.db import ensure_fts5_porter_tokenizer, init_db, list_timeline_cursor
from ghosttrace.storage.indexer import CaptureIndexer, HashProjectionEmbedder
from ghosttrace.storage.session_tracker import SessionTracker
from ghosttrace.ui.hotkey_bar import SpotlightController, find_highlight_spans


def _add_capture(
    conn: sqlite3.Connection,
    tracker: SessionTracker,
    indexer: CaptureIndexer,
    *,
    capture_id: str,
    app_name: str,
    window_title: str,
    ts_ms: int,
    text: str,
    source_uri: str | None = None,
) -> None:
    sess = tracker.get_or_create_session(app_name, window_title, ts_ms, source_uri=source_uri)
    cap = CaptureRecord(
        capture_id=capture_id,
        session_id=sess.session_id,
        captured_at_ms=ts_ms,
        app_name=app_name,
        window_title=window_title,
        source_uri=source_uri,
        extraction_route="uia",
        session_topic_snap=sess.session_topic,
    )
    indexer.index_capture(cap, ocr_text=text, skip_duplicates=False)


def test_query_plan_time_app_domain_and_dismissal() -> None:
    now_dt = datetime(2026, 12, 2, 11, 45, 0)
    now_ms = int(now_dt.timestamp() * 1000)

    # 1. "all the shirts i browsed in the last 30 min"
    plan1 = parse_query_plan("all the shirts i browsed in the last 30 min", now_ms=now_ms)
    assert plan1.fts_query == "shirts"
    assert plan1.vector_query == "shirts"
    assert plan1.min_captured_at_ms == now_ms - 30 * 60_000
    assert plan1.max_captured_at_ms == now_ms
    assert plan1.time_label == "Last 30 min"
    assert plan1.browser_hint is True
    assert [(p.key, p.label) for p in plan1.active_pills] == [("time", "Last 30 min")]

    # 2. "shirts on myntra yesterday"
    plan2 = parse_query_plan("shirts on myntra yesterday", now_ms=now_ms)
    assert plan2.fts_query == "shirts"
    assert plan2.vector_query == "shirts"
    assert plan2.domain_filter == "myntra.com"
    assert plan2.source_label == "Myntra"
    assert plan2.time_label == "Yesterday"
    assert plan2.min_captured_at_ms == int(datetime(2026, 12, 1, 0, 0, 0).timestamp() * 1000)
    assert plan2.max_captured_at_ms == int(datetime(2026, 12, 2, 0, 0, 0).timestamp() * 1000) - 1
    assert [(p.key, p.label) for p in plan2.active_pills] == [
        ("time", "Yesterday"),
        ("domain", "Myntra"),
    ]

    # 3. "github repos from yesterday"
    plan3 = parse_query_plan("github repos from yesterday", now_ms=now_ms)
    assert plan3.domain_filter == "github.com"
    assert plan3.source_label == "GitHub"
    assert plan3.fts_query == "repos"
    assert plan3.vector_query == "repos"
    assert plan3.time_label == "Yesterday"

    # 4. Calendar & explicit date patterns + app hints
    p_45m = parse_query_plan("database lock error in vs code last 45m", now_ms=now_ms)
    assert p_45m.app_filter == "code.exe"
    assert p_45m.source_label == "VS Code"
    assert p_45m.min_captured_at_ms == now_ms - 45 * 60_000
    assert p_45m.time_label == "Last 45 min"
    assert p_45m.fts_query == "database lock error"
    assert p_45m.vector_query == "database lock error"

    p_nov30 = parse_query_plan("brown casual shirt on 30 nov", now_ms=now_ms)
    assert p_nov30.time_label == "Nov 30"
    assert p_nov30.min_captured_at_ms == int(datetime(2026, 11, 30, 0, 0, 0).timestamp() * 1000)
    assert p_nov30.max_captured_at_ms == int(datetime(2026, 12, 1, 0, 0, 0).timestamp() * 1000) - 1
    assert p_nov30.vector_query == "brown casual shirt"

    p_afternoon = parse_query_plan("errors this afternoon", now_ms=now_ms)
    assert p_afternoon.min_captured_at_ms == int(datetime(2026, 12, 2, 12, 0, 0).timestamp() * 1000)
    assert p_afternoon.max_captured_at_ms == int(datetime(2026, 12, 2, 17, 0, 0).timestamp() * 1000) - 1

    p_tonight = parse_query_plan("movies tonight", now_ms=now_ms)
    assert p_tonight.min_captured_at_ms == int(datetime(2026, 12, 2, 17, 0, 0).timestamp() * 1000)
    assert p_tonight.max_captured_at_ms == int(datetime(2026, 12, 3, 0, 0, 0).timestamp() * 1000) - 1

    p_night = parse_query_plan("spotify last night", now_ms=now_ms)
    assert p_night.app_filter == "spotify.exe"
    assert p_night.min_captured_at_ms == int(datetime(2026, 12, 1, 18, 0, 0).timestamp() * 1000)
    assert p_night.max_captured_at_ms == int(datetime(2026, 12, 2, 5, 0, 0).timestamp() * 1000)

    # 5. Dismissing "time" on "yesterday" treats "yesterday" as literal search text
    p_dismissed = parse_query_plan("yesterday", now_ms=now_ms, dismissed_filters={"time"})
    assert p_dismissed.min_captured_at_ms is None
    assert p_dismissed.max_captured_at_ms is None
    assert p_dismissed.time_label is None
    assert p_dismissed.fts_query == "yesterday"
    assert p_dismissed.vector_query == "yesterday"
    assert p_dismissed.active_pills == []


def test_sql_prefilter_excludes_nov30_and_pure_filter_fast_path_skips_embeddings(tmp_path: Path) -> None:
    class _SpyEmbedder(HashProjectionEmbedder):
        def __init__(self, dim: int = 64) -> None:
            super().__init__(dim=dim)
            self.embed_calls = 0

        def embed(self, texts):
            self.embed_calls += 1
            return super().embed(texts)

    now_dt = datetime(2026, 12, 2, 11, 45, 0)
    now_ms = int(now_dt.timestamp() * 1000)
    nov30_ms = int(datetime(2026, 11, 30, 15, 0, 0).timestamp() * 1000)
    yest_ms = int(datetime(2026, 12, 1, 14, 0, 0).timestamp() * 1000)
    recent_ms = now_ms - 10 * 60_000

    conn = init_db(tmp_path / "router.sqlite3")
    try:
        tracker = SessionTracker(conn)
        indexer = CaptureIndexer(conn, config=IndexingConfig(embedding_dim=64))

        _add_capture(
            conn,
            tracker,
            indexer,
            capture_id="cap_nov30_reviews",
            app_name="chrome.exe",
            window_title="Winter Shirts in Sale - Myntra",
            ts_ms=nov30_ms,
            text="Customer ratings in reviews: great fit in cotton",
            source_uri="https://www.myntra.com/shirts/old/nov30",
        )
        _add_capture(
            conn,
            tracker,
            indexer,
            capture_id="cap_yest_amazon",
            app_name="chrome.exe",
            window_title="Cotton Shirts - Amazon.in",
            ts_ms=yest_ms,
            text="Casual cotton shirts on Amazon",
            source_uri="https://www.amazon.in/dp/B001",
        )
        _add_capture(
            conn,
            tracker,
            indexer,
            capture_id="cap_yest_myntra",
            app_name="chrome.exe",
            window_title="Roadster Linen Shirt - Myntra",
            ts_ms=yest_ms + 60_000,
            text="Roadster Men Linen Shirts ₹799",
            source_uri="https://www.myntra.com/shirts/roadster/yest",
        )
        _add_capture(
            conn,
            tracker,
            indexer,
            capture_id="cap_recent_myntra",
            app_name="chrome.exe",
            window_title="Roadster Olive Shirt - Myntra",
            ts_ms=recent_ms,
            text="Roadster Men Olive Casual Shirt ₹575",
            source_uri="https://www.myntra.com/shirts/roadster/recent",
        )

        spy_embedder = _SpyEmbedder(dim=64)
        searcher = HybridSearcher(conn, embedder=spy_embedder)

        # 1. "all the shirts i browsed in the last 30 min" strictly excludes Nov 30 and yesterday
        hits_30m = searcher.search("all the shirts i browsed in the last 30 min", now_ms=now_ms)
        assert [h.capture.capture_id for h in hits_30m] == ["cap_recent_myntra"]

        # 2. "shirts on myntra yesterday" combines domain + yesterday + Porter-stemmed "shirt"
        hits_yest_myntra = searcher.search("shirts on myntra yesterday", now_ms=now_ms)
        assert [h.capture.capture_id for h in hits_yest_myntra] == ["cap_yest_myntra"]

        # 3. Pure-filter fast path: zero embedder calls
        spy_embedder.embed_calls = 0
        hits_browse_30m = searcher.search("what did i browse in the last 30 min", now_ms=now_ms)
        assert [h.capture.capture_id for h in hits_browse_30m] == ["cap_recent_myntra"]
        assert spy_embedder.embed_calls == 0

        hits_myntra_today = searcher.search("myntra today", now_ms=now_ms)
        assert [h.capture.capture_id for h in hits_myntra_today] == ["cap_recent_myntra"]
        assert spy_embedder.embed_calls == 0

        # Also verify SpotlightController fast path + dismissed_filters literal search
        ctrl = SpotlightController(searcher)
        st_fast = ctrl.start_paginated_query("what did i browse in the last 30 min", now_ms=now_ms)
        assert [e.capture_id for e in st_fast.entries] == ["cap_recent_myntra"]
        assert spy_embedder.embed_calls == 0

        # Verify list_timeline_cursor domain + time filtering directly
        tl_page = list_timeline_cursor(
            conn,
            domain_filter="myntra.com",
            min_captured_at_ms=int(datetime(2026, 12, 1, 0, 0, 0).timestamp() * 1000),
            max_captured_at_ms=int(datetime(2026, 12, 2, 0, 0, 0).timestamp() * 1000) - 1,
        )
        assert [c.capture_id for c in tl_page.items] == ["cap_yest_myntra"]
    finally:
        conn.close()


def test_fts5_porter_migration_preserves_rows_and_matches_inflections(tmp_path: Path) -> None:
    db_path = tmp_path / "legacy_no_porter.sqlite3"
    # Build a legacy SQLite DB WITHOUT porter tokenizer on chunks_fts
    raw_conn = sqlite3.connect(db_path)
    raw_conn.row_factory = sqlite3.Row
    try:
        raw_conn.executescript(
            """
            CREATE TABLE sessions (
                session_id TEXT PRIMARY KEY,
                app_name TEXT NOT NULL,
                window_title_start TEXT NOT NULL,
                started_at_ms INTEGER NOT NULL,
                ended_at_ms INTEGER,
                session_topic TEXT,
                updated_at_ms INTEGER NOT NULL
            );
            CREATE TABLE captures (
                capture_id TEXT PRIMARY KEY,
                session_id TEXT NOT NULL,
                captured_at_ms INTEGER NOT NULL,
                phash_hex TEXT,
                app_name TEXT NOT NULL,
                window_title TEXT NOT NULL,
                source_uri TEXT,
                source_locator TEXT,
                extraction_route TEXT NOT NULL,
                structured_json TEXT,
                session_topic_snap TEXT,
                prev_capture_id TEXT,
                next_capture_id TEXT,
                is_deleted INTEGER NOT NULL DEFAULT 0
            );
            CREATE TABLE chunks (
                chunk_id TEXT PRIMARY KEY,
                capture_id TEXT NOT NULL,
                session_id TEXT NOT NULL,
                chunk_type TEXT NOT NULL,
                chunk_index INTEGER NOT NULL DEFAULT 0,
                content_text TEXT NOT NULL,
                embedding BLOB,
                embedding_dim INTEGER,
                created_at_ms INTEGER NOT NULL
            );
            CREATE VIRTUAL TABLE chunks_fts USING fts5(
                chunk_id UNINDEXED,
                capture_id UNINDEXED,
                chunk_type UNINDEXED,
                content_text,
                content='chunks',
                content_rowid='rowid'
            );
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
            INSERT INTO sessions VALUES ('s1', 'chrome.exe', 'Myntra', 1000, NULL, 'Shopping', 1000);
            INSERT INTO captures VALUES (
                'c1', 's1', 2000, NULL, 'chrome.exe', 'Roadster Shirts - Myntra',
                'https://www.myntra.com/shirts/1', NULL, 'uia', NULL, 'Shopping', NULL, NULL, 0
            );
            INSERT INTO chunks VALUES (
                'k1', 'c1', 's1', 'ui_text', 0, 'Roadster Casual Shirts and crashed process', NULL, NULL, 2000
            );
            """
        )
        raw_conn.commit()
    finally:
        raw_conn.close()

    # init_db runs ensure_fts5_porter_tokenizer idempotently
    conn = init_db(db_path)
    try:
        fts_sql = conn.execute(
            "SELECT sql FROM sqlite_master WHERE type = 'table' AND name = 'chunks_fts'"
        ).fetchone()["sql"]
        assert "porter" in fts_sql.lower()

        # Idempotent second call returns False (already migrated)
        assert ensure_fts5_porter_tokenizer(conn) is False

        # Existing rows preserved
        assert conn.execute("SELECT COUNT(*) FROM sessions").fetchone()[0] == 1
        assert conn.execute("SELECT COUNT(*) FROM captures").fetchone()[0] == 1
        assert conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0] == 1

        # Porter stemming matches "shirt" -> "Shirts" and "crash" -> "crashed"
        shirt_rows = conn.execute(
            "SELECT chunk_id FROM chunks_fts WHERE chunks_fts MATCH 'shirt'"
        ).fetchall()
        assert [r["chunk_id"] for r in shirt_rows] == ["k1"]

        crash_rows = conn.execute(
            "SELECT chunk_id FROM chunks_fts WHERE chunks_fts MATCH 'crash'"
        ).fetchall()
        assert [r["chunk_id"] for r in crash_rows] == ["k1"]
    finally:
        conn.close()


def test_word_boundary_highlighting_and_cli_filter_summary(tmp_path: Path, capsys) -> None:
    text = "RATINGS 4.3 | fading resistant | Roadster Olive Shirt & Linen Shirts"
    spans = find_highlight_spans(text, "all the shirts i browsed in the last 30 min")
    matched_substrings = [text[s:e] for s, e in spans]
    assert matched_substrings == ["Shirt", "Shirts"]
    assert all("RATINGS" not in m and "fading" not in m and "in" != m.lower() for m in matched_substrings)

    # Verify CLI prints concise 1-line filter summary
    db_path = tmp_path / "cli_filters.sqlite3"
    conn = init_db(db_path)
    try:
        tracker = SessionTracker(conn)
        indexer = CaptureIndexer(conn, config=IndexingConfig(embedding_dim=64))
        now_ms = int(datetime.now().timestamp() * 1000)
        _add_capture(
            conn,
            tracker,
            indexer,
            capture_id="cli_shirt_1",
            app_name="chrome.exe",
            window_title="Roadster Shirt - Myntra",
            ts_ms=now_ms - 5 * 60_000,
            text="Roadster Men Olive Casual Shirt ₹575",
            source_uri="https://www.myntra.com/shirts/roadster/123",
        )
    finally:
        conn.close()

    cfg = load_config(db_path_override=db_path)
    rc = cli.main(["--db", str(db_path), "search", "shirts on myntra in the last 30 min"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "Filters: Last 30 min" in out
    assert "Myntra" in out


def test_ago_and_month_week_query_plan_and_exclusion(tmp_path: Path) -> None:
    now_dt = datetime(2026, 12, 2, 12, 0, 0)
    now_ms = int(now_dt.timestamp() * 1000)

    # 1. "shirts 2 days ago" on Dec 2 -> Nov 30 00:00:00 - 23:59:59.999
    p_2d = parse_query_plan("shirts 2 days ago", now_ms=now_ms)
    assert p_2d.fts_query == "shirts"
    assert p_2d.vector_query == "shirts"
    assert p_2d.time_label == "2 days ago"
    assert p_2d.min_captured_at_ms == int(datetime(2026, 11, 30, 0, 0, 0).timestamp() * 1000)
    assert p_2d.max_captured_at_ms == int(datetime(2026, 12, 1, 0, 0, 0).timestamp() * 1000) - 1
    assert [(p.key, p.label) for p in p_2d.active_pills] == [("time", "2 days ago")]

    # 2. "shirts last month" on Dec 2 -> Nov 1 00:00:00 - Nov 30 23:59:59.999
    p_lm = parse_query_plan("shirts last month", now_ms=now_ms)
    assert p_lm.fts_query == "shirts"
    assert p_lm.vector_query == "shirts"
    assert p_lm.time_label == "Last month"
    assert p_lm.min_captured_at_ms == int(datetime(2026, 11, 1, 0, 0, 0).timestamp() * 1000)
    assert p_lm.max_captured_at_ms == int(datetime(2026, 12, 1, 0, 0, 0).timestamp() * 1000) - 1
    assert [(p.key, p.label) for p in p_lm.active_pills] == [("time", "Last month")]

    # 3. "2 hours ago", "1 week ago", "this month", "last week", "this week"
    p_2h = parse_query_plan("shirts 2 hours ago", now_ms=now_ms)
    assert p_2h.fts_query == "shirts"
    assert p_2h.time_label == "2 hours ago"
    assert p_2h.min_captured_at_ms == now_ms - 2 * 3_600_000 - 30 * 60_000
    assert p_2h.max_captured_at_ms == now_ms - 2 * 3_600_000 + 30 * 60_000

    p_1w = parse_query_plan("notes 1 week ago", now_ms=now_ms)
    assert p_1w.fts_query == "notes"
    assert p_1w.time_label == "1 week ago"
    # Dec 2, 2026 is Wednesday -> this week Monday is Nov 30 -> 1 week ago is Nov 23..Nov 29
    assert p_1w.min_captured_at_ms == int(datetime(2026, 11, 23, 0, 0, 0).timestamp() * 1000)
    assert p_1w.max_captured_at_ms == int(datetime(2026, 11, 30, 0, 0, 0).timestamp() * 1000) - 1

    p_lw = parse_query_plan("notes last week", now_ms=now_ms)
    assert p_lw.time_label == "Last week"
    assert p_lw.min_captured_at_ms == p_1w.min_captured_at_ms
    assert p_lw.max_captured_at_ms == p_1w.max_captured_at_ms

    p_tw = parse_query_plan("notes this week", now_ms=now_ms)
    assert p_tw.time_label == "This week"
    assert p_tw.min_captured_at_ms == int(datetime(2026, 11, 30, 0, 0, 0).timestamp() * 1000)
    assert p_tw.max_captured_at_ms == now_ms

    p_tm = parse_query_plan("notes this month", now_ms=now_ms)
    assert p_tm.time_label == "This month"
    assert p_tm.min_captured_at_ms == int(datetime(2026, 12, 1, 0, 0, 0).timestamp() * 1000)
    assert p_tm.max_captured_at_ms == now_ms

    # 4. HybridSearcher strictly excludes Dec 2 captures for "shirts 2 days ago" & "shirts last month"
    conn = init_db(tmp_path / "ago_month.sqlite3")
    try:
        tracker = SessionTracker(conn)
        indexer = CaptureIndexer(conn, config=IndexingConfig(embedding_dim=64))

        _add_capture(
            conn,
            tracker,
            indexer,
            capture_id="cap_nov10",
            app_name="chrome.exe",
            window_title="Winter Shirts - Myntra",
            ts_ms=int(datetime(2026, 11, 10, 15, 0, 0).timestamp() * 1000),
            text="Blue cotton shirts on Myntra",
            source_uri="https://www.myntra.com/shirts/1",
        )
        _add_capture(
            conn,
            tracker,
            indexer,
            capture_id="cap_nov30",
            app_name="chrome.exe",
            window_title="Olive Shirts - Myntra",
            ts_ms=int(datetime(2026, 11, 30, 18, 0, 0).timestamp() * 1000),
            text="Olive casual shirts on Myntra",
            source_uri="https://www.myntra.com/shirts/2",
        )
        _add_capture(
            conn,
            tracker,
            indexer,
            capture_id="cap_dec02",
            app_name="chrome.exe",
            window_title="Today Shirts - Myntra",
            ts_ms=now_ms - 10 * 60_000,
            text="New Dec 2 shirts on Myntra",
            source_uri="https://www.myntra.com/shirts/3",
        )

        searcher = HybridSearcher(conn, embedder=indexer.embedder)
        hits_2d = searcher.search("shirts 2 days ago", now_ms=now_ms)
        assert [h.capture.capture_id for h in hits_2d] == ["cap_nov30"]

        hits_lm = searcher.search("shirts last month", now_ms=now_ms)
        ids_lm = {h.capture.capture_id for h in hits_lm}
        assert ids_lm == {"cap_nov10", "cap_nov30"}
        assert "cap_dec02" not in ids_lm
    finally:
        conn.close()
