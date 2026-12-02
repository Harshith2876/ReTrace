"""Unit tests for QueryPlan compiler, SQL pre-filtering, fast path, FTS5 Porter migration, and UI highlighting."""

from __future__ import annotations

import sqlite3
from datetime import datetime
from pathlib import Path

import pytest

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


# Reference local time: Wednesday, 2026-12-02 13:30:00
_STRESS_NOW_DT = datetime(2026, 12, 2, 13, 30, 0)
_STRESS_NOW_MS = int(_STRESS_NOW_DT.timestamp() * 1000)

_STRESS_MATRIX: list[tuple[str, str, str | None, str | None, str]] = [
    # Immediate / recency pure-filter queries (16)
    ("what did i do just now", "", "Just now", None, "relevance"),
    ("right now", "", "Just now", None, "relevance"),
    ("a moment ago", "", "Just now", None, "relevance"),
    ("moments ago", "", "Just now", None, "relevance"),
    ("a sec ago", "", "Just now", None, "relevance"),
    ("just a second ago", "", "Just now", None, "relevance"),
    ("what was i working on recently", "", "Recently", None, "relevance"),
    ("a bit ago", "", "Recently", None, "relevance"),
    ("a while ago", "", "Recently", None, "relevance"),
    ("some time ago", "", "Recently", None, "relevance"),
    ("some time back", "", "Recently", None, "relevance"),
    ("few mins back", "", "Recently", None, "relevance"),
    ("show me everything from earlier", "", "Earlier today", None, "relevance"),
    ("what did i open earlier today", "", "Earlier today", None, "relevance"),
    ("so far today", "", "Earlier today", None, "relevance"),
    ("till now", "", "Earlier today", None, "relevance"),
    # Contractions & stopword stripping (8)
    ("what's on my screen recently", "", "Recently", None, "relevance"),
    ("what didn't i finish yesterday", "finish", "Yesterday", None, "relevance"),
    ("show what i've opened today", "", "Today", None, "relevance"),
    ("don't show old things from just now", "old", "Just now", None, "relevance"),
    ("where's that python bug i'm debugging", "python bug debugging", None, None, "relevance"),
    ("that's the shirt i saw on myntra", "shirt", None, "myntra.com", "relevance"),
    ("what wasn't working in vs code today", "", "Today", "code.exe", "relevance"),
    ("i've been reading about sqlite", "sqlite", None, None, "relevance"),
    # Number words & fuzzy quantifiers + ago/back (10)
    ("shirts five mins ago", "shirts", "5 mins ago", None, "relevance"),
    ("shirts 5 mins back", "shirts", "5 mins ago", None, "relevance"),
    ("shirts two days back", "shirts", "2 days ago", None, "relevance"),
    ("shirts half an hour ago", "shirts", "30 mins ago", None, "relevance"),
    ("shirts a couple of hours ago", "shirts", "2 hours ago", None, "relevance"),
    ("shirts a few mins back", "shirts", "3 mins ago", None, "relevance"),
    ("shirts several hours ago", "shirts", "5 hours ago", None, "relevance"),
    ("shirts twenty five minutes ago", "shirts", "25 mins ago", None, "relevance"),
    ("notes one week ago", "notes", "1 week ago", None, "relevance"),
    ("notes ten minutes back", "notes", "10 mins ago", None, "relevance"),
    # Relative windows, calendar periods, weekdays, dates, clock times (20)
    ("all the shirts i browsed in the last 30 min", "shirts", "Last 30 min", None, "relevance"),
    ("shirts last 45m", "shirts", "Last 45 min", None, "relevance"),
    ("errors past 2 hours", "errors", "Last 2 hrs", None, "relevance"),
    ("commits last 3 days", "commits", "Last 3 days", None, "relevance"),
    ("shirts day before yesterday", "shirts", "Day before yesterday", None, "relevance"),
    ("notes this week", "notes", "This week", None, "relevance"),
    ("notes last week", "notes", "Last week", None, "relevance"),
    ("movies this weekend", "movies", "This weekend", None, "relevance"),
    ("movies last weekend", "movies", "Last weekend", None, "relevance"),
    ("invoices this month", "invoices", "This month", None, "relevance"),
    ("invoices last month", "invoices", "Last month", None, "relevance"),
    ("notes on monday", "notes", "Monday", None, "relevance"),
    ("notes last friday", "notes", "Friday", None, "relevance"),
    ("notes this tuesday", "notes", "Tuesday", None, "relevance"),
    ("invoices in november", "invoices", "November", None, "relevance"),
    ("shirts nov 30th", "shirts", "Nov 30", None, "relevance"),
    ("shirts 30/11", "shirts", "Nov 30", None, "relevance"),
    ("shirts 2026-11-30", "shirts", "Nov 30", None, "relevance"),
    ("what was i checking at 11 am", "", "Around 11 AM", None, "relevance"),
    ("python docs around 7:30 pm", "python docs", "Around 7:30 PM", None, "relevance"),
    # More clock times & recency sorting (8)
    ("bugs since 10 am", "bugs", "Since 10 AM", None, "relevance"),
    ("emails before noon", "emails", "Before noon", None, "relevance"),
    ("chats after 2 pm", "chats", "Since 2 PM", None, "relevance"),
    ("latest shirt", "shirt", None, None, "recency"),
    ("last whatsapp message", "message", None, "whatsapp.root.exe", "recency"),
    ("most recent amazon tab", "", None, "amazon.", "recency"),
    ("newest python traceback", "python traceback", None, None, "recency"),
    ("what did i browse today", "", "Today", None, "relevance"),
]


@pytest.mark.parametrize(
    ("raw_query", "expected_fts", "expected_time_label", "expected_source", "expected_sort"),
    _STRESS_MATRIX,
)
def test_60_plus_natural_language_query_stress_matrix(
    raw_query: str,
    expected_fts: str,
    expected_time_label: str | None,
    expected_source: str | None,
    expected_sort: str,
) -> None:
    assert len(_STRESS_MATRIX) >= 60
    plan = parse_query_plan(raw_query, now_ms=_STRESS_NOW_MS)
    assert plan.fts_query == expected_fts
    assert plan.time_label == expected_time_label
    assert (plan.domain_filter or plan.app_filter) == expected_source
    assert plan.sort_by == expected_sort

    # Verify stopwords never leak into pure-filter queries
    if expected_fts == "":
        assert plan.vector_query == ""
        for leaked in ("do", "now", "did", "working", "thing", "stuff", "screen", "s", "t"):
            assert leaked not in plan.fts_query.split()


def test_dynamic_db_source_discovery_and_recency_sorting(tmp_path: Path) -> None:
    from ghosttrace.storage.db import get_known_sources

    now_ms = int(datetime(2026, 12, 2, 13, 30, 0).timestamp() * 1000)
    yest_ms = int(datetime(2026, 12, 1, 16, 0, 0).timestamp() * 1000)

    conn = init_db(tmp_path / "dynamic_sources.sqlite3")
    try:
        tracker = SessionTracker(conn)
        indexer = CaptureIndexer(conn, config=IndexingConfig(embedding_dim=64))

        _add_capture(
            conn,
            tracker,
            indexer,
            capture_id="cap_amz_1",
            app_name="chrome.exe",
            window_title="Levi's Blue Jeans - Amazon.in",
            ts_ms=now_ms - 30 * 60_000,
            text="Levi's Men Slim Fit Jeans ₹1999",
            source_uri="https://www.amazon.in/dp/B001",
        )
        _add_capture(
            conn,
            tracker,
            indexer,
            capture_id="cap_amz_2",
            app_name="chrome.exe",
            window_title="Wrangler Black Jeans - Amazon.in",
            ts_ms=now_ms - 5 * 60_000,
            text="Wrangler Black Denim Jeans ₹1499",
            source_uri="https://www.amazon.in/dp/B002",
        )
        _add_capture(
            conn,
            tracker,
            indexer,
            capture_id="cap_gemini",
            app_name="chrome.exe",
            window_title="Gemini - Architecture Notes",
            ts_ms=yest_ms,
            text="Gemini discussion about SQLite WAL",
            source_uri="https://gemini.google.com/app/123",
        )
        _add_capture(
            conn,
            tracker,
            indexer,
            capture_id="cap_reddit",
            app_name="chrome.exe",
            window_title="r/Python - FastEmbed tips",
            ts_ms=now_ms - 40 * 60_000,
            text="Python FastEmbed tips on Reddit",
            source_uri="https://www.reddit.com/r/Python/comments/abc",
        )
        _add_capture(
            conn,
            tracker,
            indexer,
            capture_id="cap_ag",
            app_name="antigravity.exe",
            window_title="traceback - Antigravity",
            ts_ms=now_ms - 2 * 60_000,
            text="Editing query_parser.py in Antigravity",
            source_uri="app://antigravity.exe",
        )
        _add_capture(
            conn,
            tracker,
            indexer,
            capture_id="cap_shirt_old",
            app_name="chrome.exe",
            window_title="Shirt 1 - Myntra",
            ts_ms=yest_ms,
            text="Shirt shirt shirt cotton shirt",
            source_uri="https://www.myntra.com/shirts/1",
        )
        _add_capture(
            conn,
            tracker,
            indexer,
            capture_id="cap_shirt_new",
            app_name="chrome.exe",
            window_title="Shirt 2 - Myntra",
            ts_ms=now_ms - 60_000,
            text="Linen shirt",
            source_uri="https://www.myntra.com/shirts/2",
        )
        _add_capture(
            conn,
            tracker,
            indexer,
            capture_id="cap_wa_old",
            app_name="whatsapp.root.exe",
            window_title="Shilpa - WhatsApp",
            ts_ms=yest_ms,
            text="Earlier message from Shilpa",
            source_uri=None,
        )
        _add_capture(
            conn,
            tracker,
            indexer,
            capture_id="cap_wa_new",
            app_name="whatsapp.root.exe",
            window_title="Arjun - WhatsApp",
            ts_ms=now_ms - 90_000,
            text="Latest message from Arjun",
            source_uri=None,
        )

        known_apps, known_domains = get_known_sources(conn)
        assert known_apps["antigravity"] == "antigravity.exe"
        assert known_domains["amazon"] == "amazon.in"
        assert known_domains["gemini"] == "gemini.google.com"
        assert known_domains["reddit"] == "reddit.com"

        searcher = HybridSearcher(conn, embedder=indexer.embedder)

        # Dynamic domain discovery
        res_amz = searcher.search_with_metadata("jeans on amazon today", now_ms=now_ms)
        assert res_amz.query_plan is not None
        assert res_amz.query_plan.domain_filter == "amazon.in"
        assert [(p.key, p.label) for p in res_amz.query_plan.active_pills] == [
            ("time", "Today"),
            ("domain", "Amazon"),
        ]
        assert {h.capture.capture_id for h in res_amz.hits} == {"cap_amz_1", "cap_amz_2"}

        res_gem = searcher.search_with_metadata("gemini yesterday", now_ms=now_ms)
        assert [h.capture.capture_id for h in res_gem.hits] == ["cap_gemini"]

        res_red = searcher.search_with_metadata("python on reddit", now_ms=now_ms)
        assert [h.capture.capture_id for h in res_red.hits] == ["cap_reddit"]

        # Dynamic app discovery
        res_ag = searcher.search_with_metadata("what did i do in antigravity just now", now_ms=now_ms)
        assert res_ag.query_plan is not None
        assert res_ag.query_plan.app_filter == "antigravity.exe"
        assert [h.capture.capture_id for h in res_ag.hits] == ["cap_ag"]

        # Recency sorting ("latest shirt", "last whatsapp message", "most recent amazon jeans")
        hits_latest_shirt = searcher.search("latest shirt", now_ms=now_ms)
        assert hits_latest_shirt[0].capture.capture_id == "cap_shirt_new"

        hits_last_wa = searcher.search("last whatsapp message", now_ms=now_ms)
        assert hits_last_wa[0].capture.capture_id == "cap_wa_new"

        hits_rec_amz = searcher.search("most recent amazon jeans", now_ms=now_ms)
        assert hits_rec_amz[0].capture.capture_id == "cap_amz_2"
    finally:
        conn.close()


def test_legacy_none_source_uri_desktop_cards_and_local_ai_refiner(monkeypatch) -> None:
    from ghosttrace.recall import source_jump
    from ghosttrace.recall.query_parser import build_refined_query_string, refine_query_with_local_ai
    from ghosttrace.recall.source_jump import execute_jump, resolve_jump_target
    from ghosttrace.ui.hotkey_bar import format_hit_to_entry, shorten_source_link
    from ghosttrace.recall.hybrid_search import SearchHit

    wa_calls: list[str | None] = []
    focus_calls: list[str] = []
    monkeypatch.setattr(source_jump, "_jump_to_whatsapp", lambda chat: wa_calls.append(chat) or True)
    monkeypatch.setattr(source_jump, "_focus_or_launch_app", lambda app: focus_calls.append(app) or True)

    # Legacy capture with source_uri=None on WhatsApp & Snipping Tool must NEVER show "No link"
    for app_exe, expected_label in (
        ("whatsapp.root.exe", "↗ Open WhatsApp"),
        ("spotify.exe", "↗ Open Spotify"),
        ("antigravity.exe", "↗ Open Antigravity"),
        ("snippingtool.exe", "↗ Open Snipping Tool"),
    ):
        cap = CaptureRecord(
            capture_id=f"leg_{app_exe}",
            session_id="sess_leg",
            captured_at_ms=1_700_000_000_000,
            app_name=app_exe,
            window_title="Legacy Window",
            source_uri=None,
            extraction_route="uia",
        )
        entry = format_hit_to_entry(SearchHit(capture=cap, rrf_score=0.5, snippet="Body"))
        assert entry.short_link == expected_label
        assert entry.short_link != "No link"
        assert execute_jump(entry.jump_action) is True

    assert wa_calls == [None]
    assert focus_calls == ["spotify.exe", "antigravity.exe", "snippingtool.exe"]

    # Browser capture with source_uri=None still reports No link
    assert shorten_source_link(resolve_jump_target(None, app_name="chrome.exe"), None) == "No link"

    # Optional zero-hit local AI refiner (mocked Ollama)
    class _FakeOllama:
        @staticmethod
        def chat(**_kwargs):
            return {
                "message": {
                    "content": '{"topic": "olive shirt", "time_hint": "yesterday", "source_hint": "myntra"}'
                }
            }

    refined = refine_query_with_local_ai(
        "where was that greenish top i saw on the fashion app prior day",
        known_apps={"antigravity": "antigravity.exe"},
        known_domains={"myntra": "myntra.com"},
        ollama_module=_FakeOllama(),
    )
    assert refined == {
        "topic": "olive shirt",
        "time_hint": "yesterday",
        "source_hint": "myntra",
    }
    refined_str = build_refined_query_string(refined)
    plan = parse_query_plan(refined_str, now_ms=_STRESS_NOW_MS)
    assert plan.fts_query == "olive shirt"
    assert plan.domain_filter == "myntra.com"
    assert plan.time_label == "Yesterday"

