"""Unit tests for global cross-app timeline queries and two-stage relational temporal search."""

from __future__ import annotations

from pathlib import Path

from ghosttrace import cli
from ghosttrace.config import IndexingConfig
from ghosttrace.recall.hybrid_search import HybridSearcher
from ghosttrace.recall.temporal_search import (
    TimelineItem,
    format_relative_delta,
    get_global_timeline_window,
    parse_temporal_query,
)
from ghosttrace.schemas import CaptureRecord
from ghosttrace.storage.db import init_db
from ghosttrace.storage.indexer import CaptureIndexer
from ghosttrace.storage.session_tracker import SessionTracker


def _add_capture(
    conn,
    tracker: SessionTracker,
    indexer: CaptureIndexer,
    *,
    capture_id: str,
    app_name: str,
    window_title: str,
    ts_ms: int,
    text: str,
    source_uri: str | None = None,
    is_deleted: bool = False,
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
        is_deleted=is_deleted,
    )
    indexer.index_capture(cap, ocr_text=text)


def test_relative_delta_and_chip_label_formatting() -> None:
    assert format_relative_delta(0) == "0s"
    assert format_relative_delta(-45_000) == "-45s"
    assert format_relative_delta(120_000) == "+2m"
    assert format_relative_delta(3_900_000) == "+1h 5m"

    item = TimelineItem(
        capture_id="c1",
        app_name="chrome.exe",
        friendly_app="Chrome",
        window_title="Harshith2876/Traceback",
        captured_at_ms=1_700_000_000_000,
        relative_delta="-2m",
    )
    assert item.chip_label() == "-2m Chrome"


def test_parse_temporal_query_patterns_and_non_temporal_exclusions() -> None:
    q1 = parse_temporal_query("terminal output after playing barbaad song")
    assert q1 is not None
    assert q1.relation == "after"
    assert "barbaad" in q1.anchor_query.lower()
    assert "terminal" in q1.target_query.lower()

    q2 = parse_temporal_query("github repo before myntra")
    assert q2 is not None
    assert q2.relation == "before"
    assert q2.target_query.lower() == "github repo"
    assert q2.anchor_query.lower() == "myntra"

    q3 = parse_temporal_query("around spotify")
    assert q3 is not None
    assert q3.relation == "around"
    assert q3.target_query == ""
    assert q3.anchor_query.lower() == "spotify"

    q4 = parse_temporal_query("after barbaad")
    assert q4 is not None
    assert q4.relation == "after"
    assert q4.target_query == ""
    assert q4.anchor_query.lower() == "barbaad"

    assert parse_temporal_query("after effects") is None
    assert parse_temporal_query("discount") is None


def test_global_cross_app_timeline_window_filtering_and_dedup(tmp_path: Path) -> None:
    conn = init_db(tmp_path / "timeline.sqlite3")
    try:
        tracker = SessionTracker(conn)
        indexer = CaptureIndexer(conn, config=IndexingConfig(embedding_dim=64))
        t0 = 1_700_000_000_000

        # Chrome -> duplicate Chrome -> Program Manager noise -> Spotify (center) -> Task Switching -> VS Code -> Chrome revisit
        _add_capture(
            conn, tracker, indexer,
            capture_id="c_chrome_1",
            app_name="chrome.exe",
            window_title="Harshith2876/Traceback - Google Chrome",
            ts_ms=t0 - 120_000,
            text="Traceback repository README",
            source_uri="https://github.com/Harshith2876/Traceback",
        )
        _add_capture(
            conn, tracker, indexer,
            capture_id="c_chrome_1_dup",
            app_name="chrome.exe",
            window_title="Harshith2876/Traceback - Google Chrome",
            ts_ms=t0 - 100_000,
            text="Traceback repository README scrolled",
            source_uri="https://github.com/Harshith2876/Traceback",
        )
        _add_capture(
            conn, tracker, indexer,
            capture_id="c_shell_noise",
            app_name="explorer.exe",
            window_title="Program Manager",
            ts_ms=t0 - 50_000,
            text="Desktop icons",
        )
        _add_capture(
            conn, tracker, indexer,
            capture_id="c_spotify",
            app_name="Spotify.exe",
            window_title="Barbaad - Spotify",
            ts_ms=t0,
            text="Now playing Barbaad song on Spotify",
        )
        _add_capture(
            conn, tracker, indexer,
            capture_id="c_task_switch",
            app_name="explorer.exe",
            window_title="Task Switching",
            ts_ms=t0 + 20_000,
            text="Alt+Tab overlay",
        )
        _add_capture(
            conn, tracker, indexer,
            capture_id="c_deleted",
            app_name="notepad.exe",
            window_title="Secret Notes",
            ts_ms=t0 + 40_000,
            text="Deleted note",
            is_deleted=True,
        )
        _add_capture(
            conn, tracker, indexer,
            capture_id="c_vscode",
            app_name="Code.exe",
            window_title="temporal_search.py - traceback - Visual Studio Code",
            ts_ms=t0 + 120_000,
            text="def get_global_timeline_window",
            source_uri="file:///d:/traceback/src/ghosttrace/recall/temporal_search.py",
        )
        _add_capture(
            conn, tracker, indexer,
            capture_id="c_chrome_revisit",
            app_name="chrome.exe",
            window_title="Harshith2876/Traceback - Google Chrome",
            ts_ms=t0 + 240_000,
            text="Back to GitHub after coding",
            source_uri="https://github.com/Harshith2876/Traceback",
        )

        window = get_global_timeline_window(conn, "c_spotify", before=3, after=3)
        assert window is not None
        assert window.current.capture_id == "c_spotify"
        assert window.current.friendly_app == "Spotify"
        assert window.current.relative_delta == "0s"

        # Before must collapse consecutive Chrome duplicates to the adjacent capture and exclude Program Manager
        assert [item.capture_id for item in window.before] == ["c_chrome_1_dup"]
        assert window.before[0].friendly_app == "Chrome"
        assert window.before[0].relative_delta == "-1m"

        # After must exclude Task Switching and deleted capture, crossing sessions to VS Code then Chrome revisit
        assert [item.capture_id for item in window.after] == ["c_vscode", "c_chrome_revisit"]
        assert window.after[0].friendly_app == "VS Code"
        assert window.after[0].relative_delta == "+2m"
        assert window.after[1].relative_delta == "+4m"
    finally:
        conn.close()


def test_relational_temporal_search_and_fallbacks(tmp_path: Path) -> None:
    conn = init_db(tmp_path / "relational_recall.sqlite3")
    try:
        tracker = SessionTracker(conn)
        indexer = CaptureIndexer(conn, config=IndexingConfig(embedding_dim=64))
        t0 = 1_700_000_000_000

        # Identical terminal error BEFORE Spotify vs AFTER Spotify
        _add_capture(
            conn, tracker, indexer,
            capture_id="term_before",
            app_name="Code.exe",
            window_title="PowerShell Terminal - Visual Studio Code",
            ts_ms=t0 - 600_000,  # -10m
            text="terminal output pytest failed exit code 1 sqlite error",
        )
        _add_capture(
            conn, tracker, indexer,
            capture_id="spotify_anchor",
            app_name="Spotify.exe",
            window_title="Barbaad - Spotify",
            ts_ms=t0,
            text="Playing Barbaad song album track on Spotify",
        )
        _add_capture(
            conn, tracker, indexer,
            capture_id="term_after",
            app_name="Code.exe",
            window_title="PowerShell Terminal - Visual Studio Code",
            ts_ms=t0 + 120_000,  # +2m
            text="terminal output pytest failed exit code 1 sqlite error",
        )
        _add_capture(
            conn, tracker, indexer,
            capture_id="chrome_after",
            app_name="chrome.exe",
            window_title="Myntra Shirts - Google Chrome",
            ts_ms=t0 + 300_000,  # +5m
            text="Browsing casual shirts on Myntra",
            source_uri="https://www.myntra.com/shirts",
        )

        searcher = HybridSearcher(conn, embedder=indexer.embedder)

        # After query -> term_after ranks #1 with +2m relative delta
        after_hits = searcher.search("terminal output after playing barbaad song")
        assert len(after_hits) >= 1
        assert after_hits[0].capture.capture_id == "term_after"
        assert after_hits[0].temporal_anchor is not None
        assert after_hits[0].temporal_anchor.anchor_capture_id == "spotify_anchor"
        assert after_hits[0].temporal_anchor.relation == "after"
        assert after_hits[0].temporal_anchor.relative_delta == "+2m"
        assert searcher.last_temporal_anchor is not None
        assert searcher.last_temporal_anchor.anchor_capture_id == "spotify_anchor"

        # Before query -> term_before ranks #1 with -10m relative delta
        before_hits = searcher.search("terminal output before playing barbaad song")
        assert len(before_hits) >= 1
        assert before_hits[0].capture.capture_id == "term_before"
        assert before_hits[0].temporal_anchor is not None
        assert before_hits[0].temporal_anchor.relative_delta == "-10m"

        # Anchor-only target query ("around barbaad") returns neighboring captures
        around_hits = searcher.search("around barbaad")
        assert len(around_hits) >= 2
        assert any(h.capture.capture_id == "term_after" for h in around_hits)

        # Missing anchor falls back cleanly without crashing
        fallback_hits = searcher.search("terminal after nonexistentxyzanchor")
        assert len(fallback_hits) >= 1
        assert searcher.last_temporal_anchor is None

        # Non-temporal phrase stays standard search
        non_temporal = searcher.search("after effects")
        assert searcher.last_temporal_anchor is None
        assert all(h.temporal_anchor is None for h in non_temporal)
    finally:
        conn.close()


def test_cli_search_temporal_and_timeline_commands(tmp_path: Path, capsys) -> None:
    db_path = tmp_path / "cli_temporal.sqlite3"
    conn = init_db(db_path)
    try:
        tracker = SessionTracker(conn)
        indexer = CaptureIndexer(conn, config=IndexingConfig(embedding_dim=64))
        t0 = 1_700_000_000_000

        _add_capture(
            conn, tracker, indexer,
            capture_id="cli_spotify",
            app_name="Spotify.exe",
            window_title="Barbaad - Spotify",
            ts_ms=t0,
            text="Playing Barbaad song",
        )
        _add_capture(
            conn, tracker, indexer,
            capture_id="cli_vscode",
            app_name="Code.exe",
            window_title="main.py - Visual Studio Code",
            ts_ms=t0 + 90_000,
            text="terminal stacktrace traceback",
        )
    finally:
        conn.close()

    rc_search = cli.main(["--db", str(db_path), "search", "terminal after barbaad"])
    assert rc_search == 0
    out_search = capsys.readouterr().out
    assert "Anchor:" in out_search
    assert "Barbaad" in out_search
    assert "+1m after Spotify" in out_search

    rc_tl = cli.main(["--db", str(db_path), "timeline", "--id", "cli_spotify"])
    assert rc_tl == 0
    out_tl = capsys.readouterr().out
    assert "CURRENT:" in out_tl
    assert "AFTER:" in out_tl
    assert "cli_vscode" in out_tl

    rc_latest = cli.main(["--db", str(db_path), "timeline", "--latest"])
    assert rc_latest == 0
    out_latest = capsys.readouterr().out
    assert "BEFORE:" in out_latest
    assert "cli_spotify" in out_latest
