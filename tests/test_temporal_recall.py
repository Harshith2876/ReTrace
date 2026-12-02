"""Unit tests for global cross-app timeline queries and two-stage relational temporal search."""

from __future__ import annotations

from pathlib import Path

from ghosttrace import cli
from ghosttrace.config import IndexingConfig, load_config
from ghosttrace.recall.hybrid_search import HybridSearcher
from ghosttrace.recall.temporal_search import (
    TimelineItem,
    format_reference_label,
    format_relative_delta,
    format_unsigned_delta,
    get_global_timeline_window,
    list_timeline_cursor,
    parse_temporal_query,
)
from ghosttrace.schemas import CaptureRecord
from ghosttrace.storage.db import init_db
from ghosttrace.storage.indexer import CaptureIndexer
from ghosttrace.storage.session_tracker import SessionTracker
from ghosttrace.ui.hotkey_bar import CardPaginationState, SpotlightController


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
    assert "anchor" not in out_search.lower()
    assert 'Showing results after "Barbaad"' in out_search
    assert "within 30m" in out_search
    assert "1m after Barbaad" in out_search

    rc_search_2h = cli.main(
        ["--db", str(db_path), "search", "terminal after barbaad", "--window-minutes", "120"]
    )
    assert rc_search_2h == 0
    out_search_2h = capsys.readouterr().out
    assert "anchor" not in out_search_2h.lower()
    assert "within 2h" in out_search_2h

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


def test_list_timeline_cursor_keyset_consecutive_dedup_and_long_walk(tmp_path: Path) -> None:
    conn = init_db(tmp_path / "cursor_timeline.sqlite3")
    try:
        tracker = SessionTracker(conn)
        indexer = CaptureIndexer(conn, config=IndexingConfig(embedding_dim=64))
        t0 = 1_700_000_000_000

        # Insert 36 distinct captures spaced 5 minutes apart (spanning ~3 hours),
        # plus consecutive duplicates and an earlier revisit, plus transient shell windows.
        for i in range(36):
            app = "chrome.exe" if i % 2 == 0 else "Code.exe"
            title = f"Task {i:02d}"
            uri = f"https://example.com/task/{i}" if app == "chrome.exe" else f"file:///d:/proj/{i}.py"
            _add_capture(
                conn,
                tracker,
                indexer,
                capture_id=f"c_{i:02d}",
                app_name=app,
                window_title=title,
                ts_ms=t0 + i * 300_000,  # +5m each
                text=f"Capture body for task {i:02d}",
                source_uri=uri,
            )

        # Consecutive duplicate of c_35 (newest) and a transient Program Manager noise row
        _add_capture(
            conn,
            tracker,
            indexer,
            capture_id="c_35_dup",
            app_name="Code.exe",
            window_title="Task 35",
            ts_ms=t0 + 35 * 300_000 + 5_000,
            text="Duplicate frame of task 35",
            source_uri="file:///d:/proj/35.py",
        )
        _add_capture(
            conn,
            tracker,
            indexer,
            capture_id="c_noise_pm",
            app_name="explorer.exe",
            window_title="Program Manager",
            ts_ms=t0 + 35 * 300_000 + 10_000,
            text="Desktop",
        )
        _add_capture(
            conn,
            tracker,
            indexer,
            capture_id="c_noise_ts",
            app_name="explorer.exe",
            window_title="Task Switching",
            ts_ms=t0 + 35 * 300_000 + 12_000,
            text="Switcher",
        )
        # Revisit of Task 00 AFTER Task 35 (non-consecutive revisit MUST remain visible!)
        _add_capture(
            conn,
            tracker,
            indexer,
            capture_id="c_revisit_00",
            app_name="chrome.exe",
            window_title="Task 00",
            ts_ms=t0 + 36 * 300_000,
            text="Revisited Task 00 later",
            source_uri="https://example.com/task/0",
        )

        # Walk all pages with limit=10 via list_timeline_cursor
        collected_ids: list[str] = []
        cursor_ms = None
        cursor_id = None
        page_sizes: list[int] = []
        while True:
            page = list_timeline_cursor(
                conn,
                cursor_ms=cursor_ms,
                cursor_id=cursor_id,
                direction="before",
                limit=10,
                collapse_consecutive=True,
            )
            page_sizes.append(len(page.items))
            collected_ids.extend(item.capture_id for item in page.items)
            if not page.has_more:
                break
            cursor_ms = page.next_cursor_ms
            cursor_id = page.next_cursor_id

        assert page_sizes == [10, 10, 10, 7]
        assert len(collected_ids) == len(set(collected_ids)) == 37
        assert "c_noise_pm" not in collected_ids
        assert "c_noise_ts" not in collected_ids
        # Consecutive duplicate collapsed (newest c_35_dup kept, adjacent c_35 collapsed),
        # while earlier revisit c_00 is preserved alongside c_revisit_00!
        assert "c_35_dup" in collected_ids
        assert "c_35" not in collected_ids
        assert "c_revisit_00" in collected_ids
        assert "c_00" in collected_ids

        # Pure chronological `before spotify` walks well past 30m / 1h+ with NO 30m cutoff
        spotify_ts = t0 + 37 * 300_000
        _add_capture(
            conn,
            tracker,
            indexer,
            capture_id="c_spotify_ref",
            app_name="Spotify.exe",
            window_title="Spotify",
            ts_ms=spotify_ts,
            text="Listening on Spotify",
        )
        controller = SpotlightController(HybridSearcher(conn, embedder=indexer.embedder))
        state = controller.start_paginated_query("before spotify", page_size=10)
        assert state.mode == "temporal_chronological"
        assert state.temporal_reference is not None
        assert state.temporal_reference.reference_label == "Spotify"
        assert len(state.entries) == 10
        assert state.has_more is True

        while state.has_more:
            controller.load_next_page(state)

        # Should have walked back across all 37 earlier distinct captures (~3 hours before Spotify)
        assert len(state.entries) == 37
        assert state.entries[-1].capture_id == "c_00"
        assert "before Spotify" in state.entries[-1].temporal_anchor.offset_pill_label()  # type: ignore[union-attr]
        assert "h" in state.entries[-1].temporal_anchor.offset_pill_label()  # type: ignore[union-attr]
    finally:
        conn.close()


def test_targeted_temporal_window_step_up_and_around(tmp_path: Path) -> None:
    conn = init_db(tmp_path / "window_stepup.sqlite3")
    try:
        tracker = SessionTracker(conn)
        indexer = CaptureIndexer(conn, config=IndexingConfig(embedding_dim=64))
        t0 = 1_700_000_000_000

        _add_capture(
            conn,
            tracker,
            indexer,
            capture_id="spotify_ref",
            app_name="Spotify.exe",
            window_title="Barbaad - Spotify",
            ts_ms=t0,
            text="Playing Barbaad song on Spotify",
        )
        _add_capture(
            conn,
            tracker,
            indexer,
            capture_id="term_10m",
            app_name="WindowsTerminal.exe",
            window_title="PowerShell",
            ts_ms=t0 + 10 * 60_000,  # +10m
            text="terminal output pytest unit tests passed",
        )
        _add_capture(
            conn,
            tracker,
            indexer,
            capture_id="term_90m",
            app_name="WindowsTerminal.exe",
            window_title="PowerShell - Build",
            ts_ms=t0 + 90 * 60_000,  # +90m
            text="terminal output webpack bundle compiled cleanly",
        )
        _add_capture(
            conn,
            tracker,
            indexer,
            capture_id="term_6h",
            app_name="WindowsTerminal.exe",
            window_title="PowerShell - Deploy",
            ts_ms=t0 + 6 * 3_600_000,  # +6h
            text="terminal output release deployed",
        )

        searcher = HybridSearcher(conn, embedder=indexer.embedder)

        res_30 = searcher.search_with_metadata("terminal output after barbaad")
        assert res_30.window_minutes == 30
        assert res_30.next_window_minutes == 120
        ids_30 = [h.capture.capture_id for h in res_30.hits]
        assert "term_10m" in ids_30
        assert "term_90m" not in ids_30
        assert "term_6h" not in ids_30

        res_120 = searcher.search_with_metadata("terminal output after barbaad", window_minutes=120)
        assert res_120.window_minutes == 120
        assert res_120.next_window_minutes == 1440
        ids_120 = [h.capture.capture_id for h in res_120.hits]
        assert "term_10m" in ids_120
        assert "term_90m" in ids_120
        assert "term_6h" not in ids_120

        res_1440 = searcher.search_with_metadata("terminal output after barbaad", window_minutes=1440)
        assert res_1440.window_minutes == 1440
        assert res_1440.next_window_minutes is None
        ids_1440 = [h.capture.capture_id for h in res_1440.hits]
        assert {"term_10m", "term_90m", "term_6h"}.issubset(set(ids_1440))

        # Targeted `around` uses +/- 15m at 30m and +/- 1h at 120m
        _add_capture(
            conn,
            tracker,
            indexer,
            capture_id="term_before_45m",
            app_name="WindowsTerminal.exe",
            window_title="PowerShell - Earlier",
            ts_ms=t0 - 45 * 60_000,  # -45m (outside +/-15m, inside +/-1h)
            text="terminal output lint check",
        )
        around_30 = searcher.search_with_metadata("terminal output around barbaad", window_minutes=30)
        assert around_30.next_window_minutes == 120
        around_ids_30 = [h.capture.capture_id for h in around_30.hits]
        assert "term_10m" in around_ids_30
        assert "term_before_45m" not in around_ids_30

        around_120 = searcher.search_with_metadata("terminal output around barbaad", window_minutes=120)
        assert around_120.next_window_minutes == 1440
        around_ids_120 = [h.capture.capture_id for h in around_120.hits]
        assert "term_before_45m" in around_ids_120
    finally:
        conn.close()


def test_standard_search_caps_at_30_and_slices_by_10_in_memory(tmp_path: Path) -> None:
    conn = init_db(tmp_path / "std_top30.sqlite3")
    try:
        tracker = SessionTracker(conn)
        indexer = CaptureIndexer(conn, config=IndexingConfig(embedding_dim=64))
        t0 = 1_700_000_000_000

        for i in range(40):
            _add_capture(
                conn,
                tracker,
                indexer,
                capture_id=f"disc_{i:02d}",
                app_name="chrome.exe",
                window_title=f"Myntra Discount Offer {i:02d}",
                ts_ms=t0 + i * 10_000,
                text=f"Special discount sale item {i:02d} on Myntra",
                source_uri=f"https://www.myntra.com/sale/{i}",
            )

        controller = SpotlightController(HybridSearcher(conn, embedder=indexer.embedder))
        state = controller.start_paginated_query("discount", page_size=10)
        assert state.mode == "standard"
        assert len(state.ranked_cache) == 30
        assert len(state.entries) == 10
        assert state.has_more is True

        # Subsequent pages slice from memory (zero extra SQLite queries)
        conn.close()  # proves load_next_page does not touch SQLite in standard mode
        batch2 = controller.load_next_page(state)
        assert len(batch2) == 10
        assert len(state.entries) == 20
        assert state.has_more is True

        batch3 = controller.load_next_page(state)
        assert len(batch3) == 10
        assert len(state.entries) == 30
        assert state.has_more is False
        assert controller.load_next_page(state) == []
    finally:
        try:
            conn.close()
        except Exception:
            pass


def test_ui_and_cli_reference_labels_never_contain_anchor(tmp_path: Path) -> None:
    assert format_reference_label("spotify") == "Spotify"
    assert format_reference_label("playing barbaad") == "Barbaad"
    assert format_reference_label("system design problems") == "System Design Problems"
    assert format_unsigned_delta(-30_000) == "30s"
    assert format_unsigned_delta(-45 * 60_000) == "45m"
    assert format_unsigned_delta(72 * 60_000) == "1h 12m"

    q_spotify = parse_temporal_query("before spotify")
    assert q_spotify is not None
    assert q_spotify.reference_label == "Spotify"

    q_sys = parse_temporal_query("before system design problems")
    assert q_sys is not None
    assert q_sys.reference_label == "System Design Problems"

    conn = init_db(tmp_path / "labels.sqlite3")
    try:
        tracker = SessionTracker(conn)
        indexer = CaptureIndexer(conn, config=IndexingConfig(embedding_dim=64))
        t0 = 1_700_000_000_000

        _add_capture(
            conn,
            tracker,
            indexer,
            capture_id="ref_1",
            app_name="chrome.exe",
            window_title="System Design Problems - Notion",
            ts_ms=t0,
            text="System Design Problems notes",
        )
        _add_capture(
            conn,
            tracker,
            indexer,
            capture_id="before_1",
            app_name="Code.exe",
            window_title="notes.py",
            ts_ms=t0 - 45 * 60_000,
            text="Preparing architecture notes",
        )
        _add_capture(
            conn,
            tracker,
            indexer,
            capture_id="ref_spot",
            app_name="Spotify.exe",
            window_title="Spotify",
            ts_ms=t0 + 100_000,
            text="Spotify player",
        )
        _add_capture(
            conn,
            tracker,
            indexer,
            capture_id="before_spot",
            app_name="Code.exe",
            window_title="main.py",
            ts_ms=t0 + 70_000,  # 30s before Spotify
            text="Editing main.py",
        )

        controller = SpotlightController(HybridSearcher(conn, embedder=indexer.embedder))

        state_sys = controller.start_paginated_query("before system design problems")
        assert state_sys.temporal_reference is not None
        banner_sys = state_sys.temporal_reference.banner_text()
        jump_sys = state_sys.temporal_reference.jump_button_text()
        pill_sys = state_sys.entries[0].temporal_anchor.offset_pill_label()  # type: ignore[union-attr]
        assert banner_sys.startswith('Showing results before "System Design Problems" • ')
        assert jump_sys == "Jump to System Design Problems"
        assert pill_sys == "45m before System Design Problems"
        for text in (banner_sys, jump_sys, pill_sys, state_sys.footer_summary_text()):
            assert "anchor" not in text.lower()

        state_spot = controller.start_paginated_query("before spotify")
        assert state_spot.temporal_reference is not None
        banner_spot = state_spot.temporal_reference.banner_text()
        jump_spot = state_spot.temporal_reference.jump_button_text()
        pill_spot = state_spot.entries[0].temporal_anchor.offset_pill_label()  # type: ignore[union-attr]
        assert banner_spot.startswith('Showing results before "Spotify" • ')
        assert jump_spot == "Jump to Spotify"
        assert pill_spot == "30s before Spotify"
        for text in (banner_spot, jump_spot, pill_spot, state_spot.footer_summary_text()):
            assert "anchor" not in text.lower()
    finally:
        conn.close()


def test_100_card_tkinter_cap_stops_appending(tmp_path: Path) -> None:
    cfg = load_config()
    assert cfg.ui.timeline_page_size == 10
    assert cfg.ui.max_rendered_cards == 100

    conn = init_db(tmp_path / "cap100.sqlite3")
    try:
        tracker = SessionTracker(conn)
        indexer = CaptureIndexer(conn, config=IndexingConfig(embedding_dim=64))
        t0 = 1_700_000_000_000

        for i in range(115):
            _add_capture(
                conn,
                tracker,
                indexer,
                capture_id=f"cap_{i:03d}",
                app_name="Code.exe",
                window_title=f"file_{i:03d}.py",
                ts_ms=t0 + i * 5_000,
                text=f"Code line {i:03d}",
                source_uri=f"file:///d:/repo/file_{i:03d}.py",
            )

        controller = SpotlightController(
            HybridSearcher(conn, embedder=indexer.embedder),
            ui_config=cfg.ui,
        )
        state: CardPaginationState = controller.start_paginated_query("")
        assert len(state.entries) == 10
        assert state.max_rendered_cards == 100

        for _ in range(12):
            controller.load_next_page(state)

        assert len(state.entries) == 100
        assert state.can_load_more() is False
        assert state.hit_widget_cap() is True
        assert state.cap_hint_text() == "100-card view limit reached • Narrow with search or app filters"
        assert state.footer_summary_text() == "Showing 100 memories"
        assert controller.load_next_page(state) == []
    finally:
        conn.close()


def test_extract_time_filter_and_conversational_stopword_stripping(tmp_path: Path) -> None:
    from datetime import datetime

    from ghosttrace.recall.temporal_search import extract_time_filter

    # 2026-12-02 11:30:00 local time
    now_dt = datetime(2026, 12, 2, 11, 30, 0)
    now_ms = int(now_dt.timestamp() * 1000)

    cleaned, min_ms, max_ms = extract_time_filter(
        "all the shirts i browsed in the last 30 min",
        now_ms=now_ms,
    )
    assert cleaned == "shirts"
    assert min_ms == now_ms - 30 * 60 * 1000
    assert max_ms == now_ms

    c2, min2, max2 = extract_time_filter("python errors past 2 hours", now_ms=now_ms)
    assert c2 == "python errors"
    assert min2 == now_ms - 2 * 3_600_000
    assert max2 == now_ms

    c3, min3, max3 = extract_time_filter("show me my notes from yesterday", now_ms=now_ms)
    assert c3 == "notes"
    assert min3 == int(datetime(2026, 12, 1, 0, 0, 0).timestamp() * 1000)
    assert max3 == int(datetime(2026, 12, 2, 0, 0, 0).timestamp() * 1000) - 1

    c4, min4, max4 = extract_time_filter("shirts this morning", now_ms=now_ms)
    assert c4 == "shirts"
    assert min4 == int(datetime(2026, 12, 2, 5, 0, 0).timestamp() * 1000)
    assert max4 == int(datetime(2026, 12, 2, 12, 0, 0).timestamp() * 1000) - 1

    # End-to-end HybridSearcher enforcement: recent capture returned, 2-day-old capture excluded
    conn = init_db(tmp_path / "time_filter.sqlite3")
    try:
        tracker = SessionTracker(conn)
        indexer = CaptureIndexer(conn, config=IndexingConfig(embedding_dim=64))

        _add_capture(
            conn,
            tracker,
            indexer,
            capture_id="old_shirt",
            app_name="chrome.exe",
            window_title="Old Cotton Shirts in the Sale - Myntra",
            ts_ms=now_ms - 2 * 86_400_000,
            text="All the shirts in the winter sale on Myntra",
            source_uri="https://www.myntra.com/shirts/old/1",
        )
        _add_capture(
            conn,
            tracker,
            indexer,
            capture_id="recent_shirt",
            app_name="chrome.exe",
            window_title="Roadster Olive Shirts - Myntra",
            ts_ms=now_ms - 10 * 60_000,
            text="Roadster Olive Cotton Shirts ₹575",
            source_uri="https://www.myntra.com/shirts/roadster/2",
        )

        searcher = HybridSearcher(conn, embedder=indexer.embedder)
        hits = searcher.search(
            "all the shirts i browsed in the last 30 min",
            now_ms=now_ms,
        )
        hit_ids = [h.capture.capture_id for h in hits]
        assert "recent_shirt" in hit_ids
        assert "old_shirt" not in hit_ids
    finally:
        conn.close()


def test_multi_occurrence_episode_clustering_all_mode_switcher_and_cli(tmp_path: Path, capsys) -> None:
    from datetime import datetime

    nov30_play_start = int(datetime(2026, 11, 30, 19, 30, 0).timestamp() * 1000)
    dec02_play_start = int(datetime(2026, 12, 2, 13, 0, 0).timestamp() * 1000)

    db_path = tmp_path / "multi_occ.sqlite3"
    conn = init_db(db_path)
    try:
        tracker = SessionTracker(conn)
        indexer = CaptureIndexer(conn, config=IndexingConfig(embedding_dim=64))

        # Nov 30: pre-song capture -> 3 consecutive Zara Zara captures (1m apart) -> post-song terminal error
        _add_capture(
            conn,
            tracker,
            indexer,
            capture_id="nov30_before",
            app_name="chrome.exe",
            window_title="Roadster Shirts - Myntra",
            ts_ms=nov30_play_start - 5 * 60_000,
            text="Browsing olive shirts before song on Nov 30",
            source_uri="https://www.myntra.com/shirts/nov30",
        )
        for i in range(3):
            _add_capture(
                conn,
                tracker,
                indexer,
                capture_id=f"nov30_zara_{i}",
                app_name="Spotify.exe",
                window_title="Zara Zara - Spotify",
                ts_ms=nov30_play_start + i * 60_000,
                text=f"Playing Zara Zara song frame {i} on Spotify",
            )
        _add_capture(
            conn,
            tracker,
            indexer,
            capture_id="nov30_after_err",
            app_name="Code.exe",
            window_title="PowerShell - VS Code",
            ts_ms=nov30_play_start + 6 * 60_000,
            text="terminal error ValueError in parser on Nov 30",
        )

        # Dec 2: pre-song capture -> Zara Zara play -> post-song terminal error
        _add_capture(
            conn,
            tracker,
            indexer,
            capture_id="dec02_before",
            app_name="chrome.exe",
            window_title="GitHub PR #42 - Chrome",
            ts_ms=dec02_play_start - 4 * 60_000,
            text="Reviewing GitHub PR before song on Dec 2",
            source_uri="https://github.com/org/repo/pull/42",
        )
        _add_capture(
            conn,
            tracker,
            indexer,
            capture_id="dec02_zara_0",
            app_name="Spotify.exe",
            window_title="Zara Zara - Spotify",
            ts_ms=dec02_play_start,
            text="Playing Zara Zara song on Spotify Dec 2",
        )
        _add_capture(
            conn,
            tracker,
            indexer,
            capture_id="dec02_after_err",
            app_name="windowsterminal.exe",
            window_title="Terminal",
            ts_ms=dec02_play_start + 3 * 60_000,
            text="terminal error KeyError in search on Dec 2",
        )

        searcher = HybridSearcher(conn, embedder=indexer.embedder)

        # 1. "before zara zara song" clusters 3 Nov 30 frames into 1 episode -> 2 distinct episodes (Dec 2 first, Nov 30 second)
        res_all = searcher.search_with_metadata("before zara zara song")
        assert len(res_all.occurrences) == 2
        assert res_all.occurrences[0].date_label == "Dec 2"
        assert res_all.occurrences[1].date_label == "Nov 30"
        assert res_all.active_occurrence_id is None

        hit_ids_all = [h.capture.capture_id for h in res_all.hits]
        # Must include both Dec 2 and Nov 30 pre-song captures, newest episode first, with zero song-frame leakage
        assert hit_ids_all.index("dec02_before") < hit_ids_all.index("nov30_before")
        for i in range(3):
            assert f"nov30_zara_{i}" not in hit_ids_all
        assert "dec02_zara_0" not in hit_ids_all

        # 2. Selecting Nov 30 occurrence switches cleanly to single-occurrence cursor pagination for Nov 30 only
        nov30_occ_id = res_all.occurrences[1].occurrence_id
        ctrl = SpotlightController(searcher)
        st_nov30 = ctrl.start_paginated_query(
            "before zara zara song",
            selected_occurrence_id=nov30_occ_id,
        )
        assert st_nov30.mode == "temporal_chronological"
        assert st_nov30.active_occurrence_id == nov30_occ_id
        nov30_ids = [e.capture_id for e in st_nov30.entries]
        assert "nov30_before" in nov30_ids
        assert "dec02_before" not in nov30_ids

        # 3. QueryPlan composition: "before zara zara on nov 30" filters occurrences strictly to Nov 30
        res_nov30_only = searcher.search_with_metadata(
            "before zara zara on nov 30",
            now_ms=dec02_play_start + 3600_000,
        )
        assert len(res_nov30_only.occurrences) == 1
        assert res_nov30_only.occurrences[0].date_label == "Nov 30"
        assert "nov30_before" in [h.capture.capture_id for h in res_nov30_only.hits]
        assert "dec02_before" not in [h.capture.capture_id for h in res_nov30_only.hits]

        # 4. Targeted multi-occurrence: "terminal error after zara zara" returns Dec 2 error first, then Nov 30 error
        res_targeted = searcher.search_with_metadata("terminal error after zara zara")
        assert len(res_targeted.occurrences) == 2
        targeted_ids = [h.capture.capture_id for h in res_targeted.hits]
        assert targeted_ids == ["dec02_after_err", "nov30_after_err"]
        assert res_targeted.hits[0].temporal_anchor is not None
        assert res_targeted.hits[0].temporal_anchor.occurrence_label == res_targeted.occurrences[0].time_label
        assert res_targeted.hits[1].temporal_anchor is not None
        assert res_targeted.hits[1].temporal_anchor.occurrence_label == res_targeted.occurrences[1].time_label
    finally:
        conn.close()

    # 5. CLI prints grouped episode headers in descending order without "anchor"
    rc = cli.main(["--db", str(db_path), "search", "before zara zara song"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "anchor" not in out.lower()
    assert "Dec 2 •" in out
    assert "Nov 30 •" in out
    assert out.index("Dec 2 •") < out.index("Nov 30 •")
