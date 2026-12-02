"""Command-line interface for running, searching, inspecting, and purging GhostTrace."""

from __future__ import annotations

import argparse
import sys
import threading
import time
from pathlib import Path
from typing import Sequence

from ghosttrace.config import GhostTraceConfig, load_config
from ghosttrace.daemon import CaptureDaemon, _windows_com_context
from ghosttrace.extractors.uia_windows import WindowsUIAProvider
from ghosttrace.pipeline import TickResult
from ghosttrace.recall.hybrid_search import HybridSearcher
from ghosttrace.recall.source_jump import resolve_jump_target
from ghosttrace.recall.temporal_search import (
    format_short_clock,
    format_window_label,
    get_global_timeline_window,
)
from ghosttrace.storage.db import init_db
from ghosttrace.storage.indexer import create_embedder, describe_embedder
from ghosttrace.ui.hotkey_bar import SpotlightController, SpotlightPopupApp, format_timestamp_ms

_IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tiff"}


def _resolve_runtime_config(
    config_path: str | None = None,
    db_path: str | None = None,
) -> tuple[GhostTraceConfig, Path | str]:
    cfg = load_config(config_path=config_path, db_path_override=db_path)
    return cfg, cfg.resolve_db_path()


def cmd_search(
    query: str,
    *,
    db_path: str | Path,
    config: GhostTraceConfig,
    expand_neighbors: bool = False,
    limit: int | None = None,
    window_minutes: int = 30,
) -> int:
    """Execute terminal hybrid search and print ranked parent memories + jump targets."""
    conn = init_db(db_path)
    try:
        searcher = HybridSearcher(
            conn,
            config=config.recall,
            indexing_config=config.indexing,
        )
        result = searcher.search_with_metadata(
            query,
            limit=limit if limit is not None else config.recall.top_k,
            window_minutes=window_minutes,
            expand_neighbors=expand_neighbors,
        )
        if result.query_plan is not None and result.query_plan.active_pills:
            filter_summary = " \u2022 ".join(pill.label for pill in result.query_plan.active_pills)
            print(f"Filters: {filter_summary}")
        if result.temporal_reference is not None:
            print(
                result.temporal_reference.banner_text(
                    occurrence_count=len(result.occurrences) if result.occurrences else 1,
                    active_occurrence_id=result.active_occurrence_id,
                )
            )

        if not result.hits:
            print("No matching memories found.")
            if result.is_targeted_temporal and result.next_window_minutes is not None:
                wider_label = format_window_label(result.next_window_minutes)
                print(
                    f"Try --window-minutes {result.next_window_minutes} to search wider ({wider_label})."
                )
            return 0

        is_multi_occ = len(result.occurrences) > 1 and result.active_occurrence_id is None
        last_occ_id: str | None = None
        for idx, hit in enumerate(result.hits, start=1):
            if is_multi_occ and hit.temporal_reference is not None:
                occ_id = hit.temporal_reference.occurrence_id
                if occ_id != last_occ_id:
                    print(hit.temporal_reference.cli_section_header_text())
                    last_occ_id = occ_id
            cap = hit.capture
            ts_str = format_timestamp_ms(cap.captured_at_ms)
            jump = resolve_jump_target(cap.source_uri, cap.source_locator, app_name=cap.app_name)
            snippet = (
                " ".join(hit.matched_chunks[0].content_text.split())
                if hit.matched_chunks
                else ""
            )
            if len(snippet) > 140:
                snippet = snippet[:137] + "..."

            delta_tag = (
                f" [{hit.temporal_reference.offset_pill_label()}]"
                if hit.temporal_reference is not None
                else ""
            )
            print(
                f"[{idx}] {ts_str}{delta_tag} | {cap.app_name} | {cap.window_title} "
                f"(score={hit.rrf_score:.4f})"
            )
            if cap.session_topic_snap:
                print(f"    Topic: {cap.session_topic_snap}")
            if snippet:
                print(f"    Match: {snippet}")
            print(f"    Jump:  {jump.display_hint}")
            if expand_neighbors:
                if hit.prev_capture is not None:
                    print(f"    t-1:   {hit.prev_capture.app_name} — {hit.prev_capture.window_title}")
                if hit.next_capture is not None:
                    print(f"    t+1:   {hit.next_capture.app_name} — {hit.next_capture.window_title}")
        return 0
    finally:
        conn.close()


def cmd_stats(
    *,
    db_path: str | Path,
    config: GhostTraceConfig | None = None,
) -> int:
    """Print database size, active embedding backend, row counts, and zero-disk verification."""
    cfg = config if config is not None else load_config()
    embedder = create_embedder(cfg.indexing)
    conn = init_db(db_path)
    try:
        sessions_count = conn.execute("SELECT COUNT(*) FROM sessions").fetchone()[0]
        captures_count = conn.execute(
            "SELECT COUNT(*) FROM captures WHERE is_deleted = 0"
        ).fetchone()[0]
        chunks_count = conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
        vlm_enriched_count = conn.execute(
            """
            SELECT COUNT(*) FROM captures
            WHERE is_deleted = 0
            AND (
                LOWER(extraction_route) LIKE '%vlm%'
                OR structured_json LIKE '%"visual_summary"%'
                OR EXISTS (
                    SELECT 1 FROM chunks c
                    WHERE c.capture_id = captures.capture_id
                    AND c.chunk_type = 'visual_summary'
                )
            )
            """
        ).fetchone()[0]
    finally:
        conn.close()

    if str(db_path) == ":memory:":
        size_bytes = 0
        raw_images: list[Path] = []
        data_dir_label = ":memory:"
    else:
        resolved = Path(db_path)
        size_bytes = resolved.stat().st_size if resolved.exists() else 0
        data_dir = resolved.parent
        data_dir_label = str(data_dir)
        raw_images = (
            [
                p
                for p in data_dir.rglob("*")
                if p.is_file() and p.suffix.lower() in _IMAGE_EXTENSIONS
            ]
            if data_dir.exists()
            else []
        )

    print(f"Database:       {db_path}")
    print(f"DB Size:        {size_bytes} bytes ({size_bytes / 1024:.2f} KB)")
    print(f"Embedder:       {describe_embedder(embedder)}")
    print(f"Sessions:       {sessions_count}")
    print(f"Captures:       {captures_count}")
    print(f"Chunks:         {chunks_count}")
    print(f"VLM Enabled:    {cfg.vlm.vlm_enabled}")
    print(f"VLM Model:      {cfg.vlm.vlm_model}")
    print(f"VLM Enriched Captures: {vlm_enriched_count}")
    print(f"Raw Images in {data_dir_label}: {len(raw_images)} (zero-disk verified: {len(raw_images) == 0})")
    return 0


def cmd_purge(
    *,
    db_path: str | Path,
    purge_all: bool = False,
    capture_id: str | None = None,
) -> int:
    """Delete all memories or a specific capture ID from SQLite."""
    if not purge_all and not capture_id:
        print("Error: specify either --all or --capture-id <id>.", file=sys.stderr)
        return 2

    conn = init_db(db_path)
    try:
        with conn:
            if purge_all:
                chunks_del = conn.execute("DELETE FROM chunks").rowcount
                captures_del = conn.execute("DELETE FROM captures").rowcount
                sessions_del = conn.execute("DELETE FROM sessions").rowcount
                print(
                    f"Purged all memories: {sessions_del} sessions, "
                    f"{captures_del} captures, {chunks_del} chunks."
                )
                return 0

            assert capture_id is not None
            cur = conn.execute("DELETE FROM captures WHERE capture_id = ?", (capture_id,))
            if cur.rowcount == 0:
                print(f"Capture '{capture_id}' not found.")
                return 1
            print(f"Purged capture '{capture_id}' and its child chunks.")
            return 0
    finally:
        conn.close()


def _make_live_tick_logger(skip_interval_s: float = 5.0):
    """Create a thread-safe live status printer for ``ghosttrace run`` (never logs body text)."""
    lock = threading.Lock()
    last_skip_ts = 0.0
    last_skip_key: tuple[str, str] | None = None

    def _on_tick(result: TickResult) -> None:
        nonlocal last_skip_ts, last_skip_key
        app = result.app_name or "unknown"
        if result.status == "indexed":
            safe_title = " ".join((result.window_title or "").split())
            if len(safe_title) > 60:
                safe_title = safe_title[:57] + "..."
            url_label = result.source_uri or "none"
            if len(url_label) > 80:
                url_label = url_label[:77] + "..."
            print(
                f"[CAPTURED] app={app} title={safe_title!r} url={url_label} chunks={result.chunk_count}",
                flush=True,
            )
            return

        now = time.monotonic()
        key = (result.status, app)
        with lock:
            elapsed = now - last_skip_ts
            if elapsed < skip_interval_s and (key == last_skip_key or elapsed < 1.5):
                return
            last_skip_ts = now
            last_skip_key = key

        safe_reason = " ".join((result.reason or result.status).split())
        if len(safe_reason) > 80:
            safe_reason = safe_reason[:77] + "..."
        print(
            f"[SKIPPED] reason={result.status} ({safe_reason}) app={app}",
            flush=True,
        )

    return _on_tick


def cmd_run(
    *,
    db_path: str | Path,
    config: GhostTraceConfig,
    poll_ms: int = 500,
    enable_hotkey: bool = True,
) -> int:
    """Start the background capture daemon and Alt+Space Spotlight popup bar."""
    ui_conn = init_db(db_path)
    ui_active_event = threading.Event()
    daemon = CaptureDaemon(
        db_path,
        config=config,
        poll_interval_s=max(0.05, poll_ms / 1000.0),
        on_tick=_make_live_tick_logger(),
        ui_active_event=ui_active_event,
    )
    daemon.start()
    try:
        searcher = HybridSearcher(
            ui_conn,
            config=config.recall,
            indexing_config=config.indexing,
        )
        scope_label = (
            "Scanning all apps"
            if not config.capture.allowed_apps
            else f"Filtering {len(config.capture.allowed_apps)} app(s)"
        )
        controller = SpotlightController(
            searcher,
            config=config.recall,
            ui_config=config.ui,
            vlm_config=config.vlm,
            scope_label=scope_label,
        )
        app = SpotlightPopupApp(
            controller,
            hotkey=config.recall.hotkey,
            enable_global_hotkey=enable_hotkey,
            ui_config=config.ui,
            ui_active_event=ui_active_event,
        )
        print(
            f"GhostTrace running (hotkey={config.recall.hotkey}, "
            f"vlm_enabled={config.vlm.vlm_enabled}, db={db_path}). Press Ctrl+C to stop."
        )
        app.run()
    except KeyboardInterrupt:
        pass
    finally:
        daemon.stop()
        ui_conn.close()
    return 0


def cmd_debug_url(*, delay_s: float = 3.0) -> int:
    """Wait briefly, inspect foreground window via UIA + SourceResolver, and print diagnostics."""
    if delay_s > 0:
        print(f"Switch to your target window... inspecting in {delay_s:.1f}s", flush=True)
        time.sleep(delay_s)
    with _windows_com_context():
        ctx = WindowsUIAProvider().inspect_foreground()
    print(f"app_name:       {ctx.app_name}")
    print(f"window_title:   {ctx.window_title}")
    print(f"url_layer:      {ctx.url_layer}")
    print(f"resolver_layer: {ctx.resolver_layer}")
    print(f"source_uri:     {ctx.source_uri}")
    print(f"source_locator: {ctx.source_locator}")
    return 0


def cmd_timeline(
    *,
    db_path: str | Path,
    capture_id: str | None = None,
    before: int = 3,
    after: int = 3,
) -> int:
    """Print the global cross-app Before / Current / After timeline."""
    conn = init_db(db_path)
    try:
        target_id = capture_id
        if not target_id:
            row = conn.execute(
                """
                SELECT capture_id FROM captures
                WHERE is_deleted = 0
                AND LOWER(TRIM(window_title)) NOT IN ('program manager', 'task switching')
                AND NOT (LOWER(TRIM(app_name)) = 'explorer.exe' AND TRIM(window_title) = '')
                ORDER BY captured_at_ms DESC, rowid DESC
                LIMIT 1
                """
            ).fetchone()
            if row is None:
                print("No captures found.")
                return 0
            target_id = str(row["capture_id"])

        window = get_global_timeline_window(conn, target_id, before=before, after=after)
        if window is None:
            print(f"Capture '{target_id}' not found.")
            return 1

        if window.before:
            print("BEFORE:")
            for item in window.before:
                print(
                    f"  {item.relative_delta:>7} | {format_short_clock(item.captured_at_ms):>8} | "
                    f"{item.friendly_app:<12} | {item.window_title} ({item.capture_id})"
                )
        cur = window.current
        print("CURRENT:")
        print(
            f"  {'● 0s':>7} | {format_short_clock(cur.captured_at_ms):>8} | "
            f"{cur.friendly_app:<12} | {cur.window_title} ({cur.capture_id})"
        )
        if window.after:
            print("AFTER:")
            for item in window.after:
                print(
                    f"  {item.relative_delta:>7} | {format_short_clock(item.captured_at_ms):>8} | "
                    f"{item.friendly_app:<12} | {item.window_title} ({item.capture_id})"
                )
        return 0
    finally:
        conn.close()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ghosttrace",
        description="GhostTrace zero-disk local desktop activity memory CLI.",
    )
    parser.add_argument("--config", default=None, help="Path to TOML configuration file.")
    parser.add_argument("--db", default=None, help="Override SQLite database path.")

    sub = parser.add_subparsers(dest="command", required=True)

    run_p = sub.add_parser("run", help="Start background capture daemon + Alt+Space Spotlight UI.")
    run_p.add_argument("--poll-ms", type=int, default=500, help="Daemon poll interval in ms.")
    run_p.add_argument(
        "--no-hotkey",
        action="store_true",
        help="Disable global Win32 RegisterHotKey registration.",
    )

    search_p = sub.add_parser("search", help="Run instant terminal hybrid search.")
    search_p.add_argument("query", help="Search query string.")
    search_p.add_argument(
        "--neighbors",
        action="store_true",
        help="Expand temporal t-1 and t+1 neighbor captures.",
    )
    search_p.add_argument("--limit", type=int, default=None, help="Max results to return.")
    search_p.add_argument(
        "--window-minutes",
        type=int,
        choices=[30, 120, 1440],
        default=30,
        help="Time window in minutes for targeted temporal queries (30, 120, or 1440).",
    )

    sub.add_parser("stats", help="Show DB size, row counts, and zero-disk image verification.")

    purge_p = sub.add_parser("purge", help="Delete stored memories from SQLite.")
    purge_group = purge_p.add_mutually_exclusive_group(required=True)
    purge_group.add_argument("--all", action="store_true", help="Delete all sessions/captures/chunks.")
    purge_group.add_argument("--capture-id", help="Delete a specific capture_id and its chunks.")

    debug_p = sub.add_parser("debug-url", help="Inspect active foreground window and source/URL resolution.")
    debug_p.add_argument("--delay", type=float, default=3.0, help="Delay in seconds before inspecting.")

    debug_src_p = sub.add_parser("debug-source", help="Alias for debug-url: inspect universal source resolution.")
    debug_src_p.add_argument("--delay", type=float, default=3.0, help="Delay in seconds before inspecting.")

    tl_p = sub.add_parser("timeline", help="Show global cross-app Before / Current / After timeline.")
    tl_group = tl_p.add_mutually_exclusive_group()
    tl_group.add_argument("--latest", action="store_true", help="Center timeline on the latest capture (default).")
    tl_group.add_argument("--id", dest="capture_id", help="Center timeline on a specific capture_id.")
    tl_p.add_argument("--before", type=int, default=3, help="Number of earlier events to display.")
    tl_p.add_argument("--after", type=int, default=3, help="Number of later events to display.")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    cfg, db_path = _resolve_runtime_config(config_path=args.config, db_path=args.db)

    if args.command == "run":
        return cmd_run(
            db_path=db_path,
            config=cfg,
            poll_ms=args.poll_ms,
            enable_hotkey=not args.no_hotkey,
        )
    if args.command == "search":
        return cmd_search(
            args.query,
            db_path=db_path,
            config=cfg,
            expand_neighbors=args.neighbors,
            limit=args.limit,
            window_minutes=args.window_minutes,
        )
    if args.command == "stats":
        return cmd_stats(db_path=db_path, config=cfg)
    if args.command == "purge":
        return cmd_purge(
            db_path=db_path,
            purge_all=args.all,
            capture_id=args.capture_id,
        )
    if args.command in {"debug-url", "debug-source"}:
        return cmd_debug_url(delay_s=args.delay)
    if args.command == "timeline":
        return cmd_timeline(
            db_path=db_path,
            capture_id=args.capture_id,
            before=args.before,
            after=args.after,
        )
    return 1
