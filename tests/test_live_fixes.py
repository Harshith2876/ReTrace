"""Regression tests for Windows live-run fixes: allowlist, indexing metadata, logging, and partial search."""

from __future__ import annotations

import os

import numpy as np

from ghosttrace.capture.ram_capture import CapturedFrame
from ghosttrace.cli import _make_live_tick_logger
from ghosttrace.config import load_config
from ghosttrace.extractors.uia_windows import UIAContext, WindowsUIAProvider
from ghosttrace.pipeline import IngestionPipeline, TickResult
from ghosttrace.recall.hybrid_search import HybridSearcher
from ghosttrace.schemas import CaptureRecord
from ghosttrace.storage.db import init_db
from ghosttrace.storage.indexer import CaptureIndexer
from ghosttrace.storage.session_tracker import SessionTracker
from ghosttrace.ui.hotkey_bar import SpotlightController


def _make_frame(value: int, ts_ms: int) -> CapturedFrame:
    arr = np.full((64, 64, 3), value, dtype=np.uint8)
    arr[:32, :32, :] = (value + 75) % 256
    return CapturedFrame(rgb_array=arr, width=64, height=64, captured_at_ms=ts_ms)


def test_allowlist_case_insensitive_and_metadata_always_indexed(tmp_path) -> None:
    db_path = tmp_path / "live_fixes.sqlite3"
    conn = init_db(db_path)
    try:
        cfg = load_config(db_path_override=db_path)
        cfg.capture.settle_debounce_ms = 0
        cfg.capture.allowed_apps = ["Google Chrome", "CODE.EXE"]

        class _FrameStub:
            def capture_frame(self, timestamp_ms: int | None = None) -> CapturedFrame:
                return _make_frame(40, timestamp_ms or 1000)

        class _UIAStub:
            def __init__(self, ctx: UIAContext) -> None:
                self.ctx = ctx

            def inspect_foreground(self) -> UIAContext:
                return self.ctx

        class _EmptyOCR:
            def recognize(self, frame: CapturedFrame) -> str:
                return ""

        uia_stub = _UIAStub(
            UIAContext(
                app_name="chrome.exe",
                window_title="Release Notes",
                ui_text="",
            )
        )
        pipeline = IngestionPipeline(
            conn,
            config=cfg,
            frame_provider=_FrameStub(),
            uia_provider=uia_stub,
            ocr_provider=_EmptyOCR(),
        )

        # First frame observes initial state; second settles and indexes with app_name + window_title
        assert pipeline.tick(timestamp_ms=100).status == "debounced"
        res = pipeline.tick(timestamp_ms=200)
        assert res.status == "indexed"
        assert res.app_name == "chrome.exe"
        assert res.window_title == "Release Notes"
        assert res.ocr_ran is True
        assert res.chunk_count >= 1

        # Partial single-word search matches app_name and window_title
        searcher = HybridSearcher(conn, embedder=pipeline.indexer.embedder)
        assert len(searcher.search("chrome")) == 1
        assert len(searcher.search("Relea")) == 1
    finally:
        conn.close()


def test_resolve_process_name_current_pid_is_lowercase_exe() -> None:
    win32_name = WindowsUIAProvider._query_process_name_win32(os.getpid())
    assert win32_name is not None
    assert win32_name.endswith(".exe")
    assert win32_name == win32_name.lower()

    name = WindowsUIAProvider._resolve_process_name(os.getpid())
    assert name.endswith(".exe")
    assert name == name.lower()


def test_unknown_app_title_allowlist_fallback_and_spotlight_self_filter(tmp_path) -> None:
    db_path = tmp_path / "fallback.sqlite3"
    conn = init_db(db_path)
    try:
        cfg = load_config(db_path_override=db_path)
        cfg.capture.settle_debounce_ms = 0
        cfg.capture.allowed_apps = ["chrome.exe"]

        class _FrameStub:
            def capture_frame(self, timestamp_ms: int | None = None) -> CapturedFrame:
                return _make_frame(55, timestamp_ms or 1000)

        class _UIAStub:
            def __init__(self, ctx: UIAContext) -> None:
                self.ctx = ctx

            def inspect_foreground(self) -> UIAContext:
                return self.ctx

        class _EmptyOCR:
            def recognize(self, frame: CapturedFrame) -> str:
                return ""

        uia_stub = _UIAStub(
            UIAContext(
                app_name="unknown",
                window_title="Architecture - Google Chrome",
                ui_text="A" * 100,
            )
        )
        pipeline = IngestionPipeline(
            conn,
            config=cfg,
            frame_provider=_FrameStub(),
            uia_provider=uia_stub,
            ocr_provider=_EmptyOCR(),
        )

        # Fallback title cue ("Google Chrome") passes allowlist even if app_name == "unknown"
        assert pipeline.tick(timestamp_ms=100).status == "debounced"
        assert pipeline.tick(timestamp_ms=200).status == "indexed"

        # GhostTrace's own Spotlight popup is always skipped even if allowed_apps is empty
        cfg.capture.allowed_apps = []
        uia_stub.ctx = UIAContext(
            app_name="python.exe",
            window_title="GhostTrace Recall",
            ui_text="Search",
        )
        res_self = pipeline.tick(timestamp_ms=300)
        assert res_self.status == "filtered_app"
        assert "Spotlight" in res_self.reason
    finally:
        conn.close()


def test_live_tick_logger_prints_captured_and_throttled_skipped(capsys) -> None:
    logger = _make_live_tick_logger(skip_interval_s=10.0)
    logger(
        TickResult(
            status="debounced",
            reason="Settling (500ms < 1800ms).",
            app_name="code.exe",
            window_title="daemon.py",
        )
    )
    logger(
        TickResult(
            status="debounced",
            reason="Settling (1000ms < 1800ms).",
            app_name="code.exe",
            window_title="daemon.py",
        )
    )
    logger(
        TickResult(
            status="indexed",
            reason="ok",
            app_name="code.exe",
            window_title="daemon.py",
            chunk_count=3,
        )
    )

    out_lines = [line for line in capsys.readouterr().out.strip().splitlines() if line]
    assert len(out_lines) == 2
    assert out_lines[0].startswith("[SKIPPED] reason=debounced")
    assert "app=code.exe" in out_lines[0]
    assert out_lines[1] == "[CAPTURED] app=code.exe title='daemon.py' url=none chunks=3"


def test_hybrid_search_partial_app_and_spotlight_capture_count(tmp_path) -> None:
    conn = init_db(tmp_path / "partial.sqlite3")
    try:
        searcher = HybridSearcher(conn)
        controller = SpotlightController(searcher)
        assert controller.capture_count() == 0

        tracker = SessionTracker(conn)
        indexer = CaptureIndexer(conn, embedder=searcher.embedder)
        t0 = 1_700_000_000_000
        sess = tracker.get_or_create_session("windowsterminal.exe", "PowerShell", t0)
        indexer.index_capture(
            CaptureRecord(
                capture_id="cap_term_1",
                session_id=sess.session_id,
                captured_at_ms=t0,
                app_name="windowsterminal.exe",
                window_title="PowerShell",
                extraction_route="uia",
            ),
            ui_text="Running pytest suite",
            skip_duplicates=False,
        )

        assert controller.capture_count() == 1
        hits = searcher.search("terminal")
        assert len(hits) == 1
        assert hits[0].capture.capture_id == "cap_term_1"
    finally:
        conn.close()


def test_daemon_survives_tick_exception_and_logs_error(tmp_path, capsys) -> None:
    import time
    from ghosttrace.daemon import CaptureDaemon

    db_path = tmp_path / "err_daemon.sqlite3"
    cfg = load_config(db_path_override=db_path)

    class _FlakyPipeline:
        def __init__(self) -> None:
            self.calls = 0

        def tick(self) -> TickResult:
            self.calls += 1
            if self.calls == 1:
                raise RuntimeError("transient COM glitch")
            return TickResult(
                status="debounced",
                reason="Initial frame observed",
                app_name="chrome.exe",
                window_title="Test",
            )

    daemon = CaptureDaemon(
        db_path,
        config=cfg,
        poll_interval_s=0.02,
        pipeline_factory=lambda _c, _cfg: _FlakyPipeline(),  # type: ignore[arg-type,return-value]
    )
    daemon.start()
    deadline = time.time() + 2.0
    while daemon.tick_count < 1 and time.time() < deadline:
        time.sleep(0.02)
    daemon.stop(timeout=2.0)

    assert daemon.tick_count >= 1
    out = capsys.readouterr().out
    assert "[ERROR] tick failed: transient COM glitch" in out


def test_bypass_flags_allow_media_and_coupons_when_enabled(tmp_path) -> None:
    db_path = tmp_path / "bypass.sqlite3"
    conn = init_db(db_path)
    try:
        cfg = load_config(db_path_override=db_path)
        cfg.capture.settle_debounce_ms = 0
        assert cfg.capture.bypass_media_filter is False
        assert cfg.privacy.bypass_privacy_gate is False
        cfg.capture.bypass_media_filter = True
        cfg.privacy.bypass_privacy_gate = True

        class _FrameStub:
            def capture_frame(self, timestamp_ms: int | None = None) -> CapturedFrame:
                return _make_frame(30, timestamp_ms or 1000)

        class _UIAStub:
            def inspect_foreground(self) -> UIAContext:
                return UIAContext(
                    app_name="chrome.exe",
                    window_title="YouTube - Tutorial (Incognito)",
                    source_uri="https://www.youtube.com/watch?v=abc",
                    ui_text="Use coupon MYNTRASAVE and API_KEY=sk-proj-abc123def456ghi789jkl012mno",
                    is_fullscreen=True,
                )

        pipeline = IngestionPipeline(
            conn,
            config=cfg,
            frame_provider=_FrameStub(),
            uia_provider=_UIAStub(),
        )
        assert pipeline.tick(timestamp_ms=100).status == "debounced"
        res = pipeline.tick(timestamp_ms=200)
        assert res.status == "indexed"
    finally:
        conn.close()
