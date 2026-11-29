"""Unit and integration tests for Lean Milestone 4: allowlist, vlm_enabled, source_jump, UI controller, daemon, and CLI."""

from __future__ import annotations

import ctypes
import sys
import time
from types import ModuleType

import numpy as np

from ghosttrace.capture.ram_capture import CapturedFrame
from ghosttrace.cli import main as cli_main
from ghosttrace.config import IndexingConfig, load_config
from ghosttrace.daemon import CaptureDaemon
from ghosttrace.extractors.uia_windows import UIAContext
from ghosttrace.extractors.vlm_runner import VisionPayload
from ghosttrace.pipeline import IngestionPipeline
from ghosttrace.recall.hybrid_search import HybridSearcher
from ghosttrace.recall.source_jump import execute_jump, resolve_jump_target
from ghosttrace.schemas import CaptureRecord
from ghosttrace.storage.db import init_db
from ghosttrace.storage.indexer import (
    CaptureIndexer,
    FastEmbedTextEmbedder,
    HashProjectionEmbedder,
    create_embedder,
)
from ghosttrace.storage.session_tracker import SessionTracker
from ghosttrace.ui.hotkey_bar import (
    MOD_ALT,
    MOD_NOREPEAT,
    WM_HOTKEY,
    SpotlightController,
    WindowsHotkeyListener,
    parse_hotkey_spec,
)


def _make_frame(value: int, ts_ms: int) -> CapturedFrame:
    arr = np.full((64, 64, 3), value, dtype=np.uint8)
    arr[:32, :32, :] = (value + 90) % 256
    return CapturedFrame(rgb_array=arr, width=64, height=64, captured_at_ms=ts_ms)


class _FrameProviderStub:
    def __init__(self, frame: CapturedFrame) -> None:
        self.frame = frame

    def capture_frame(self, timestamp_ms: int | None = None) -> CapturedFrame:
        ts = timestamp_ms if timestamp_ms is not None else self.frame.captured_at_ms
        return CapturedFrame(
            rgb_array=self.frame.rgb_array.copy(),  # type: ignore[union-attr]
            width=self.frame.width,
            height=self.frame.height,
            captured_at_ms=ts,
        )


class _UIAStub:
    def __init__(self, ctx: UIAContext) -> None:
        self.ctx = ctx

    def inspect_foreground(self) -> UIAContext:
        return self.ctx


class _OCRStub:
    def __init__(self, text: str) -> None:
        self.text = text

    def recognize(self, frame: CapturedFrame) -> str:
        return self.text


class _SpyVLM:
    def __init__(self) -> None:
        self.called = False

    def extract(self, frame: CapturedFrame, uia: UIAContext, ocr_text: str = "") -> VisionPayload:
        self.called = True
        return VisionPayload(
            screen_type="diagram",
            visual_summary="Should not be called when vlm_enabled=False",
        )


def test_default_vlm_disabled_and_allowed_apps_filtering(tmp_path) -> None:
    db_path = tmp_path / "mvp.sqlite3"
    conn = init_db(db_path)
    try:
        cfg = load_config(db_path_override=db_path)
        assert cfg.vlm.vlm_enabled is False
        assert cfg.recall.hotkey == "alt+space"
        assert cfg.recall.top_k == 5
        assert cfg.recall.expand_neighbors is True
        assert "chrome.exe" in cfg.capture.allowed_apps

        frame = _make_frame(50, 0)
        spy_vlm = _SpyVLM()
        uia_stub = _UIAStub(
            UIAContext(
                app_name="discord.exe",  # Not in default allowed_apps
                window_title="General Chat",
                ui_text="Hello team",
            )
        )
        pipeline = IngestionPipeline(
            conn,
            config=cfg,
            frame_provider=_FrameProviderStub(frame),
            uia_provider=uia_stub,
            ocr_provider=_OCRStub("OCR fallback text"),
            vlm_extractor=spy_vlm,
        )

        res_blocked = pipeline.tick(timestamp_ms=0)
        assert res_blocked.status == "filtered_app"
        assert res_blocked.frame_wiped is True

        # Switch to allowlisted app with visual-semantic title (Excalidraw); VLM remains bypassed!
        uia_stub.ctx = UIAContext(
            app_name="chrome.exe",
            window_title="Architecture - Excalidraw",
            source_uri="https://excalidraw.com/#room=1",
            ui_text="Canvas",
        )
        assert pipeline.tick(timestamp_ms=100).status == "debounced"
        res_indexed = pipeline.tick(timestamp_ms=1900)
        assert res_indexed.status == "indexed"
        assert res_indexed.ocr_ran is True
        assert res_indexed.vlm_ran is False
        assert res_indexed.extraction_route == "uia+ocr"
        assert spy_vlm.called is False

        # Empty allowed_apps permits any app
        cfg.capture.allowed_apps = []
        uia_stub.ctx = UIAContext(
            app_name="obsidian.exe",
            window_title="Daily Notes",
            ui_text="A" * 120,
        )
        arr2 = np.zeros((64, 64, 3), dtype=np.uint8)
        arr2[:, :32, :] = 255
        pipeline.frame_provider = _FrameProviderStub(
            CapturedFrame(rgb_array=arr2, width=64, height=64, captured_at_ms=5000)
        )
        assert pipeline.tick(timestamp_ms=5000).status == "debounced"
        res_any = pipeline.tick(timestamp_ms=6800)
        assert res_any.status == "indexed"
        assert res_any.extraction_route == "uia"
    finally:
        conn.close()


def test_source_jump_resolution_and_mocked_execution() -> None:
    opened_urls: list[str] = []
    opened_files: list[str] = []

    # Standard web URL
    act_web = resolve_jump_target("https://docs.python.org/3/library/sqlite3.html", None)
    assert act_web.kind == "web_url"
    assert act_web.target == "https://docs.python.org/3/library/sqlite3.html"
    assert execute_jump(act_web, url_opener=opened_urls.append) is True
    assert opened_urls == ["https://docs.python.org/3/library/sqlite3.html"]

    # YouTube URL + t=125s locator
    act_yt = resolve_jump_target("https://www.youtube.com/watch?v=dQw4w9WgXcQ", "t=125s")
    assert act_yt.kind == "web_url"
    assert act_yt.target == "https://www.youtube.com/watch?v=dQw4w9WgXcQ&t=125s"
    assert execute_jump(act_yt, url_opener=opened_urls.append) is True
    assert opened_urls[-1].endswith("&t=125s")

    # Local file:// URI + slide=14
    act_ppt = resolve_jump_target("file:///C:/Users/admin/deck.pptx", "slide=14")
    assert act_ppt.kind == "local_file"
    assert act_ppt.target is not None
    assert act_ppt.target.endswith("deck.pptx")
    assert "Slide 14" in act_ppt.display_hint
    assert execute_jump(act_ppt, file_opener=opened_files.append) is True
    assert opened_files == [act_ppt.target]

    # Missing URI -> safe no-op
    act_none = resolve_jump_target(None, None)
    assert act_none.kind == "none"
    assert act_none.target is None
    assert execute_jump(act_none, url_opener=opened_urls.append, file_opener=opened_files.append) is False


def test_spotlight_controller_and_mock_win32_hotkey_listener(tmp_path) -> None:
    db_path = tmp_path / "spotlight.sqlite3"
    conn = init_db(db_path)
    try:
        tracker = SessionTracker(conn)
        indexer = CaptureIndexer(conn)
        t0 = 1_700_000_000_000
        sess = tracker.get_or_create_session("chrome.exe", "SQLite WAL", t0, topic_hint="WAL research")
        indexer.index_capture(
            CaptureRecord(
                capture_id="cap_spot_1",
                session_id=sess.session_id,
                captured_at_ms=t0,
                app_name="chrome.exe",
                window_title="Write-Ahead Logging",
                source_uri="https://sqlite.org/wal.html",
                extraction_route="uia",
                session_topic_snap=sess.session_topic,
            ),
            ui_text="PRAGMA journal_mode = WAL enables concurrent readers and writers.",
        )

        jumped: list[str] = []
        controller = SpotlightController(
            HybridSearcher(conn),
            jump_executor=lambda act: jumped.append(act.target or "") or True,
        )
        entries = controller.search("concurrent readers")
        assert len(entries) == 1
        header, detail = entries[0].format_lines()
        assert "chrome.exe" in header
        assert "https://sqlite.org/wal.html" in detail
        assert controller.activate(entries[0]) is True
        assert jumped == ["https://sqlite.org/wal.html"]
    finally:
        conn.close()

    # Hotkey parser & mocked Win32 RegisterHotKey listener
    mods, vk = parse_hotkey_spec("alt+space")
    assert mods == (MOD_ALT | MOD_NOREPEAT)
    assert vk == 0x20

    class _FakeUser32:
        def __init__(self) -> None:
            self.registered_args = None
            self.unregistered = False
            self.sent_hotkey = False

        def RegisterHotKey(self, hwnd, hotkey_id, fsModifiers, vk_code):
            self.registered_args = (hwnd, hotkey_id, fsModifiers, vk_code)
            return 1

        def PeekMessageW(self, msg_ptr, hwnd, fmin, fmax, remove):
            if not self.sent_hotkey:
                self.sent_hotkey = True
                msg = ctypes.cast(msg_ptr, ctypes.POINTER(ctypes.c_ubyte * 64))
                # Populate via ctypes structure attributes on underlying buffer
                from ghosttrace.ui.hotkey_bar import _MSG

                typed = ctypes.cast(msg_ptr, ctypes.POINTER(_MSG)).contents
                typed.message = WM_HOTKEY
                typed.wParam = 1
                return 1
            return 0

        def UnregisterHotKey(self, hwnd, hotkey_id):
            self.unregistered = True
            return 1

    triggered = []
    fake_u32 = _FakeUser32()
    listener = WindowsHotkeyListener(
        "alt+space",
        on_trigger=lambda: triggered.append(True),
        user32=fake_u32,
    )
    assert listener.start() is True
    deadline = time.time() + 1.0
    while not triggered and time.time() < deadline:
        time.sleep(0.01)
    listener.stop()
    assert len(triggered) >= 1
    assert fake_u32.unregistered is True


def test_capture_daemon_pause_resume_and_shutdown(tmp_path) -> None:
    db_path = tmp_path / "daemon.sqlite3"
    cfg = load_config(db_path_override=db_path)
    cfg.capture.settle_debounce_ms = 0

    def _factory(conn, config):
        return IngestionPipeline(
            conn,
            config=config,
            frame_provider=_FrameProviderStub(_make_frame(80, 1000)),
            uia_provider=_UIAStub(
                UIAContext(
                    app_name="code.exe",
                    window_title="daemon.py",
                    ui_text="class CaptureDaemon: " + ("x" * 100),
                )
            ),
        )

    daemon = CaptureDaemon(
        db_path,
        config=cfg,
        poll_interval_s=0.02,
        pipeline_factory=_factory,
    )
    daemon.start()
    deadline = time.time() + 2.0
    while daemon.tick_count < 2 and time.time() < deadline:
        time.sleep(0.02)
    assert daemon.tick_count >= 2

    daemon.pause()
    assert daemon.is_paused is True
    paused_ticks = daemon.tick_count
    time.sleep(0.08)
    assert daemon.tick_count <= paused_ticks + 1

    daemon.resume()
    assert daemon.is_paused is False
    daemon.stop(timeout=2.0)
    assert daemon.is_running is False


def test_cli_search_stats_and_purge(tmp_path, capsys) -> None:
    db_path = tmp_path / "cli.sqlite3"
    conn = init_db(db_path)
    try:
        tracker = SessionTracker(conn)
        indexer = CaptureIndexer(conn)
        t0 = 1_700_000_000_000
        sess = tracker.get_or_create_session("code.exe", "cli.py", t0, topic_hint="GhostTrace CLI")

        indexer.index_capture(
            CaptureRecord(
                capture_id="cap_cli_1",
                session_id=sess.session_id,
                captured_at_ms=t0,
                app_name="code.exe",
                window_title="cli.py",
                source_uri="file:///d:/traceback/src/ghosttrace/cli.py",
                extraction_route="uia",
                session_topic_snap=sess.session_topic,
            ),
            ui_text="Implementing argparse search stats and purge commands",
            skip_duplicates=False,
        )
        indexer.index_capture(
            CaptureRecord(
                capture_id="cap_cli_2",
                session_id=sess.session_id,
                captured_at_ms=t0 + 2_000,
                app_name="chrome.exe",
                window_title="GhostTrace Video Walkthrough",
                source_uri="https://www.youtube.com/watch?v=xyz123",
                source_locator="t=342s",
                extraction_route="uia",
                session_topic_snap=sess.session_topic,
            ),
            ui_text="Demoing Alt+Space Spotlight bar with source jump",
            skip_duplicates=False,
        )
    finally:
        conn.close()

    # Search with --neighbors
    rc_search = cli_main(["--db", str(db_path), "search", "Spotlight", "--neighbors"])
    assert rc_search == 0
    out_search = capsys.readouterr().out
    assert "GhostTrace Video Walkthrough" in out_search
    assert "https://www.youtube.com/watch?v=xyz123&t=342s" in out_search
    assert "t-1:" in out_search

    # Stats confirms counts and 0 raw images on disk
    rc_stats = cli_main(["--db", str(db_path), "stats"])
    assert rc_stats == 0
    out_stats = capsys.readouterr().out
    assert "Sessions:       1" in out_stats
    assert "Captures:       2" in out_stats
    assert "Embedder:" in out_stats
    assert "Raw Images" in out_stats
    assert "zero-disk verified: True" in out_stats

    # Purge single capture
    rc_purge_one = cli_main(["--db", str(db_path), "purge", "--capture-id", "cap_cli_1"])
    assert rc_purge_one == 0
    assert "Purged capture 'cap_cli_1'" in capsys.readouterr().out

    # Purge all remaining
    rc_purge_all = cli_main(["--db", str(db_path), "purge", "--all"])
    assert rc_purge_all == 0
    assert "Purged all memories:" in capsys.readouterr().out

    rc_empty_search = cli_main(["--db", str(db_path), "search", "Spotlight"])
    assert rc_empty_search == 0
    assert "No matching memories found." in capsys.readouterr().out


def test_create_embedder_fastembed_mock_fallback_and_mixed_dim_search(tmp_path, monkeypatch) -> None:
    cfg = load_config()
    assert cfg.indexing.embedding_backend == "fastembed"
    assert cfg.indexing.embedding_model == "sentence-transformers/all-MiniLM-L6-v2"
    assert cfg.indexing.embedding_cache_dir == "D:/GhostTraceModels"

    # Without fastembed installed, create_embedder falls back gracefully to HashProjectionEmbedder
    fallback = create_embedder(cfg)
    assert isinstance(fallback, HashProjectionEmbedder)
    assert fallback.dim == cfg.indexing.embedding_dim

    # With fastembed mocked, create_embedder instantiates FastEmbedTextEmbedder with Drive D cache_dir
    init_calls: list[dict] = []

    class _FakeTextEmbedding:
        def __init__(self, *, model_name: str, cache_dir: str | None = None) -> None:
            init_calls.append({"model_name": model_name, "cache_dir": cache_dir})

        def embed(self, texts: list[str]):
            for text in texts:
                vec = np.zeros(384, dtype=np.float32)
                if "kubernetes" in text.lower() or "pod" in text.lower():
                    vec[0] = 1.0
                else:
                    vec[1] = 1.0
                yield vec

    fake_mod = ModuleType("fastembed")
    fake_mod.TextEmbedding = _FakeTextEmbedding  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "fastembed", fake_mod)

    fe = create_embedder(cfg)
    assert isinstance(fe, FastEmbedTextEmbedder)
    assert fe.dim == 384
    assert init_calls == [
        {
            "model_name": "sentence-transformers/all-MiniLM-L6-v2",
            "cache_dir": "D:/GhostTraceModels",
        }
    ]

    # Store mixed-dimension chunks (128-dim hash + 384-dim fastembed) and verify hybrid search safety
    db_path = tmp_path / "mixed_dims.sqlite3"
    conn = init_db(db_path)
    try:
        tracker = SessionTracker(conn)
        t0 = 1_700_000_000_000
        sess = tracker.get_or_create_session("code.exe", "k8s.yaml", t0)

        hash_indexer = CaptureIndexer(
            conn,
            embedder=HashProjectionEmbedder(dim=128),
            config=IndexingConfig(embedding_backend="hash", embedding_dim=128),
        )
        hash_indexer.index_capture(
            CaptureRecord(
                capture_id="cap_hash_128",
                session_id=sess.session_id,
                captured_at_ms=t0,
                app_name="code.exe",
                window_title="notes.md",
                extraction_route="uia",
            ),
            ui_text="Legacy 128-dim chunk mentioning container orchestration",
            skip_duplicates=False,
        )

        fe_indexer = CaptureIndexer(conn, embedder=fe)
        fe_indexer.index_capture(
            CaptureRecord(
                capture_id="cap_fe_384",
                session_id=sess.session_id,
                captured_at_ms=t0 + 1_000,
                app_name="code.exe",
                window_title="deployment.yaml",
                extraction_route="uia",
            ),
            ui_text="Inspecting kubernetes cluster rollout status",
            skip_duplicates=False,
        )

        dims = {
            row["capture_id"]: row["embedding_dim"]
            for row in conn.execute("SELECT capture_id, embedding_dim FROM chunks").fetchall()
        }
        assert dims["cap_hash_128"] == 128
        assert dims["cap_fe_384"] == 384

        # Query with 384-dim FastEmbed: skips 128-dim vector cleanly without error and finds semantic match
        searcher = HybridSearcher(conn, embedder=fe)
        hits = searcher.search("pod")
        assert len(hits) == 1
        assert hits[0].capture.capture_id == "cap_fe_384"

        # BM25 still matches 128-dim chunk safely alongside 384-dim query embedder
        bm25_hits = searcher.search("orchestration")
        assert len(bm25_hits) == 1
        assert bm25_hits[0].capture.capture_id == "cap_hash_128"
        assert bm25_hits[0].matched_chunks[0].vector_rank is None
    finally:
        conn.close()
