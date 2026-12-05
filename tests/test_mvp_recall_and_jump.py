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
        assert cfg.vlm.vlm_enabled is True
        assert cfg.vlm.vlm_model == "hf.co/ggml-org/SmolVLM2-256M-Video-Instruct-GGUF:Q8_0"
        assert cfg.vlm.vlm_max_dim == 512
        assert cfg.vlm.vlm_max_calls_per_min == 5
        assert cfg.vlm.vlm_timeout_sec == 25.0
        assert cfg.vlm.vlm_pause_on_battery is False
        assert cfg.vlm.vlm_pause_on_low_battery is True
        assert cfg.vlm.vlm_low_battery_percent == 30
        assert cfg.vlm.vlm_max_calls_per_min_battery == 2
        cfg.vlm.vlm_enabled = False
        assert cfg.recall.hotkey == "alt+space"
        assert cfg.recall.top_k == 5
        assert cfg.recall.expand_neighbors is True
        # Default config captures all apps with media and privacy filters enabled
        assert cfg.capture.allowed_apps == []
        assert cfg.capture.bypass_media_filter is False
        assert cfg.privacy.bypass_privacy_gate is False

        # Enable explicit app allowlist to test Stage 0 filtering
        cfg.capture.allowed_apps = ["chrome.exe", "code.exe"]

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


def test_chromium_url_normalization_and_source_jump() -> None:
    from ghosttrace.extractors.uia_windows import (
        clean_ui_text_lines,
        normalize_browser_url,
        normalize_source_metadata,
    )

    # Scheme-less domain/path is normalized with https://
    assert (
        normalize_browser_url("github.com/Harshith2876/Traceback")
        == "https://github.com/Harshith2876/Traceback"
    )
    assert (
        normalize_browser_url("myntra.com/shirts/roadster-shirt/1234/buy")
        == "https://myntra.com/shirts/roadster-shirt/1234/buy"
    )
    assert normalize_browser_url("C:/Users/admin/notes.txt") == "file:///C:/Users/admin/notes.txt"
    # Internal browser pages are ignored
    assert normalize_browser_url("chrome://settings") is None
    assert normalize_browser_url("edge://flags") is None

    # Noisy taskbar clock/input and browser chrome tokens are stripped cleanly
    cleaned = clean_ui_text_lines(
        ["New Tab", "Address and search bar", "ENG IN 4:59 PM 11/30/2026", "Product Details"],
        is_browser=True,
    )
    assert cleaned == "Product Details"

    uri, _ = normalize_source_metadata(
        "Harshith2876/Traceback - Google Chrome",
        raw_uri="github.com/Harshith2876/Traceback",
    )
    assert uri == "https://github.com/Harshith2876/Traceback"

    opened_urls: list[str] = []
    act = resolve_jump_target(uri, None)
    assert act.kind == "web_url"
    assert act.target == "https://github.com/Harshith2876/Traceback"
    assert execute_jump(act, url_opener=opened_urls.append) is True
    assert opened_urls == ["https://github.com/Harshith2876/Traceback"]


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
        assert "Chrome" in header
        assert "Write-Ahead Logging" in header
        assert "sqlite.org/wal.html" in detail
        assert entries[0].friendly_app == "Chrome"
        assert entries[0].short_link == "↗ sqlite.org/wal.html"
        assert entries[0].source_uri == "https://sqlite.org/wal.html"
        assert "concurrent readers" in entries[0].full_text
        assert controller.activate(entries[0]) is True
        assert jumped == ["https://sqlite.org/wal.html"]

        # Verify headless formatting helpers
        from ghosttrace.ui.hotkey_bar import (
            format_card_time,
            friendly_app_name,
            shorten_source_link,
        )

        assert friendly_app_name("code.exe") == "VS Code"
        assert friendly_app_name("windowsterminal.exe") == "Terminal"
        assert " • " in format_card_time(t0)
        assert shorten_source_link(resolve_jump_target(None, None)) == "No link"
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


def test_three_layer_browser_url_extraction() -> None:
    from ghosttrace.extractors.uia_windows import (
        WindowsUIAProvider,
        extract_url_from_text_fallback,
    )

    class _ValuePat:
        def __init__(self, value: str) -> None:
            self.Value = value

    class _FakeCtrl:
        def __init__(self, value: str | None, *, exists: bool = True) -> None:
            self._value = value
            self._exists = exists

        def Exists(self, _wait: float = 0.0, _interval: float = 0.0) -> bool:
            return self._exists

        def GetValuePattern(self):
            return _ValuePat(self._value or "")

    # Layer 1: DocumentControl ValuePattern returns https:// URL directly
    class _WinLayer1:
        def DocumentControl(self, **_kwargs):
            return _FakeCtrl("https://www.myntra.com/shirts/roadster/123/buy")

        def EditControl(self, **_kwargs):
            return _FakeCtrl(None, exists=False)

    url1, layer1 = WindowsUIAProvider._extract_browser_url_layers_1_2(_WinLayer1())
    assert url1 == "https://www.myntra.com/shirts/roadster/123/buy"
    assert layer1 == "layer1_document"

    # Layer 2: DocumentControl misses, Omnibox EditControl returns scheme-less domain/path
    class _WinLayer2:
        def DocumentControl(self, **_kwargs):
            return _FakeCtrl(None, exists=False)

        def EditControl(self, **kwargs):
            if kwargs.get("Name") == "Address and search bar":
                return _FakeCtrl("myntra.com/shirts/roadster/123/buy")
            return _FakeCtrl(None, exists=False)

    url2, layer2 = WindowsUIAProvider._extract_browser_url_layers_1_2(_WinLayer2())
    assert url2 == "https://myntra.com/shirts/roadster/123/buy"
    assert layer2 == "layer2_omnibox"

    # Layer 3: Text/OCR URL fallback extracts and normalizes non-internal domain/path
    url3 = extract_url_from_text_fallback(
        "Best Price: Rs. 359\nmyntra.com/shirts/roadster-shirt/1234/buy\nCoupon: MYNTRASAVE"
    )
    assert url3 == "https://myntra.com/shirts/roadster-shirt/1234/buy"
    assert extract_url_from_text_fallback("chrome://settings/privacy") is None


def test_desktop_program_manager_filtered_and_spotlight_layout_modes(tmp_path) -> None:
    from datetime import datetime
    from ghosttrace.ui.hotkey_bar import (
        clean_display_title,
        compute_spotlight_geometry,
        format_card_time,
    )

    db_path = tmp_path / "shell_filter.sqlite3"
    conn = init_db(db_path)
    try:
        cfg = load_config(db_path_override=db_path)
        pipeline = IngestionPipeline(
            conn,
            config=cfg,
            frame_provider=_FrameProviderStub(_make_frame(50, 1000)),
            uia_provider=_UIAStub(
                UIAContext(
                    app_name="explorer.exe",
                    window_title="Program Manager",
                    ui_text="Desktop",
                )
            ),
        )
        res_prog = pipeline.tick(timestamp_ms=1000)
        assert res_prog.status == "filtered_app"
        assert "desktop shell" in res_prog.reason.lower()

        pipeline.uia_provider = _UIAStub(
            UIAContext(app_name="explorer.exe", window_title="", ui_text="")
        )
        assert pipeline.tick(timestamp_ms=2000).status == "filtered_app"

        pipeline.uia_provider = _UIAStub(
            UIAContext(app_name="explorer.exe", window_title="Task Switching", ui_text="")
        )
        assert pipeline.tick(timestamp_ms=3000).status == "filtered_app"
    finally:
        conn.close()

    # Mode A: 1/4-screen portrait drawer docked to right edge (~30% width x ~94% height)
    dw, dh, dx, dy = compute_spotlight_geometry(2560, 1440, "drawer")
    assert dw == int(2560 * 0.30)
    assert dh == int(1440 * 0.94)
    assert dx > 2560 // 2
    assert dx + dw < 2560
    assert dy >= 0

    # Mode B: Fullscreen workspace (~96% width x ~94% height centered)
    fw, fh, fx, fy = compute_spotlight_geometry(2560, 1440, "fullscreen")
    assert fw == int(2560 * 0.96)
    assert fh == int(1440 * 0.94)
    assert fx == (2560 - fw) // 2
    assert fy == (1440 - fh) // 2

    # Display helpers
    assert clean_display_title("Roadster Shirt - Google Chrome") == "Roadster Shirt"
    ref_dt = datetime(2026, 11, 30, 18, 30, 0)
    assert "Today" in format_card_time(int(ref_dt.timestamp() * 1000), now_dt=ref_dt)

    from ghosttrace.ui.hotkey_bar import (
        clamp_inspector_title,
        format_inspector_topic,
        middle_truncate_link,
    )

    long_title = "Buy Roadster Men Navy Blue Pure Cotton Lounge T-shirt Online at Best Price in India - Special Offer"
    clamped = clamp_inspector_title(long_title, max_chars=70)
    assert len(clamped) <= 70
    assert clamped.endswith("...")

    # Duplicate topic is hidden; distinct topic is shown
    assert format_inspector_topic("Roadster Shirt - Google Chrome", "Roadster Shirt") is None
    assert format_inspector_topic("Shopping Shirts | Winter Sale", "Roadster Shirt") == (
        "Topic: Shopping Shirts | Winter Sale"
    )

    long_url = "https://www.myntra.com/lounge-tshirts/roadster/roadster-men-navy-blue-pure-cotton/37570159/buy"
    trunc = middle_truncate_link(long_url, max_len=48)
    assert trunc.startswith("↗ myntra.com/")
    assert "..." in trunc
    assert trunc.endswith("37570159/buy")
    assert len(trunc) <= 50


def test_daemon_pauses_completely_while_spotlight_ui_active(tmp_path) -> None:
    import threading
    from ghosttrace.ui.hotkey_bar import SpotlightPopupApp

    db_path = tmp_path / "ui_pause.sqlite3"
    cfg = load_config(db_path_override=db_path)
    cfg.capture.settle_debounce_ms = 1800

    ui_active_event = threading.Event()
    ui_active_event.set()

    capture_calls = 0
    created_pipelines: list[IngestionPipeline] = []

    class _CountingFrameProvider:
        def capture_frame(self, timestamp_ms: int | None = None) -> CapturedFrame:
            nonlocal capture_calls
            capture_calls += 1
            return _make_frame(80, timestamp_ms or int(time.time() * 1000))

    def _factory(conn, config):
        pipeline = IngestionPipeline(
            conn,
            config=config,
            frame_provider=_CountingFrameProvider(),
            uia_provider=_UIAStub(
                UIAContext(
                    app_name="code.exe",
                    window_title="daemon.py",
                    ui_text="class CaptureDaemon: " + ("x" * 100),
                )
            ),
        )
        # Pre-seed stale pending state to verify debouncer resets on Spotlight close
        pipeline.debouncer.update("0000000000000000", 1_000)
        assert pipeline.debouncer._pending_since_ms == 1_000
        created_pipelines.append(pipeline)
        return pipeline

    daemon = CaptureDaemon(
        db_path,
        config=cfg,
        poll_interval_s=0.02,
        pipeline_factory=_factory,
        ui_active_event=ui_active_event,
    )
    daemon.start()
    try:
        # While ui_active_event is set, zero mss/frame captures and zero ticks occur
        time.sleep(0.35)
        assert daemon.tick_count == 0
        assert capture_calls == 0
        assert len(created_pipelines) == 1
        assert created_pipelines[0].debouncer._pending_since_ms == 1_000

        # Once Spotlight closes, debouncer resets and daemon resumes capturing
        ui_active_event.clear()
        deadline = time.time() + 2.0
        while (daemon.tick_count < 1 or capture_calls < 1) and time.time() < deadline:
            time.sleep(0.02)

        assert daemon.tick_count >= 1
        assert capture_calls >= 1
        # Fresh settle window started after reset (never retained stale t=1000ms)
        assert created_pipelines[0].debouncer._pending_since_ms != 1_000
    finally:
        daemon.stop(timeout=2.0)

    # Verify SpotlightPopupApp show() / hide() / toggle() controls ui_active_event
    conn = init_db(db_path)
    try:
        controller = SpotlightController(
            HybridSearcher(conn, embedder=HashProjectionEmbedder(dim=128))
        )
        ui_event = threading.Event()
        app = SpotlightPopupApp(
            controller,
            enable_global_hotkey=False,
            ui_active_event=ui_event,
        )
        try:
            assert ui_event.is_set() is False
            app.show()
            assert ui_event.is_set() is True
            app.hide()
            assert ui_event.is_set() is False
            app.toggle()
            assert ui_event.is_set() is True
            app.toggle()
            assert ui_event.is_set() is False
        finally:
            app.shutdown()
            assert ui_event.is_set() is False
    finally:
        conn.close()


def test_spotlight_unpinned_default_pin_toggle_and_two_step_enter(tmp_path) -> None:
    from types import SimpleNamespace

    from ghosttrace.ui.hotkey_bar import SpotlightPopupApp

    db_path = tmp_path / "spotlight_ui.db"
    conn = init_db(db_path)
    try:
        tracker = SessionTracker(conn)
        t0 = 1_700_000_000_000
        sess = tracker.get_or_create_session("chrome.exe", "Myntra", t0)
        indexer = CaptureIndexer(
            conn,
            embedder=HashProjectionEmbedder(dim=128),
            config=IndexingConfig(embedding_backend="hash", embedding_dim=128),
        )
        indexer.index_capture(
            CaptureRecord(
                capture_id="cap_shoes",
                session_id=sess.session_id,
                captured_at_ms=t0 + 10_000,
                app_name="chrome.exe",
                window_title="Myntra Running Shoes",
                source_uri="https://www.myntra.com/shoes/1",
                extraction_route="uia",
            ),
            ui_text="Myntra running shoes Rs 1199 MRP 2799",
            skip_duplicates=False,
        )
        indexer.index_capture(
            CaptureRecord(
                capture_id="cap_shirts",
                session_id=sess.session_id,
                captured_at_ms=t0 + 20_000,
                app_name="chrome.exe",
                window_title="Myntra Casual Shirts",
                source_uri="https://www.myntra.com/shirts/2",
                extraction_route="uia",
            ),
            ui_text="Myntra casual cotton shirts Rs 899",
            skip_duplicates=False,
        )

        controller = SpotlightController(
            HybridSearcher(conn, embedder=HashProjectionEmbedder(dim=128))
        )
        jumped: list[str] = []
        controller.activate = lambda entry: jumped.append(entry.capture_id) or True  # type: ignore[method-assign]

        app = SpotlightPopupApp(controller, enable_global_hotkey=False)
        try:
            # 1. Side-Dock defaults to pinned (-topmost True) + window icon controls + Close button
            assert app.layout_mode == "drawer"
            assert app._pinned is True
            assert bool(app.root.attributes("-topmost")) is True
            assert app.pin_btn.cget("text") == "Pinned"
            assert app.mode_btn.cget("text") == "\u29c9"
            assert app.close_btn.cget("text") == "\u2715"

            # Manual unpin is preserved across show()
            app.toggle_pin()
            assert app._pinned is False
            assert bool(app.root.attributes("-topmost")) is False
            assert app.pin_btn.cget("text") == "Pin"

            app.show()
            assert app._visible is True
            assert app._pinned is False
            assert bool(app.root.attributes("-topmost")) is False

            # Switching to Fullscreen shows restore-down icon; docking back re-pins automatically
            app.toggle_layout_mode()
            assert app.layout_mode == "fullscreen"
            assert app.mode_btn.cget("text") == "\u2750"

            app.toggle_layout_mode()
            assert app.layout_mode == "drawer"
            assert app.mode_btn.cget("text") == "\u29c9"
            assert app._pinned is True
            assert bool(app.root.attributes("-topmost")) is True
            assert app.pin_btn.cget("text") == "Pinned"

            # Close (✕) button invokes hide() cleanly without killing the app
            app.close_btn.invoke()
            assert app._visible is False

            # 2. Mouse drag updates docked drawer position cleanly
            app._on_drag_start(SimpleNamespace(x_root=500, y_root=100))
            app._on_drag_motion(SimpleNamespace(x_root=560, y_root=145))
            app._on_drag_end(SimpleNamespace(x_root=560, y_root=145))
            assert app._custom_drawer_pos is not None

            # 3. Two-step Enter: typing sets _results_confirmed_for_query=False;
            #    1st Enter cancels debounce, runs immediate search, selects card 0, does NOT jump;
            #    2nd Enter launches selected card.
            app.query_var.set("myntra")
            app._on_query_key_release(SimpleNamespace(keysym="a"))
            assert app._results_confirmed_for_query is False
            assert app._search_after_id is not None

            app._on_return_key()
            assert app._search_after_id is None
            assert app._results_confirmed_for_query is True
            assert len(app.entries) == 2
            assert app._selected_idx == 0
            assert jumped == []

            app._on_return_key()
            assert len(jumped) == 1
            assert jumped[0] == app.entries[0].capture_id

            # 4. Arrow navigation confirms results so Enter opens the highlighted card
            app.query_var.set("myntra")
            app._on_query_key_release(SimpleNamespace(keysym="a"))
            app._on_return_key()
            assert jumped == [app.entries[0].capture_id]
            app._on_move_down()
            assert app._selected_idx == 1
            assert app._results_confirmed_for_query is True
            app._on_return_key()
            assert len(jumped) == 2
            assert jumped[1] == app.entries[1].capture_id

            # 5. Open Source button (_on_activate) opens immediately even before Enter confirmation
            app._execute_immediate_search(reset_window=True)
            app._results_confirmed_for_query = False
            app._on_activate()
            assert len(jumped) == 3
        finally:
            app.shutdown()
    finally:
        conn.close()


def test_spotlight_inspector_original_and_ai_summary_toggle(tmp_path) -> None:
    from ghosttrace.ui.hotkey_bar import SpotlightPopupApp

    db_path = tmp_path / "inspector_toggle.db"
    conn = init_db(db_path)
    try:
        tracker = SessionTracker(conn)
        t0 = 1_700_000_000_000
        sess = tracker.get_or_create_session("code.exe", "traceback", t0)
        indexer = CaptureIndexer(
            conn,
            embedder=HashProjectionEmbedder(dim=128),
            config=IndexingConfig(embedding_backend="hash", embedding_dim=128),
        )
        indexer.index_capture(
            CaptureRecord(
                capture_id="cap_with_summary",
                session_id=sess.session_id,
                captured_at_ms=t0 + 10_000,
                app_name="code.exe",
                window_title="ZeroDivisionError in main.py",
                source_uri="file:///D:/traceback/main.py",
                extraction_route="uia",
            ),
            ui_text="ORIGINAL_TRACEBACK_LINE: ZeroDivisionError: division by zero at main.py:42",
            skip_duplicates=False,
        )
        indexer.index_capture(
            CaptureRecord(
                capture_id="cap_plain",
                session_id=sess.session_id,
                captured_at_ms=t0 + 20_000,
                app_name="code.exe",
                window_title="Plain Notes",
                source_uri="file:///D:/traceback/notes.md",
                extraction_route="uia",
            ),
            ui_text="ORIGINAL_PLAIN_NOTES: Weekly planning checklist",
            skip_duplicates=False,
        )
        controller = SpotlightController(
            HybridSearcher(conn, embedder=HashProjectionEmbedder(dim=128))
        )
        assert controller.cache_on_demand_summary(
            "cap_with_summary",
            "CACHED_SUMMARY: Divided by zero on line 42 of main.py.",
        )
        ollama_calls: list[str] = []
        controller.run_summarizer = lambda text, _ctx="": ollama_calls.append(text) or "NEW_SUMMARY"  # type: ignore[method-assign]

        app = SpotlightPopupApp(controller, enable_global_hotkey=False)
        try:
            app._execute_immediate_search(reset_window=True)
            idx_summary = next(
                i for i, e in enumerate(app.entries) if e.capture_id == "cap_with_summary"
            )
            idx_plain = next(
                i for i, e in enumerate(app.entries) if e.capture_id == "cap_plain"
            )

            # 1. Selecting a capture with cached summary defaults to Original view + shows badge
            app._select_index(idx_summary)
            assert app._inspector_view_mode == "original"
            text_original = app.detail_text.get("1.0", "end-1c")
            assert "ORIGINAL_TRACEBACK_LINE" in text_original
            assert "CACHED_SUMMARY" not in text_original
            assert bool(app.inspector_view_row.winfo_manager()) is True
            assert bool(app.summary_ready_lbl.winfo_manager()) is True

            # 2. Clicking AI Summary switches instantly without calling Ollama
            app.view_summary_btn.invoke()
            assert app._inspector_view_mode == "summary"
            text_summary = app.detail_text.get("1.0", "end-1c")
            assert "CACHED_SUMMARY" in text_summary
            assert "ORIGINAL_TRACEBACK_LINE" not in text_summary
            assert ollama_calls == []

            # 3. Clicking Original switches right back
            app.view_original_btn.invoke()
            assert app._inspector_view_mode == "original"
            assert "ORIGINAL_TRACEBACK_LINE" in app.detail_text.get("1.0", "end-1c")

            # 4. Navigating away and returning resets default view back to Original
            app.view_summary_btn.invoke()
            assert app._inspector_view_mode == "summary"
            app._select_index(idx_plain)
            assert app._inspector_view_mode == "original"
            assert bool(app.inspector_view_row.winfo_manager()) is False

            app._select_index(idx_summary)
            assert app._inspector_view_mode == "original"
            assert "ORIGINAL_TRACEBACK_LINE" in app.detail_text.get("1.0", "end-1c")

            # 5. Completing background generation switches active card to AI Summary, still reversible
            app._select_index(idx_plain)
            app._summarize_req_id += 1
            req_id = app._summarize_req_id
            app._on_summary_ready("cap_plain", req_id, "GENERATED_PLAIN_SUMMARY")
            assert app._inspector_view_mode == "summary"
            assert "GENERATED_PLAIN_SUMMARY" in app.detail_text.get("1.0", "end-1c")
            assert bool(app.inspector_view_row.winfo_manager()) is True

            app.view_original_btn.invoke()
            assert app._inspector_view_mode == "original"
            assert "ORIGINAL_PLAIN_NOTES" in app.detail_text.get("1.0", "end-1c")
        finally:
            app.shutdown()
    finally:
        conn.close()


def test_browser_tab_switch_prioritizes_omnibox_and_rejects_conflicting_product_id(tmp_path) -> None:
    from ghosttrace.extractors.uia_windows import (
        WindowsUIAProvider,
        extract_url_from_text_fallback,
        has_url_title_product_id_conflict,
    )

    class _ValuePat:
        def __init__(self, value: str) -> None:
            self.Value = value

    class _FakeCtrl:
        def __init__(self, value: str | None, *, exists: bool = True) -> None:
            self._value = value
            self._exists = exists

        def Exists(self, _wait: float = 0.0, _interval: float = 0.0) -> bool:
            return self._exists

        def GetValuePattern(self):
            return _ValuePat(self._value or "")

    # When both Omnibox EditControl and stale DocumentControl exist during a tab switch,
    # Omnibox EditControl (30083639) must win over stale DocumentControl (8717979).
    class _WinTabSwitch:
        def DocumentControl(self, **_kwargs):
            return _FakeCtrl("https://www.myntra.com/shirts/old/8717979/buy")

        def EditControl(self, **kwargs):
            if kwargs.get("Name") == "Address and search bar":
                return _FakeCtrl("https://www.myntra.com/shirts/new/30083639/buy")
            return _FakeCtrl(None, exists=False)

    url_pref, layer_pref = WindowsUIAProvider._extract_browser_url_layers_1_2(_WinTabSwitch())
    assert url_pref == "https://www.myntra.com/shirts/new/30083639/buy"
    assert layer_pref == "layer2_omnibox"

    # Layer 3 text fallback must never attach a stale URL whose product ID conflicts with window_title
    assert (
        has_url_title_product_id_conflict(
            "https://www.myntra.com/shirts/old/8717979/buy",
            "Buy Roadster Men Olive Shirt - 30083639 | Myntra",
        )
        is True
    )
    assert (
        extract_url_from_text_fallback(
            "Old tab link myntra.com/shirts/old/8717979/buy",
            window_title="Buy Roadster Men Olive Shirt - 30083639 | Myntra",
        )
        is None
    )

    # Pipeline must treat a mid-transition frame (title ID 30083639 vs URL ID 8717979) as unsettled
    db_path = tmp_path / "tab_transition.sqlite3"
    conn = init_db(db_path)
    try:
        cfg = load_config(db_path_override=db_path)
        cfg.capture.settle_debounce_ms = 0
        cfg.vlm.vlm_enabled = False

        uia_stub = _UIAStub(
            UIAContext(
                app_name="chrome.exe",
                window_title="Buy Roadster Men Olive Shirt - 30083639 | Myntra",
                source_uri="https://www.myntra.com/shirts/old/8717979/buy",
                ui_text="Roadster Men Olive Shirt ₹575",
            )
        )
        pipeline = IngestionPipeline(
            conn,
            config=cfg,
            frame_provider=_FrameProviderStub(_make_frame(99, 1000)),
            uia_provider=uia_stub,
        )

        # Mid-transition tick is skipped as unsettled; nothing saved to SQLite
        res_mid = pipeline.tick(timestamp_ms=1000)
        assert res_mid.status == "debounced"
        assert res_mid.frame_wiped is True
        assert conn.execute("SELECT COUNT(*) FROM captures").fetchone()[0] == 0

        # Once tab finishes rendering with matching product ID URL, it settles and indexes cleanly
        uia_stub.ctx = UIAContext(
            app_name="chrome.exe",
            window_title="Buy Roadster Men Olive Shirt - 30083639 | Myntra",
            source_uri="https://www.myntra.com/shirts/new/30083639/buy",
            ui_text="Roadster Men Olive Shirt ₹575",
        )
        assert pipeline.tick(timestamp_ms=1100).status == "debounced"
        res_ok = pipeline.tick(timestamp_ms=1200)
        assert res_ok.status == "indexed"
        assert res_ok.source_uri == "https://www.myntra.com/shirts/new/30083639/buy"
    finally:
        conn.close()


def test_desktop_app_jump_routing_whatsapp_and_legacy_drive_roots(monkeypatch) -> None:
    from ghosttrace.recall import source_jump
    from ghosttrace.recall.source_jump import execute_jump, resolve_jump_target

    wa_calls: list[str | None] = []
    focus_calls: list[str] = []
    file_calls: list[str] = []

    monkeypatch.setattr(source_jump, "_jump_to_whatsapp", lambda chat: wa_calls.append(chat) or True)
    monkeypatch.setattr(source_jump, "_focus_or_launch_app", lambda app: focus_calls.append(app) or True)

    # 1. app://whatsapp.root.exe routes to _jump_to_whatsapp(None)
    act_wa_app = resolve_jump_target("app://whatsapp.root.exe", app_name="whatsapp.root.exe")
    assert act_wa_app.kind == "whatsapp_chat"
    assert execute_jump(act_wa_app, file_opener=file_calls.append) is True

    # 2. whatsapp://chat?name=Shilpa routes to _jump_to_whatsapp("Shilpa")
    act_wa_chat = resolve_jump_target("whatsapp://chat?name=Shilpa", app_name="whatsapp.root.exe")
    assert act_wa_chat.kind == "whatsapp_chat"
    assert execute_jump(act_wa_chat, file_opener=file_calls.append) is True

    # 3. Legacy file:///D:/ row with app_name="whatsapp.root.exe" routes to _jump_to_whatsapp(None), NOT D:\
    act_wa_legacy = resolve_jump_target("file:///D:/", app_name="whatsapp.root.exe")
    assert act_wa_legacy.kind == "whatsapp_chat"
    assert execute_jump(act_wa_legacy, file_opener=file_calls.append) is True

    assert wa_calls == [None, "Shilpa", None]

    # 4. Generic desktop apps (app://spotify.exe and legacy file:///D:/ for antigravity.exe) route to _focus_or_launch_app
    act_sp = resolve_jump_target("app://spotify.exe", app_name="spotify.exe")
    assert act_sp.kind == "app_focus"
    assert execute_jump(act_sp, file_opener=file_calls.append) is True

    act_ag_legacy = resolve_jump_target("file:///D:/", app_name="antigravity.exe")
    assert act_ag_legacy.kind == "app_focus"
    assert execute_jump(act_ag_legacy, file_opener=file_calls.append) is True

    assert focus_calls == ["spotify.exe", "antigravity.exe"]
    assert file_calls == []
