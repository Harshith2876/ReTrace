"""Offline unit and integration tests for Phase 2 Visual Intelligence (SmolVLM2 + async queue)."""

from __future__ import annotations

import io
import json
import sys
import threading
from types import ModuleType, SimpleNamespace

import numpy as np
from PIL import Image

from ghosttrace.capture.media_filter import PowerStatus, get_power_status
from ghosttrace.capture.ram_capture import CapturedFrame
from ghosttrace.capture.vlm_queue import LatestFrameVLMQueue
from ghosttrace.cli import main as cli_main
from ghosttrace.config import load_config
from ghosttrace.extractors.uia_windows import UIAContext
from ghosttrace.extractors.vlm_runner import (
    OllamaSmolVLMExtractor,
    VLMCooldownTracker,
    VisionPayload,
    should_run_vlm,
    summarize_text_snapshot,
)
from ghosttrace.pipeline import IngestionPipeline
from ghosttrace.recall.hybrid_search import HybridSearcher
from ghosttrace.schemas import CaptureRecord
from ghosttrace.storage.db import init_db
from ghosttrace.storage.indexer import CaptureIndexer
from ghosttrace.storage.session_tracker import SessionTracker
from ghosttrace.ui.hotkey_bar import SpotlightController


def _make_frame(value: int, ts_ms: int, *, width: int = 160, height: int = 120) -> CapturedFrame:
    arr = np.full((height, width, 3), value, dtype=np.uint8)
    arr[: height // 2, : width // 2, :] = (value + 95) % 256
    return CapturedFrame(rgb_array=arr, width=width, height=height, captured_at_ms=ts_ms)


def test_ollama_extractor_downscales_512px_passes_options_and_wipes_buffers(
    monkeypatch, tmp_path
) -> None:
    captured: dict = {}

    class _FakeClient:
        def __init__(self, *, timeout: float) -> None:
            captured["timeout"] = timeout

        def chat(self, *, model, messages, format=None, options=None):
            captured["model"] = model
            captured["messages"] = messages
            captured["format"] = format
            captured["options"] = options
            return {
                "message": {
                    "content": json.dumps(
                        {
                            "screen_type": "shopping",
                            "visual_summary": "Olive bomber jacket product photo on white background with price tag",
                            "key_entities": ["HRX", "Bomber Jacket", "hrx", "Olive Green"],
                            "privacy_risk": "none",
                        }
                    )
                }
            }

    fake_ollama = ModuleType("ollama")
    fake_ollama.Client = _FakeClient  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "ollama", fake_ollama)

    cfg = load_config().vlm
    assert cfg.vlm_enabled is True
    assert cfg.vlm_model == "hf.co/ggml-org/SmolVLM2-256M-Video-Instruct-GGUF:Q8_0"
    assert cfg.vlm_max_dim == 512
    assert cfg.vlm_max_calls_per_min == 5
    assert cfg.vlm_timeout_sec == 25.0
    assert cfg.vlm_pause_on_battery is False
    assert cfg.vlm_pause_on_low_battery is True
    assert cfg.vlm_low_battery_percent == 30

    extractor = OllamaSmolVLMExtractor(cfg)
    big_frame = _make_frame(40, 1000, width=1920, height=1080)
    uia = UIAContext(
        app_name="chrome.exe",
        window_title="HRX Bomber Jacket - Myntra",
        source_uri="https://www.myntra.com/jackets/hrx/1234/buy",
        ui_text="Apply coupon MYNTRASAVE",
    )

    try:
        payload = extractor.extract(big_frame, uia, ocr_text="Rs 1999")
    finally:
        big_frame.wipe()

    assert big_frame.wiped is True
    assert payload is not None
    assert payload.screen_type == "shopping"
    # Case-insensitive entity deduplication
    assert payload.key_entities == ["HRX", "Bomber Jacket", "Olive Green"]

    assert captured["timeout"] == 25.0
    assert captured["model"] == "hf.co/ggml-org/SmolVLM2-256M-Video-Instruct-GGUF:Q8_0"
    assert captured["options"] == {
        "temperature": 0.2,
        "repeat_penalty": 1.25,
        "repeat_last_n": 64,
        "num_predict": 140,
        "num_ctx": 1024,
    }
    assert "Do NOT transcribe" in captured["messages"][0]["content"]
    assert "Context:" in captured["messages"][0]["content"]

    img_bytes = captured["messages"][0]["images"][0]
    assert img_bytes.startswith(b"\xff\xd8")
    with Image.open(io.BytesIO(img_bytes)) as sent_img:
        assert max(sent_img.size) == 512
        assert sent_img.size[0] == 512
        assert sent_img.size[1] < 512

    # Zero-disk guarantee
    assert list(tmp_path.rglob("*")) == []


def test_latest_frame_vlm_queue_conflation_wipes_stale_and_stops_cleanly() -> None:
    started_first = threading.Event()
    release_first = threading.Event()
    processed_ids: list[str] = []
    seen_frames: list[CapturedFrame] = []

    class _BlockingExtractor:
        def extract(self, frame: CapturedFrame, uia: UIAContext, ocr_text: str = "") -> VisionPayload:
            processed_ids.append(uia.window_title)
            seen_frames.append(frame)
            if uia.window_title == "Frame 1":
                started_first.set()
                release_first.wait(timeout=3.0)
            return VisionPayload(
                screen_type="photo",
                visual_summary=f"Summary for {uia.window_title}",
                key_entities=[uia.window_title],
                privacy_risk="none",
            )

    queue = LatestFrameVLMQueue(_BlockingExtractor(), db_path=None)
    try:
        f1 = _make_frame(10, 1000)
        f2 = _make_frame(80, 2000)
        f3 = _make_frame(150, 3000)

        assert queue.submit(
            capture_id="cap_1",
            frame=f1,
            uia=UIAContext(app_name="Photos.exe", window_title="Frame 1"),
        )
        assert started_first.wait(timeout=2.0)

        # Submit Frame 2 and Frame 3 while worker is busy on Frame 1 -> Frame 2 must be conflated & wiped
        assert queue.submit(
            capture_id="cap_2",
            frame=f2,
            uia=UIAContext(app_name="Photos.exe", window_title="Frame 2"),
        )
        assert queue.submit(
            capture_id="cap_3",
            frame=f3,
            uia=UIAContext(app_name="Photos.exe", window_title="Frame 3"),
        )
        assert queue.dropped_stale_frames == 1

        # Caller wipes original buffers immediately; queue retains independent copies
        f1.wipe()
        f2.wipe()
        f3.wipe()

        release_first.set()
        assert queue.wait_idle(timeout=3.0) is True

        # Only Frame 1 (already running) and Frame 3 (latest) were processed; Frame 2 was dropped
        assert processed_ids == ["Frame 1", "Frame 3"]
        assert queue.processed_count == 2
        assert all(fr.wiped for fr in seen_frames)
    finally:
        queue.stop(timeout=3.0)
        assert queue.is_running is False


def test_selective_vlm_routing_battery_and_cooldown() -> None:
    cfg = load_config().vlm

    # Skip code editors, terminals, file explorer, and dense browser/PDF text pages
    for app, title, uri, ui_text, ocr_text in [
        ("Code.exe", "diagram.py - VS Code", None, "def draw_diagram(): pass", ""),
        ("windowsterminal.exe", "PowerShell", None, "pytest -v", ""),
        ("powershell.exe", "Windows PowerShell", None, "git status", ""),
        ("cmd.exe", "Command Prompt", None, "dir", ""),
        ("explorer.exe", "D:\\Photos", None, "IMG_001.jpg", ""),
        (
            "chrome.exe",
            "Python 3.14 Documentation",
            "https://docs.python.org/3/library/sqlite3.html",
            "SQLite is a C library that provides a lightweight disk-based database " * 3,
            "",
        ),
        (
            "Acrobat.exe",
            "research_paper.pdf",
            "file:///D:/Papers/research_paper.pdf",
            "",
            "Abstract: We present a dense purely textual empirical evaluation across benchmarks. " * 4,
        ),
    ]:
        ok, reason = should_run_vlm(
            UIAContext(app_name=app, window_title=title, source_uri=uri, ui_text=ui_text),
            ocr_text=ocr_text,
            config=cfg,
        )
        assert ok is False, f"Expected skip for {app} ({title}), got True: {reason}"

    # Trigger on Photos, ScreenSketch, PowerPoint, Spotify, shopping domains, diagrams, and sparse browser/PDF
    for app, title, uri, ui_text in [
        ("Photos.exe", "vacation.jpg", "file:///D:/Pictures/vacation.jpg", ""),
        ("Microsoft.Photos.exe", "IMG_2026.png", None, ""),
        ("ScreenSketch.exe", "Snipping Tool", None, ""),
        ("POWERPNT.EXE", "Q4 Roadmap.pptx - Slide 4", "file:///D:/deck.pptx", "Revenue Growth"),
        ("Spotify.exe", "Barbaad - Spotify", None, "Now playing"),
        (
            "chrome.exe",
            "Roadster Shirt - Myntra",
            "https://www.myntra.com/shirts/roadster/1234/buy",
            "Add to bag Rs. 599 " * 10,
        ),
        (
            "chrome.exe",
            "Running Shoes - Flipkart",
            "https://www.flipkart.com/shoes/p/itm123",
            "Buy Now " * 12,
        ),
        (
            "chrome.exe",
            "Kurta Set - AJIO",
            "https://www.ajio.com/kurta/p/456",
            "Size chart " * 12,
        ),
        (
            "chrome.exe",
            "Wireless Mouse - Amazon",
            "https://www.amazon.in/dp/B01234",
            "In stock " * 12,
        ),
        (
            "chrome.exe",
            "Architecture Flowchart - Excalidraw",
            "https://excalidraw.com/#room=demo",
            "Canvas",
        ),
        (
            "chrome.exe",
            "Interactive Web Canvas",
            "https://example.com/board",
            "Zoom 100%",
        ),
    ]:
        ok, reason = should_run_vlm(
            UIAContext(app_name=app, window_title=title, source_uri=uri, ui_text=ui_text),
            power_status=PowerStatus(on_battery=False),
            config=cfg,
        )
        assert ok is True, f"Expected VLM trigger for {app} ({title}), got False: {reason}"

    # Battery guardrail: runs on battery at >= 30%, pauses strictly below 30%
    power_on_battery_ok = get_power_status(
        vlm_config=cfg,
        battery_reader=lambda: SimpleNamespace(percent=80, power_plugged=False),
    )
    assert power_on_battery_ok.on_battery is True
    assert power_on_battery_ok.pause_vlm is False

    power_at_30 = get_power_status(
        vlm_config=cfg,
        battery_reader=lambda: SimpleNamespace(percent=30, power_plugged=False),
    )
    assert power_at_30.on_battery is True
    assert power_at_30.pause_vlm is False

    power_low_battery = get_power_status(
        vlm_config=cfg,
        battery_reader=lambda: SimpleNamespace(percent=29, power_plugged=False),
    )
    assert power_low_battery.on_battery is True
    assert power_low_battery.is_vlm_low_battery is True
    assert power_low_battery.pause_vlm is True
    assert power_low_battery.vlm_pause_reason is not None
    assert "29%" in power_low_battery.vlm_pause_reason

    # Hysteresis: stays paused at 30% and 32% when previously paused, resumes at 33%
    power_hyst_30 = get_power_status(
        vlm_config=cfg,
        battery_reader=lambda: SimpleNamespace(percent=30, power_plugged=False),
        was_vlm_paused_low_battery=True,
    )
    assert power_hyst_30.pause_vlm is True
    power_hyst_33 = get_power_status(
        vlm_config=cfg,
        battery_reader=lambda: SimpleNamespace(percent=33, power_plugged=False),
        was_vlm_paused_low_battery=True,
    )
    assert power_hyst_33.pause_vlm is False

    # Also verify real psutil.sensors_battery path when battery_reader is omitted
    import psutil

    prev_sensors_battery = psutil.sensors_battery
    try:
        psutil.sensors_battery = lambda: SimpleNamespace(percent=25, power_plugged=False)  # type: ignore[assignment]
        psutil_power = get_power_status(vlm_config=cfg)
        assert psutil_power.on_battery is True
        assert psutil_power.pause_vlm is True
    finally:
        psutil.sensors_battery = prev_sensors_battery

    myntra_uia = UIAContext(
        app_name="chrome.exe",
        window_title="Myntra Sale",
        source_uri="https://www.myntra.com/sale",
        ui_text="Shop now",
    )
    ok_bat, reason_bat = should_run_vlm(myntra_uia, power_status=power_low_battery, config=cfg)
    assert ok_bat is False
    assert "low battery" in reason_bat.lower()

    # Battery-aware rate limit (vlm_max_calls_per_min_battery = 2)
    bat_limiter = VLMCooldownTracker(max_calls_per_min=cfg.vlm_max_calls_per_min)
    t0 = 1000.0
    assert should_run_vlm(myntra_uia, power_status=power_on_battery_ok, config=cfg, rate_limiter=bat_limiter, now_s=t0 + 1, record_if_allowed=True)[0] is True
    assert should_run_vlm(myntra_uia, power_status=power_on_battery_ok, config=cfg, rate_limiter=bat_limiter, now_s=t0 + 5, record_if_allowed=True)[0] is True
    ok_bat_3rd, reason_bat_3rd = should_run_vlm(
        myntra_uia, power_status=power_on_battery_ok, config=cfg, rate_limiter=bat_limiter, now_s=t0 + 10, record_if_allowed=True
    )
    assert ok_bat_3rd is False
    assert "cooldown" in reason_bat_3rd.lower()

    # Per-minute cooldown on AC power (vlm_max_calls_per_min = 5)
    ac_power = PowerStatus(on_battery=False)
    limiter = VLMCooldownTracker(max_calls_per_min=cfg.vlm_max_calls_per_min)
    assert should_run_vlm(myntra_uia, power_status=ac_power, config=cfg, rate_limiter=limiter, now_s=t0 + 1, record_if_allowed=True)[0] is True
    assert should_run_vlm(myntra_uia, power_status=ac_power, config=cfg, rate_limiter=limiter, now_s=t0 + 5, record_if_allowed=True)[0] is True
    assert should_run_vlm(myntra_uia, power_status=ac_power, config=cfg, rate_limiter=limiter, now_s=t0 + 10, record_if_allowed=True)[0] is True
    assert should_run_vlm(myntra_uia, power_status=ac_power, config=cfg, rate_limiter=limiter, now_s=t0 + 12, record_if_allowed=True)[0] is True
    assert should_run_vlm(myntra_uia, power_status=ac_power, config=cfg, rate_limiter=limiter, now_s=t0 + 15, record_if_allowed=True)[0] is True
    # 6th call within 60s must be throttled
    ok_6th, reason_6th = should_run_vlm(
        myntra_uia, power_status=ac_power, config=cfg, rate_limiter=limiter, now_s=t0 + 20, record_if_allowed=True
    )
    assert ok_6th is False
    assert "cooldown" in reason_6th.lower()
    # After 60s window expires from t0+1, slot re-opens
    assert should_run_vlm(myntra_uia, power_status=ac_power, config=cfg, rate_limiter=limiter, now_s=t0 + 62, record_if_allowed=True)[0] is True


def test_end_to_end_async_pipeline_enrichment_and_privacy_drop(
    tmp_path, monkeypatch, capsys
) -> None:
    db_path = tmp_path / "async_vlm.sqlite3"
    conn = init_db(db_path)

    responses: list[dict] = [
        {
            "screen_type": "shopping",
            "visual_summary": "Olive green quilted bomber jacket shown on model with discount badge",
            "key_entities": ["HRX", "Olive Bomber Jacket", "Myntra"],
            "privacy_risk": "none",
        },
        {
            "screen_type": "photo",
            "visual_summary": "Photo of handwritten seed phrase and private recovery key",
            "key_entities": ["Recovery Key"],
            "privacy_risk": "high",
        },
    ]

    class _FakeClient:
        def __init__(self, *, timeout: float) -> None:
            self.timeout = timeout

        def chat(self, *, model, messages, format=None, options=None):
            payload = responses.pop(0)
            return {"message": {"content": json.dumps(payload)}}

    fake_ollama = ModuleType("ollama")
    fake_ollama.Client = _FakeClient  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "ollama", fake_ollama)

    cfg = load_config(db_path_override=db_path)
    cfg.capture.settle_debounce_ms = 0

    class _FrameStub:
        def __init__(self, val: int) -> None:
            self.val = val

        def capture_frame(self, timestamp_ms: int | None = None) -> CapturedFrame:
            return _make_frame(self.val, timestamp_ms or 1000, width=800, height=600)

    class _UIAStub:
        def __init__(self, ctx: UIAContext) -> None:
            self.ctx = ctx

        def inspect_foreground(self) -> UIAContext:
            return self.ctx

    frame_stub = _FrameStub(50)
    uia_stub = _UIAStub(
        UIAContext(
            app_name="chrome.exe",
            window_title="HRX Jacket - Google Chrome",
            source_uri="https://www.myntra.com/jackets/hrx/28475910/buy",
            ui_text="Price Rs 1999 Coupon MYNTRASAVE",
        )
    )

    pipeline = IngestionPipeline(
        conn,
        config=cfg,
        frame_provider=frame_stub,
        uia_provider=uia_stub,
        power_reader=lambda: SimpleNamespace(percent=95, power_plugged=True),
        async_vlm=True,
    )
    try:
        # Frame 1: Myntra jacket -> Tier 1/2 saves synchronously, Tier 3 runs async
        assert pipeline.tick(timestamp_ms=1000).status == "debounced"
        tick_res = pipeline.tick(timestamp_ms=1100)
        assert tick_res.status == "indexed"
        assert tick_res.vlm_queued is True
        assert tick_res.frame_wiped is True
        assert tick_res.capture_id is not None

        assert pipeline.vlm_queue is not None
        assert pipeline.vlm_queue.wait_idle(timeout=5.0) is True

        cap_row = conn.execute(
            "SELECT structured_json, extraction_route FROM captures WHERE capture_id = ?",
            (tick_res.capture_id,),
        ).fetchone()
        assert cap_row is not None
        assert "vlm" in cap_row["extraction_route"]
        parsed_json = json.loads(cap_row["structured_json"])
        assert parsed_json["screen_type"] == "shopping"
        assert "Olive green quilted bomber jacket" in parsed_json["visual_summary"]
        assert parsed_json["key_entities"] == ["HRX", "Olive Bomber Jacket", "Myntra"]

        # Visual summary + entities chunks are inserted and searchable via HybridSearcher
        chunk_types = {
            r["chunk_type"]
            for r in conn.execute(
                "SELECT chunk_type FROM chunks WHERE capture_id = ?", (tick_res.capture_id,)
            ).fetchall()
        }
        assert {"visual_summary", "entities"}.issubset(chunk_types)

        searcher = HybridSearcher(conn, embedder=pipeline.indexer.embedder)
        hits = searcher.search("quilted bomber jacket")
        assert len(hits) == 1
        assert hits[0].capture.capture_id == tick_res.capture_id

        # Frame 2: Image viewer flagged as privacy_risk='high' by VLM -> purged from SQLite!
        frame_stub.val = 190
        uia_stub.ctx = UIAContext(
            app_name="Photos.exe",
            window_title="IMG_9999.jpg",
            ui_text="",
        )
        assert pipeline.tick(timestamp_ms=5000).status == "debounced"
        tick_priv = pipeline.tick(timestamp_ms=5100)
        assert tick_priv.status == "indexed"
        assert tick_priv.vlm_queued is True
        assert pipeline.vlm_queue.wait_idle(timeout=5.0) is True

        remaining = conn.execute(
            "SELECT COUNT(*) FROM captures WHERE capture_id = ?",
            (tick_priv.capture_id,),
        ).fetchone()[0]
        assert remaining == 0

        stdout = capsys.readouterr().out
        assert f"[VLM_ENRICHED] capture_id={tick_res.capture_id} screen_type=shopping ms=" in stdout
        assert f"[VLM_PRIVACY_DROP] capture_id={tick_priv.capture_id}" in stdout

        # CLI stats reports VLM config + VLM Enriched Captures = 1
        assert cli_main(["--db", str(db_path), "stats"]) == 0
        stats_out = capsys.readouterr().out
        assert "VLM Enabled:    True" in stats_out
        assert "VLM Model:      hf.co/ggml-org/SmolVLM2-256M-Video-Instruct-GGUF:Q8_0" in stats_out
        assert "VLM Enriched Captures: 1" in stats_out
        assert "zero-disk verified: True" in stats_out
    finally:
        pipeline.stop(timeout=3.0)
        if pipeline.vlm_queue is not None:
            assert pipeline.vlm_queue.is_running is False
        conn.close()

    assert [p for p in tmp_path.rglob("*") if p.suffix.lower() in {".png", ".jpg", ".jpeg"}] == []


def test_on_demand_summarize_text_snapshot_caches_into_sqlite(tmp_path, monkeypatch) -> None:
    db_path = tmp_path / "summary_cache.sqlite3"
    conn = init_db(db_path)

    ollama_calls: list[dict] = []

    class _FakeClient:
        def __init__(self, *, timeout: float) -> None:
            self.timeout = timeout

        def chat(self, *, model, messages, format=None, options=None):
            ollama_calls.append(
                {
                    "model": model,
                    "prompt": messages[0]["content"],
                    "options": options,
                }
            )
            idx = len(ollama_calls)
            return {
                "message": {
                    "content": (
                        "• Regenerated summary: TimeoutError on local endpoint."
                        if idx >= 4
                        else "Pytest failed due to a missing SQLite table; resolved right after checking GitHub."
                    )
                }
            }

    fake_ollama = ModuleType("ollama")
    fake_ollama.Client = _FakeClient  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "ollama", fake_ollama)

    try:
        tracker = SessionTracker(conn)
        indexer = CaptureIndexer(conn)
        t0 = 1_700_000_000_000

        s1 = tracker.get_or_create_session("Spotify.exe", "Barbaad - Spotify", t0 - 60_000)
        indexer.index_capture(
            CaptureRecord(
                capture_id="cap_prev",
                session_id=s1.session_id,
                captured_at_ms=t0 - 60_000,
                app_name="Spotify.exe",
                window_title="Barbaad - Spotify",
                extraction_route="uia",
            ),
            ui_text="Playing Barbaad",
            skip_duplicates=False,
        )

        s2 = tracker.get_or_create_session("WindowsTerminal.exe", "PowerShell", t0)
        indexer.index_capture(
            CaptureRecord(
                capture_id="cap_target",
                session_id=s2.session_id,
                captured_at_ms=t0,
                app_name="WindowsTerminal.exe",
                window_title="PowerShell - pytest",
                extraction_route="uia",
                structured_json=json.dumps({"open_tabs": ["GitHub Issue #42"]}),
            ),
            ui_text="OperationalError: no such table: chunks_fts during migration test",
            skip_duplicates=False,
        )

        s3 = tracker.get_or_create_session("chrome.exe", "GitHub Issue #42", t0 + 30_000)
        indexer.index_capture(
            CaptureRecord(
                capture_id="cap_next",
                session_id=s3.session_id,
                captured_at_ms=t0 + 30_000,
                app_name="chrome.exe",
                window_title="SQLite FTS5 Migration Fix - GitHub",
                source_uri="https://github.com/org/repo/issues/42",
                extraction_route="uia",
            ),
            ui_text="Rebuild chunks_fts after ALTER TABLE",
            skip_duplicates=False,
        )

        # Direct helper test verifies qwen2.5:0.5b, temp=0.0, grounded prompt, and fallback
        direct = summarize_text_snapshot("Error: connection refused", "Previous: Starting server")
        assert "Pytest failed" in direct
        assert len(ollama_calls) == 1
        assert ollama_calls[0]["model"] == "qwen2.5:0.5b"
        assert ollama_calls[0]["options"]["temperature"] == 0.0
        assert ollama_calls[0]["options"]["repeat_penalty"] == 1.15
        assert ollama_calls[0]["options"]["num_predict"] == 120
        assert "Summarize ONLY the facts explicitly written" in ollama_calls[0]["prompt"]
        assert "Never invent meetings, roles, or facts" in ollama_calls[0]["prompt"]

        fallback_cfg = load_config().vlm
        fallback_cfg.summary_model = None
        assert fallback_cfg.resolved_summary_model == fallback_cfg.vlm_model

        # SpotlightController caches in captures.structured_json["on_demand_summary"]
        controller = SpotlightController(HybridSearcher(conn, embedder=indexer.embedder))
        summary_1 = controller.summarize_entry("cap_target")
        assert "missing SQLite table" in summary_1
        assert len(ollama_calls) == 2
        assert "Previous (t-1): Spotify" in ollama_calls[-1]["prompt"]
        assert "Next (t+1): Chrome" in ollama_calls[-1]["prompt"]

        # Verify SQLite persistence and preservation of existing structured_json keys
        row = conn.execute(
            "SELECT structured_json FROM captures WHERE capture_id = 'cap_target'"
        ).fetchone()
        assert row is not None
        stored = json.loads(row["structured_json"])
        assert stored["on_demand_summary"] == summary_1
        assert stored["open_tabs"] == ["GitHub Issue #42"]

        # Second call hits SQLite cache without calling Ollama again
        summary_2 = controller.summarize_entry("cap_target")
        assert summary_2 == summary_1
        assert len(ollama_calls) == 2

        # Hydrated SpotlightEntry carries cached on_demand_summary
        hydrated = controller.fetch_entry_by_id("cap_target")
        assert hydrated is not None
        assert hydrated.on_demand_summary == summary_1

        # Exercise SpotlightPopupApp monochrome Summarize button asynchronously via root.after
        import time
        from ghosttrace.ui.hotkey_bar import SpotlightPopupApp

        def _pump_tk_until(root, predicate, timeout_s: float = 3.0) -> bool:
            deadline = time.monotonic() + timeout_s
            matched = False

            def _poll() -> None:
                nonlocal matched
                if predicate():
                    matched = True
                    root.quit()
                    return
                if time.monotonic() >= deadline:
                    root.quit()
                    return
                root.after(15, _poll)

            aid = root.after(15, _poll)
            try:
                root.mainloop()
            finally:
                try:
                    root.after_cancel(aid)
                except Exception:
                    pass
            return matched

        indexer.index_capture(
            CaptureRecord(
                capture_id="cap_ui_btn",
                session_id=s2.session_id,
                captured_at_ms=t0 + 60_000,
                app_name="WindowsTerminal.exe",
                window_title="PowerShell - UI Button Test",
                extraction_route="uia",
            ),
            ui_text="TimeoutError while connecting to local endpoint",
            skip_duplicates=False,
        )
        app = SpotlightPopupApp(
            controller,
            enable_global_hotkey=False,
        )
        try:
            app._perform_search(reset_window=True)
            assert _pump_tk_until(
                app.root,
                lambda: bool(app.entries) and app.entries[0].capture_id == "cap_ui_btn",
            )
            assert app.summarize_btn.cget("text") == "Summarize"
            assert str(app.summarize_btn.cget("state")) == "normal"

            app._on_summarize()
            assert _pump_tk_until(
                app.root,
                lambda: (
                    app._summarizing_capture_id is None
                    and app.entries[0].on_demand_summary is not None
                ),
            )

            assert app.entries[0].on_demand_summary is not None
            assert "── AI Summary ──" in app.detail_text.get("1.0", "end")
            assert str(app.summarize_btn.cget("state")) == "normal"
            assert app.summarize_btn.cget("text") == "Summarize"

            # Shift+Click regenerates & overwrites previously cached summary in SQLite
            prev_calls = len(ollama_calls)
            app._on_summarize_shift_press()
            app._on_summarize()
            assert _pump_tk_until(
                app.root,
                lambda: (
                    app._summarizing_capture_id is None
                    and "Regenerated summary" in (app.entries[0].on_demand_summary or "")
                ),
            )

            assert len(ollama_calls) == prev_calls + 1
            assert "Regenerated summary" in (app.entries[0].on_demand_summary or "")
            regen_row = conn.execute(
                "SELECT structured_json FROM captures WHERE capture_id = 'cap_ui_btn'"
            ).fetchone()
            assert regen_row is not None
            assert "Regenerated summary" in json.loads(regen_row["structured_json"])["on_demand_summary"]
        finally:
            app.shutdown()
    finally:
        conn.close()


def test_shopping_price_mrp_extraction_and_same_url_scroll_inheritance(tmp_path) -> None:
    from ghosttrace.storage.indexer import extract_shopping_product_meta, format_product_meta_line

    # Verify deterministic regex across Myntra, Amazon, Flipkart, AJIO
    amazon_meta = extract_shopping_product_meta(
        "Sony WH-1000XM5\nPrice: Rs. 24,990\nM.R.P.: ₹34,990\n(-29%)",
        "https://www.amazon.in/dp/B09XS7JWHH",
    )
    assert amazon_meta["price"] == "Rs. 24,990"
    assert amazon_meta["mrp"] == "₹34,990"
    assert amazon_meta["discount"] == "29% OFF"

    db_path = tmp_path / "shopping_meta.sqlite3"
    conn = init_db(db_path)
    try:
        cfg = load_config(db_path_override=db_path)
        cfg.capture.settle_debounce_ms = 0
        cfg.vlm.vlm_enabled = False

        frame_val = [40]

        class _FrameStub:
            def capture_frame(self, timestamp_ms: int | None = None) -> CapturedFrame:
                return _make_frame(frame_val[0], timestamp_ms or 1000)

        class _UIAStub:
            def __init__(self, ctx: UIAContext) -> None:
                self.ctx = ctx

            def inspect_foreground(self) -> UIAContext:
                return self.ctx

        url = "https://www.myntra.com/shirts/roadster/12345/buy"
        uia_stub = _UIAStub(
            UIAContext(
                app_name="chrome.exe",
                window_title="Roadster Men Olive Casual Shirt - Myntra",
                source_uri=url,
                ui_text="Roadster Men Olive Shirt\n₹1199 MRP ₹2799 (57% OFF)\nApply coupon MYNTRASAVE",
            )
        )
        pipeline = IngestionPipeline(
            conn,
            config=cfg,
            frame_provider=_FrameStub(),
            uia_provider=uia_stub,
        )

        # Capture 1 (top of page): extracts price, mrp, discount, coupon into structured_json["product_meta"]
        assert pipeline.tick(timestamp_ms=1000).status == "debounced"
        res1 = pipeline.tick(timestamp_ms=1100)
        assert res1.status == "indexed"
        assert res1.capture_id is not None

        row1 = conn.execute(
            "SELECT structured_json FROM captures WHERE capture_id = ?", (res1.capture_id,)
        ).fetchone()
        assert row1 is not None
        meta1 = json.loads(row1["structured_json"])["product_meta"]
        assert meta1 == {
            "mrp": "₹2799",
            "price": "₹1199",
            "discount": "57% OFF",
            "coupon": "MYNTRASAVE",
        }

        # Capture 2 (scrolled down on SAME source_uri, price/MRP out of view): inherits from Capture 1!
        frame_val[0] = 180
        uia_stub.ctx = UIAContext(
            app_name="chrome.exe",
            window_title="Roadster Men Olive Casual Shirt - Myntra",
            source_uri=url,
            ui_text="Product Details: 100% Pure Cotton, Regular Fit, Machine Wash, Spread Collar",
        )
        assert pipeline.tick(timestamp_ms=3000).status == "debounced"
        res2 = pipeline.tick(timestamp_ms=3100)
        assert res2.status == "indexed"
        assert res2.capture_id is not None

        row2 = conn.execute(
            "SELECT structured_json FROM captures WHERE capture_id = ?", (res2.capture_id,)
        ).fetchone()
        assert row2 is not None
        meta2 = json.loads(row2["structured_json"])["product_meta"]
        assert meta2 == {
            "price": "₹1199",
            "mrp": "₹2799",
            "discount": "57% OFF",
            "coupon": "MYNTRASAVE",
        }

        # Inspector entry and summary context prepend [Price: ... | MRP: ... | Discount: ...]
        controller = SpotlightController(HybridSearcher(conn, embedder=pipeline.indexer.embedder))
        entry2 = controller.fetch_entry_by_id(res2.capture_id)
        assert entry2 is not None
        assert entry2.product_meta == meta2
        expected_line = format_product_meta_line(meta2)
        assert expected_line == "[Price: ₹1199 | MRP: ₹2799 | Discount: 57% OFF | Coupon: MYNTRASAVE]"

        snap_text, _ = controller.build_summary_context(res2.capture_id)
        assert expected_line in snap_text
    finally:
        conn.close()


def test_ui_debounced_async_search_stale_cancel_enter_and_sqlite_concurrency(tmp_path) -> None:
    import time
    from ghosttrace.ui.hotkey_bar import SpotlightPopupApp

    def _pump_tk_until(root, predicate, timeout_s: float = 3.0) -> bool:
        deadline = time.monotonic() + timeout_s
        matched = False

        def _poll() -> None:
            nonlocal matched
            if predicate():
                matched = True
                root.quit()
                return
            if time.monotonic() >= deadline:
                root.quit()
                return
            root.after(15, _poll)

        aid = root.after(15, _poll)
        try:
            root.mainloop()
        finally:
            try:
                root.after_cancel(aid)
            except Exception:
                pass
        return matched

    db_path = tmp_path / "ui_concurrency.sqlite3"
    conn = init_db(db_path)
    try:
        # Verify thread-safe SQLite PRAGMAs
        assert str(conn.execute("PRAGMA journal_mode;").fetchone()[0]).lower() == "wal"
        assert int(conn.execute("PRAGMA synchronous;").fetchone()[0]) == 1  # NORMAL
        assert int(conn.execute("PRAGMA busy_timeout;").fetchone()[0]) == 5000

        tracker = SessionTracker(conn)
        indexer = CaptureIndexer(conn)
        t0 = 1_700_000_000_000

        sess = tracker.get_or_create_session("chrome.exe", "Myntra Shoes", t0)
        indexer.index_capture(
            CaptureRecord(
                capture_id="cap_shoes",
                session_id=sess.session_id,
                captured_at_ms=t0,
                app_name="chrome.exe",
                window_title="Nike Running Shoes - Myntra",
                source_uri="https://www.myntra.com/shoes/nike/111/buy",
                extraction_route="uia",
            ),
            ui_text="Nike Pegasus Running Shoes ₹4999",
            skip_duplicates=False,
        )
        indexer.index_capture(
            CaptureRecord(
                capture_id="cap_shirts",
                session_id=sess.session_id,
                captured_at_ms=t0 + 10_000,
                app_name="chrome.exe",
                window_title="Roadster Casual Shirts - Myntra",
                source_uri="https://www.myntra.com/shirts/roadster/222/buy",
                extraction_route="uia",
            ),
            ui_text="Roadster Cotton Shirts ₹1199",
            skip_duplicates=False,
        )

        # Concurrent multi-thread SQLite reads & writes via shared RLock-protected conn
        thread_errors: list[Exception] = []

        def _reader_worker() -> None:
            try:
                s = HybridSearcher(conn, embedder=indexer.embedder)
                for _ in range(15):
                    s.search("shoes")
            except Exception as exc:
                thread_errors.append(exc)

        def _writer_worker(idx_base: int) -> None:
            try:
                for j in range(5):
                    cid = f"cap_conc_{idx_base}_{j}"
                    indexer.index_capture(
                        CaptureRecord(
                            capture_id=cid,
                            session_id=sess.session_id,
                            captured_at_ms=t0 + 20_000 + idx_base * 100 + j,
                            app_name="chrome.exe",
                            window_title=f"Concurrent Tab {cid}",
                            extraction_route="uia",
                        ),
                        ui_text=f"Concurrent write test {cid}",
                        skip_duplicates=False,
                    )
            except Exception as exc:
                thread_errors.append(exc)

        workers = [
            threading.Thread(target=_reader_worker),
            threading.Thread(target=_reader_worker),
            threading.Thread(target=_writer_worker, args=(1,)),
            threading.Thread(target=_writer_worker, args=(2,)),
        ]
        for w in workers:
            w.start()
        for w in workers:
            w.join(timeout=5.0)
        assert thread_errors == []

        # Slow summarizer to verify _summarize_req_id cancels cleanly on card switch
        summarize_started = threading.Event()
        summarize_release = threading.Event()
        jumped_targets: list[str] = []

        def _slow_summarizer(text: str, _ctx: str) -> str:
            summarize_started.set()
            summarize_release.wait(timeout=3.0)
            return f"Delayed summary for: {text[:40]}"

        controller = SpotlightController(
            HybridSearcher(conn, embedder=indexer.embedder),
            jump_executor=lambda act: jumped_targets.append(act.target or "") or True,
            summarizer=_slow_summarizer,
        )
        app = SpotlightPopupApp(controller, enable_global_hotkey=False)
        try:
            # Load initial cards via background search worker
            app._perform_search(reset_window=True)
            assert _pump_tk_until(app.root, lambda: len(app.entries) >= 2)

            # Simulate rapid letter-by-letter typing with 220ms debounce
            phrase = "shoes"
            scheduled_ids: list[str] = []
            for i in range(1, len(phrase) + 1):
                app.query_var.set(phrase[:i])
                app._on_query_key_release(SimpleNamespace(keysym=phrase[i - 1]))
                if app._search_after_id is not None:
                    scheduled_ids.append(app._search_after_id)
            assert app._search_gen >= len(phrase)

            # Wait for 220ms debounce + background search to populate "shoes" hit
            assert _pump_tk_until(
                app.root,
                lambda: len(app.entries) == 1 and app.entries[0].capture_id == "cap_shoes",
                timeout_s=3.0,
            )

            # Pressing Enter while a new search is still loading activates current match safely
            app.query_var.set("shirts")
            app._on_query_key_release(SimpleNamespace(keysym="s"))
            assert app._on_activate() == "break"
            assert len(jumped_targets) == 1
            assert jumped_targets[0] == "https://www.myntra.com/shoes/nike/111/buy"

            # Re-open / clear query to show multiple cards, start Summarize on card 0, then switch to card 1
            app.show()
            app._clear_query()
            assert _pump_tk_until(app.root, lambda: len(app.entries) >= 2)
            card0_id = app.entries[0].capture_id
            card1_id = app.entries[1].capture_id

            app._on_summarize()
            assert summarize_started.wait(timeout=2.0)
            req_before_switch = app._summarize_req_id
            assert str(app.summarize_btn.cget("state")) == "disabled"
            assert app.summarize_btn.cget("text") == "Summarizing..."

            # Switch to card 1 while Ollama is still running -> invalidates req_before_switch!
            app._select_index(1)
            assert app._summarize_req_id > req_before_switch
            assert str(app.summarize_btn.cget("state")) == "normal"
            assert app.summarize_btn.cget("text") == "Summarize"

            # Release delayed worker -> stale result MUST NOT overwrite card 0 or card 1
            summarize_release.set()
            assert _pump_tk_until(app.root, lambda: False, timeout_s=0.15) is False
            assert controller.get_cached_summary(card0_id) is None
            assert controller.get_cached_summary(card1_id) is None
            assert app._active_entry is not None and app._active_entry.capture_id == card1_id
        finally:
            summarize_release.set()
            app.shutdown()
    finally:
        conn.close()
