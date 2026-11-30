"""Unit tests for 3-tier extraction router and end-to-end zero-disk pipeline."""

from __future__ import annotations

import sys
from types import ModuleType, SimpleNamespace

import numpy as np

from ghosttrace.capture.media_filter import PowerStatus
from ghosttrace.capture.ram_capture import CapturedFrame
from ghosttrace.config import load_config
from ghosttrace.extractors.ocr_router import run_conditional_ocr, should_run_ocr
from ghosttrace.extractors.uia_windows import (
    UIAContext,
    extract_youtube_timestamp_locator,
    normalize_source_metadata,
)
from ghosttrace.extractors.vlm_runner import (
    NullVisionExtractor,
    OllamaSmolVLMExtractor,
    VisionPayload,
    should_run_vlm,
)
from ghosttrace.pipeline import IngestionPipeline
from ghosttrace.recall.hybrid_search import HybridSearcher
from ghosttrace.storage.db import init_db


def _make_solid_frame(value: int, ts_ms: int) -> CapturedFrame:
    arr = np.full((64, 64, 3), value, dtype=np.uint8)
    # Add a quadrant contrast so pHash is non-trivial
    arr[:32, :32, :] = (value + 80) % 256
    return CapturedFrame(rgb_array=arr, width=64, height=64, captured_at_ms=ts_ms)


def test_uia_youtube_timestamp_and_local_file_locator_normalization() -> None:
    assert (
        extract_youtube_timestamp_locator("https://www.youtube.com/watch?v=dQw4w9WgXcQ&t=1m35s")
        == "t=95s"
    )
    assert extract_youtube_timestamp_locator("https://youtu.be/abc?t=42") == "t=42s"

    uri_ppt, loc_ppt = normalize_source_metadata(
        window_title="Q4_Roadmap.pptx - Slide 14 of 30",
        raw_uri=r"C:\Users\admin\Documents\Q4_Roadmap.pptx",
    )
    assert uri_ppt == "file:///C:/Users/admin/Documents/Q4_Roadmap.pptx"
    assert loc_ppt == "slide=14"

    uri_pdf, loc_pdf = normalize_source_metadata(
        window_title=r"D:\Papers\attention.pdf - Page 7 of 15",
    )
    assert uri_pdf == "file:///D:/Papers/attention.pdf"
    assert loc_pdf == "page=7"


def test_conditional_ocr_routing() -> None:
    # Sparse UIA text triggers OCR
    sparse_uia = UIAContext(
        app_name="chrome.exe",
        window_title="Blog Post",
        ui_text="Short title",
    )
    run_sparse, _ = should_run_ocr(sparse_uia)
    assert run_sparse is True

    # Dense UIA text on normal browser skips OCR
    dense_browser_uia = UIAContext(
        app_name="chrome.exe",
        window_title="Python Documentation",
        source_uri="https://docs.python.org/3/",
        ui_text="A" * 150,
    )
    run_dense, _ = should_run_ocr(dense_browser_uia)
    assert run_dense is False

    # Dense UIA text in PDF viewer or code/terminal still triggers OCR
    pdf_uia = UIAContext(
        app_name="Acrobat.exe",
        window_title="spec.pdf",
        ui_text="B" * 200,
    )
    run_pdf, _ = should_run_ocr(pdf_uia)
    assert run_pdf is True

    # run_conditional_ocr respects gating and skips provider when unneeded
    class _SpyOCR:
        called = False

        def recognize(self, frame: CapturedFrame) -> str:
            self.called = True
            return "OCR text"

    spy = _SpyOCR()
    frame = _make_solid_frame(40, 1000)
    text, ran, _ = run_conditional_ocr(frame, dense_browser_uia, provider=spy)
    assert ran is False
    assert text == ""
    assert spy.called is False


def test_selective_vlm_routing_and_compact_json_and_ollama_mock(monkeypatch) -> None:
    # Plain code editor and terminal skip VLM even if text mentions "diagram"
    code_uia = UIAContext(
        app_name="Code.exe",
        window_title="diagram_renderer.py - VS Code",
        ui_text="def render_diagram(): pass\n" + ("x" * 100),
    )
    run_code, _ = should_run_vlm(code_uia, ocr_text="def render_diagram():")
    assert run_code is False

    term_uia = UIAContext(
        app_name="WindowsTerminal.exe",
        window_title="PowerShell",
        ui_text="pytest -v passed 20 tests",
    )
    run_term, _ = should_run_vlm(term_uia)
    assert run_term is False

    # Diagram / shopping / slides trigger VLM
    figma_uia = UIAContext(
        app_name="chrome.exe",
        window_title="System Architecture - Figma",
        source_uri="https://www.figma.com/file/123",
        ui_text="Share Export Frame 1",
    )
    run_figma, _ = should_run_vlm(figma_uia)
    assert run_figma is True

    # Low battery pauses VLM
    run_low_bat, _ = should_run_vlm(
        figma_uia,
        power_status=PowerStatus(on_battery=True, percent=10, is_low_battery=True, pause_vlm=True),
    )
    assert run_low_bat is False

    # VisionPayload enforces < 1800 bytes compact JSON
    oversized = VisionPayload(
        screen_type="diagram",
        visual_summary="Architecture diagram " * 120,
        key_entities=[f"Entity_{i}" for i in range(40)],
        privacy_risk="none",
    )
    compact = oversized.to_compact_json(max_bytes=1800)
    assert len(compact.encode("utf-8")) <= 1800

    # Mock ollama module to verify in-RAM JPEG bytes without disk access
    captured_call: dict = {}

    def _fake_chat(*, model, messages, format):
        captured_call["model"] = model
        captured_call["images"] = messages[0]["images"]
        captured_call["format"] = format
        return {
            "message": {
                "content": VisionPayload(
                    screen_type="diagram",
                    visual_summary="Microservices sequence diagram showing auth gateway",
                    key_entities=["AuthGateway", "SQLite"],
                    privacy_risk="none",
                ).to_compact_json()
            }
        }

    fake_ollama = ModuleType("ollama")
    fake_ollama.chat = _fake_chat  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "ollama", fake_ollama)

    frame = _make_solid_frame(120, 1000)
    extractor = OllamaSmolVLMExtractor()
    payload = extractor.extract(frame, figma_uia)
    assert payload is not None
    assert payload.screen_type == "diagram"
    assert captured_call["model"] == "smolvlm2:500m"
    assert isinstance(captured_call["images"][0], bytes)
    assert captured_call["images"][0].startswith(b"\xff\xd8")

    # NullVisionExtractor fallback
    assert NullVisionExtractor().extract(frame, figma_uia) is None


class _MockFrameProvider:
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


def test_end_to_end_pipeline_indexes_and_drops_sensitive_frames(tmp_path) -> None:
    db_path = tmp_path / "pipeline.sqlite3"
    conn = init_db(db_path)
    try:
        cfg = load_config(db_path_override=db_path)
        cfg.vlm.vlm_enabled = True
        cfg.capture.bypass_media_filter = False
        cfg.privacy.bypass_privacy_gate = False

        # Frame 1: Figma architecture diagram (passes Stage 1/2, runs OCR+VLM, indexed)
        base_frame = _make_solid_frame(60, 0)
        diagram_uia = UIAContext(
            app_name="chrome.exe",
            window_title="GhostTrace Architecture - Excalidraw",
            source_uri="https://excalidraw.com/#room=demo",
            ui_text="Canvas",
        )

        class _StubUIA:
            def __init__(self, ctx: UIAContext) -> None:
                self.ctx = ctx

            def inspect_foreground(self) -> UIAContext:
                return self.ctx

        class _StubOCR:
            def __init__(self, text: str) -> None:
                self.text = text

            def recognize(self, frame: CapturedFrame) -> str:
                return self.text

        class _StubVLM:
            def __init__(self, payload: VisionPayload) -> None:
                self.payload = payload

            def extract(self, frame: CapturedFrame, uia: UIAContext, ocr_text: str = "") -> VisionPayload:
                return self.payload

        uia_stub = _StubUIA(diagram_uia)
        ocr_stub = _StubOCR("Zero-Disk RAM Pipeline -> SQLite FTS5")
        vlm_stub = _StubVLM(
            VisionPayload(
                screen_type="diagram",
                visual_summary="System flowchart showing RAM capture flowing into SQLite FTS5",
                key_entities=["RAM Capture", "SQLite FTS5"],
                privacy_risk="none",
            )
        )

        pipeline = IngestionPipeline(
            conn,
            config=cfg,
            frame_provider=_MockFrameProvider(base_frame),
            uia_provider=uia_stub,
            ocr_provider=ocr_stub,
            vlm_extractor=vlm_stub,
        )

        # Tick 1 at t=0 -> debounced (starts settle timer)
        t1 = pipeline.tick(timestamp_ms=0)
        assert t1.status == "debounced"
        assert t1.frame_wiped is True

        # Tick 2 at t=1800 -> settled, extracted, privacy-cleared, indexed
        t2 = pipeline.tick(timestamp_ms=1800)
        assert t2.status == "indexed"
        assert t2.ocr_ran is True
        assert t2.vlm_ran is True
        assert t2.extraction_route == "uia+ocr+vlm"
        assert t2.chunk_count >= 3
        assert t2.frame_wiped is True

        # Verify zero image files written anywhere in tmp_path
        image_files = [
            p for p in tmp_path.rglob("*") if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp"}
        ]
        assert image_files == []

        # Verify searchable via HybridSearcher
        hits = HybridSearcher(conn).search("Excalidraw flowchart FTS5")
        assert len(hits) == 1
        assert hits[0].capture.capture_id == t2.capture_id

        # Frame 2: New visual state containing an AWS secret -> dropped by privacy gate before SQLite insert
        secret_arr = np.zeros((64, 64, 3), dtype=np.uint8)
        secret_arr[:, :32, :] = 255
        pipeline.frame_provider = _MockFrameProvider(
            CapturedFrame(rgb_array=secret_arr, width=64, height=64, captured_at_ms=5000)
        )
        uia_stub.ctx = UIAContext(
            app_name="Code.exe",
            window_title=".env - VS Code",
            ui_text="AWS_ACCESS_KEY_ID=AKIAIOSFODNN7EXAMPLE",
        )
        ocr_stub.text = "AWS_ACCESS_KEY_ID=AKIAIOSFODNN7EXAMPLE"

        assert pipeline.tick(timestamp_ms=5000).status == "debounced"
        t_secret = pipeline.tick(timestamp_ms=6800)
        assert t_secret.status == "dropped_privacy"
        assert t_secret.frame_wiped is True

        total_captures = conn.execute("SELECT COUNT(*) FROM captures").fetchone()[0]
        assert total_captures == 1
    finally:
        conn.close()
