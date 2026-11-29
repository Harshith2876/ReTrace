"""End-to-end single-tick zero-disk ingestion pipeline for GhostTrace."""

from __future__ import annotations

import sqlite3
import time
import uuid
from typing import Callable, Literal

from pydantic import BaseModel

from ghosttrace.capture.media_filter import (
    PowerStatus,
    evaluate_media_filter,
    get_power_status,
)
from ghosttrace.capture.phash import SettleDebouncer, compute_phash
from ghosttrace.capture.ram_capture import FrameProvider, MssFrameProvider
from ghosttrace.config import GhostTraceConfig, load_config
from ghosttrace.extractors.ocr_router import OCRProvider, WinOCRProvider, run_conditional_ocr
from ghosttrace.extractors.uia_windows import UIAProvider, WindowsUIAProvider
from ghosttrace.extractors.vlm_runner import (
    NullVisionExtractor,
    VisionExtractor,
    VisionPayload,
    should_run_vlm,
)
from ghosttrace.privacy.privacy_gate import evaluate_privacy
from ghosttrace.schemas import CaptureRecord
from ghosttrace.storage.indexer import CaptureIndexer, TextEmbedder
from ghosttrace.storage.session_tracker import SessionTracker

TickStatus = Literal[
    "indexed",
    "filtered_app",
    "filtered_media",
    "debounced",
    "dropped_privacy",
    "skipped_duplicate",
]


class TickResult(BaseModel):
    """Structured outcome of a single ``IngestionPipeline.tick()`` execution."""

    status: TickStatus
    reason: str
    capture_id: str | None = None
    session_id: str | None = None
    chunk_count: int = 0
    extraction_route: str | None = None
    ocr_ran: bool = False
    vlm_ran: bool = False
    phash_hex: str | None = None
    frame_wiped: bool = True


class IngestionPipeline:
    """Orchestrates a single zero-disk capture -> filter -> extract -> privacy -> index tick."""

    def __init__(
        self,
        conn: sqlite3.Connection,
        *,
        config: GhostTraceConfig | None = None,
        frame_provider: FrameProvider | None = None,
        uia_provider: UIAProvider | None = None,
        ocr_provider: OCRProvider | None = None,
        vlm_extractor: VisionExtractor | None = None,
        embedder: TextEmbedder | None = None,
        power_reader: Callable[[], object | None] | None = None,
    ) -> None:
        self.conn = conn
        self.config = config if config is not None else load_config()
        self.frame_provider: FrameProvider = (
            frame_provider if frame_provider is not None else MssFrameProvider()
        )
        self.uia_provider: UIAProvider = (
            uia_provider if uia_provider is not None else WindowsUIAProvider()
        )
        self.ocr_provider: OCRProvider = (
            ocr_provider if ocr_provider is not None else WinOCRProvider()
        )
        self.vlm_extractor: VisionExtractor = (
            vlm_extractor if vlm_extractor is not None else NullVisionExtractor()
        )
        self.power_reader = power_reader

        self.debouncer = SettleDebouncer(self.config.capture)
        self.session_tracker = SessionTracker(conn, self.config.session)
        self.indexer = CaptureIndexer(
            conn,
            embedder=embedder,
            config=self.config.indexing,
        )

    def tick(
        self,
        *,
        timestamp_ms: int | None = None,
        is_idle_or_locked: bool = False,
    ) -> TickResult:
        """Execute one capture-and-ingestion cycle without writing images to disk."""
        ts = timestamp_ms if timestamp_ms is not None else int(time.time() * 1000)
        frame = self.frame_provider.capture_frame(timestamp_ms=ts)

        try:
            uia = self.uia_provider.inspect_foreground()

            # Stage 0: App allowlist check (empty list captures all apps)
            allowed_set = {
                app.strip().lower()
                for app in self.config.capture.allowed_apps
                if app.strip()
            }
            if allowed_set and uia.app_name.strip().lower() not in allowed_set:
                return TickResult(
                    status="filtered_app",
                    reason=f"Skipped frame: app '{uia.app_name}' is not in allowed_apps.",
                    frame_wiped=True,
                )

            # Stage 1: Fullscreen, active media/video, and idle/lock filter
            media_res = evaluate_media_filter(
                uia.app_name,
                uia.window_title,
                uia.source_uri,
                is_fullscreen=uia.is_fullscreen,
                window_bounds=uia.window_bounds,
                screen_size=uia.screen_size,
                is_idle_or_locked=is_idle_or_locked,
                config=self.config.capture,
            )
            if not media_res.allowed:
                return TickResult(
                    status="filtered_media",
                    reason=media_res.reason,
                    frame_wiped=True,
                )

            # Stage 2: Perceptual hash + settle debounce + rate limit
            power: PowerStatus = get_power_status(
                capture_config=self.config.capture,
                vlm_config=self.config.vlm,
                battery_reader=self.power_reader,
            )
            assert frame.rgb_array is not None
            phash_hex = compute_phash(frame.rgb_array)
            debounce_res = self.debouncer.update(
                phash_hex,
                frame.captured_at_ms,
                debounce_multiplier=power.debounce_multiplier,
            )
            if not debounce_res.emit:
                return TickResult(
                    status="debounced",
                    reason=debounce_res.reason,
                    phash_hex=phash_hex,
                    frame_wiped=True,
                )

            # Tier 2: Conditional Native OCR
            ocr_text, ocr_ran, _ocr_reason = run_conditional_ocr(
                frame,
                uia,
                provider=self.ocr_provider,
                config=self.config.extraction,
            )

            # Tier 3: Selective VLM (bypassed when vlm_enabled is False)
            vlm_payload: VisionPayload | None = None
            vlm_ran = False
            if self.config.vlm.vlm_enabled:
                vlm_needed, _vlm_reason = should_run_vlm(
                    uia,
                    ocr_text,
                    power_status=power,
                    config=self.config.vlm,
                )
                if vlm_needed:
                    vlm_payload = self.vlm_extractor.extract(frame, uia, ocr_text)
                    vlm_ran = vlm_payload is not None
        finally:
            # Strictly wipe raw pixel buffers from RAM before privacy/DB persistence
            frame.wipe()

        # Stage 3: Privacy Gate evaluation
        vlm_summary = vlm_payload.visual_summary if vlm_payload is not None else ""
        combined_text = "\n".join(
            part for part in (uia.ui_text, ocr_text, vlm_summary) if part and part.strip()
        )
        privacy_res = evaluate_privacy(
            uia.app_name,
            uia.window_title,
            uia.source_uri,
            combined_text,
            vlm_privacy_risk=vlm_payload.privacy_risk if vlm_payload is not None else "none",
            config=self.config.privacy,
        )
        if not privacy_res.allowed:
            return TickResult(
                status="dropped_privacy",
                reason=privacy_res.reason,
                ocr_ran=ocr_ran,
                vlm_ran=vlm_ran,
                phash_hex=phash_hex,
                frame_wiped=frame.wiped,
            )

        route_parts = ["uia"]
        if ocr_ran:
            route_parts.append("ocr")
        if vlm_ran:
            route_parts.append("vlm")
        extraction_route = "+".join(route_parts)

        topic_hint = (
            vlm_payload.visual_summary[:120]
            if vlm_payload is not None and vlm_payload.visual_summary
            else (uia.window_title or None)
        )
        session = self.session_tracker.get_or_create_session(
            app_name=uia.app_name,
            window_title=uia.window_title,
            timestamp_ms=frame.captured_at_ms,
            topic_hint=topic_hint,
        )

        structured_json = (
            vlm_payload.to_compact_json(self.config.vlm.max_payload_bytes)
            if vlm_payload is not None
            else None
        )
        capture = CaptureRecord(
            capture_id=f"cap_{uuid.uuid4().hex[:16]}",
            session_id=session.session_id,
            captured_at_ms=frame.captured_at_ms,
            phash_hex=phash_hex,
            app_name=uia.app_name,
            window_title=uia.window_title,
            source_uri=uia.source_uri,
            source_locator=uia.source_locator,
            extraction_route=extraction_route,
            structured_json=structured_json,
            session_topic_snap=session.session_topic,
        )

        index_res = self.indexer.index_capture(
            capture,
            visual_summary=vlm_payload.visual_summary if vlm_payload is not None else None,
            ui_text=uia.ui_text or None,
            ocr_text=ocr_text or None,
            topic=session.session_topic,
        )
        if not index_res.indexed:
            return TickResult(
                status="skipped_duplicate",
                reason=index_res.skipped_reason or "Skipped duplicate capture.",
                session_id=session.session_id,
                extraction_route=extraction_route,
                ocr_ran=ocr_ran,
                vlm_ran=vlm_ran,
                phash_hex=phash_hex,
                frame_wiped=frame.wiped,
            )

        return TickResult(
            status="indexed",
            reason="Capture extracted, privacy-cleared, and indexed.",
            capture_id=index_res.capture_id,
            session_id=session.session_id,
            chunk_count=index_res.chunk_count,
            extraction_route=extraction_route,
            ocr_ran=ocr_ran,
            vlm_ran=vlm_ran,
            phash_hex=phash_hex,
            frame_wiped=frame.wiped,
        )
