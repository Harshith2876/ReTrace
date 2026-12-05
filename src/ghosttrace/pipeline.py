"""End-to-end single-tick zero-disk ingestion pipeline for GhostTrace."""

from __future__ import annotations

import json
import sqlite3
import time
import uuid
from pathlib import Path
from typing import Callable, Literal

from pydantic import BaseModel

from ghosttrace.capture.media_filter import (
    PowerStatus,
    evaluate_media_filter,
    get_power_status,
)
from ghosttrace.capture.phash import SettleDebouncer, compute_phash
from ghosttrace.capture.ram_capture import CapturedFrame, FrameProvider, MssFrameProvider, clone_frame_for_vlm
from ghosttrace.capture.vlm_queue import LatestFrameVLMQueue
from ghosttrace.config import GhostTraceConfig, load_config
from ghosttrace.extractors.ocr_router import OCRProvider, WinOCRProvider, run_conditional_ocr
from ghosttrace.extractors.uia_windows import (
    UIAProvider,
    WindowsUIAProvider,
    extract_url_from_text_fallback,
    has_url_title_product_id_conflict,
)
from ghosttrace.extractors.vlm_runner import (
    NullVisionExtractor,
    OllamaSmolVLMExtractor,
    VLMCooldownTracker,
    VisionExtractor,
    VisionPayload,
    should_run_vlm,
)
from ghosttrace.privacy.privacy_gate import evaluate_privacy
from ghosttrace.schemas import CaptureRecord
from ghosttrace.storage.indexer import (
    CaptureIndexer,
    TextEmbedder,
    extract_shopping_product_meta,
    get_latest_product_meta_for_uri,
    is_shopping_domain,
)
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
    app_name: str = ""
    window_title: str = ""
    source_uri: str | None = None
    capture_id: str | None = None
    session_id: str | None = None
    chunk_count: int = 0
    extraction_route: str | None = None
    ocr_ran: bool = False
    vlm_ran: bool = False
    vlm_queued: bool = False
    phash_hex: str | None = None
    frame_wiped: bool = True


_APP_FRIENDLY_ALIASES: dict[str, str] = {
    "google chrome": "chrome.exe",
    "microsoft edge": "msedge.exe",
    "brave browser": "brave.exe",
    "visual studio code": "code.exe",
    "vs code": "code.exe",
    "vscode": "code.exe",
    "windows terminal": "windowsterminal.exe",
    "powershell": "powershell.exe",
    "adobe acrobat": "acrobat.exe",
    "microsoft powerpoint": "powerpnt.exe",
    "powerpoint": "powerpnt.exe",
}


def _app_name_variants(name: str) -> set[str]:
    """Return normalized executable and friendly-name variants for case-insensitive matching."""
    lower = name.strip().lower()
    if not lower:
        return set()
    variants = {lower}
    if lower in _APP_FRIENDLY_ALIASES:
        alias = _APP_FRIENDLY_ALIASES[lower]
        variants.add(alias)
        variants.add(alias.removesuffix(".exe"))
    if lower.endswith(".exe"):
        stem = lower[:-4]
        variants.add(stem)
    else:
        variants.add(f"{lower}.exe")
    no_space = lower.replace(" ", "")
    variants.add(no_space)
    if no_space.endswith(".exe"):
        variants.add(no_space[:-4])
    return {v for v in variants if v}


_TITLE_APP_CUES: tuple[tuple[str, str], ...] = (
    ("google chrome", "chrome.exe"),
    ("microsoft edge", "msedge.exe"),
    ("brave", "brave.exe"),
    ("visual studio code", "code.exe"),
    ("windows terminal", "windowsterminal.exe"),
    ("windows powershell", "powershell.exe"),
    ("powershell", "powershell.exe"),
    ("command prompt", "cmd.exe"),
    ("adobe acrobat", "acrobat.exe"),
    ("powerpoint", "powerpnt.exe"),
)


def _is_own_spotlight_window(window_title: str) -> bool:
    title_lower = window_title.strip().lower()
    return title_lower in {"ghosttrace", "ghosttrace recall"} or title_lower.startswith(
        "ghosttrace spotlight"
    )


def _is_desktop_shell_window(app_name: str, window_title: str) -> bool:
    app_lower = (app_name or "").strip().lower()
    title_clean = (window_title or "").strip()
    title_lower = title_clean.lower()
    if title_lower in {"program manager", "task switching"}:
        return True
    if app_lower == "explorer.exe" and not title_clean:
        return True
    return False


def _title_matches_allowlist(window_title: str, allowed_variants: set[str]) -> bool:
    title_lower = window_title.strip().lower()
    if not title_lower or not allowed_variants:
        return False
    for cue, exe_name in _TITLE_APP_CUES:
        if cue in title_lower and (_app_name_variants(exe_name) & allowed_variants):
            return True
    return any(len(v) >= 4 and not v.endswith(".exe") and v in title_lower for v in allowed_variants)


def _resolve_db_path_from_conn(conn: sqlite3.Connection) -> Path | None:
    """Resolve the underlying SQLite file path from an open connection, or None if in-memory."""
    try:
        rows = conn.execute("PRAGMA database_list").fetchall()
        for row in rows:
            name = row["name"] if isinstance(row, sqlite3.Row) else row[1]
            file_path = row["file"] if isinstance(row, sqlite3.Row) else row[2]
            if name == "main" and file_path:
                return Path(str(file_path))
    except Exception:
        pass
    return None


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
        vlm_queue: LatestFrameVLMQueue | None = None,
        async_vlm: bool = False,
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
        if vlm_extractor is not None:
            self.vlm_extractor: VisionExtractor = vlm_extractor
        elif self.config.vlm.vlm_enabled:
            self.vlm_extractor = OllamaSmolVLMExtractor(self.config.vlm)
        else:
            self.vlm_extractor = NullVisionExtractor()
        self.power_reader = power_reader
        self._vlm_paused_low_battery: bool = False

        self.debouncer = SettleDebouncer(self.config.capture)
        self.session_tracker = SessionTracker(conn, self.config.session)
        self.indexer = CaptureIndexer(
            conn,
            embedder=embedder,
            config=self.config.indexing,
        )
        self.vlm_limiter = VLMCooldownTracker(
            max_calls_per_min=self.config.vlm.vlm_max_calls_per_min
        )
        self.vlm_queue: LatestFrameVLMQueue | None = None
        self._owns_vlm_queue: bool = False
        if vlm_queue is not None:
            self.vlm_queue = vlm_queue
            self._owns_vlm_queue = False
        elif (
            async_vlm
            and self.config.vlm.vlm_enabled
            and not isinstance(self.vlm_extractor, NullVisionExtractor)
        ):
            resolved_db = _resolve_db_path_from_conn(conn)
            if resolved_db is None:
                cfg_db = self.config.resolve_db_path()
                if str(cfg_db) != ":memory:":
                    resolved_db = cfg_db if isinstance(cfg_db, Path) else Path(cfg_db)
            self.vlm_queue = LatestFrameVLMQueue(
                self.vlm_extractor,
                db_path=resolved_db,
                embedder=self.indexer.embedder,
                indexing_config=self.config.indexing,
                privacy_config=self.config.privacy,
                vlm_config=self.config.vlm,
                rate_limiter=self.vlm_limiter,
            )
            self._owns_vlm_queue = True

    def stop(self, timeout: float = 5.0) -> None:
        """Cleanly shut down any owned background VLM worker and wipe waiting buffers."""
        if self.vlm_queue is not None and self._owns_vlm_queue:
            self.vlm_queue.stop(timeout=timeout)

    def tick(
        self,
        *,
        timestamp_ms: int | None = None,
        is_idle_or_locked: bool = False,
    ) -> TickResult:
        """Execute one capture-and-ingestion cycle without writing images to disk."""
        ts = timestamp_ms if timestamp_ms is not None else int(time.time() * 1000)
        frame = self.frame_provider.capture_frame(timestamp_ms=ts)
        staged_vlm_frame: CapturedFrame | None = None

        try:
            uia = self.uia_provider.inspect_foreground()

            if _is_own_spotlight_window(uia.window_title):
                return TickResult(
                    status="filtered_app",
                    reason="Skipped frame: GhostTrace Spotlight popup window.",
                    app_name=uia.app_name,
                    window_title=uia.window_title,
                    frame_wiped=True,
                )

            if _is_desktop_shell_window(uia.app_name, uia.window_title):
                return TickResult(
                    status="filtered_app",
                    reason="Skipped frame: desktop shell idle window.",
                    app_name=uia.app_name,
                    window_title=uia.window_title,
                    frame_wiped=True,
                )

            if (
                uia.app_name.strip().lower()
                in {"chrome.exe", "msedge.exe", "brave.exe", "firefox.exe", "opera.exe"}
                and has_url_title_product_id_conflict(uia.source_uri, uia.window_title)
            ):
                return TickResult(
                    status="debounced",
                    reason="Skipped unsettled mid-transition browser tab: window title product ID conflicts with URL.",
                    app_name=uia.app_name,
                    window_title=uia.window_title,
                    source_uri=None,
                    frame_wiped=True,
                )

            # Stage 0: App allowlist check (empty list captures all apps)
            allowed_variants: set[str] = set()
            for app in self.config.capture.allowed_apps:
                allowed_variants.update(_app_name_variants(app))
            app_variants = _app_name_variants(uia.app_name)
            title_allowed = (
                uia.app_name.strip().lower() == "unknown"
                and _title_matches_allowlist(uia.window_title, allowed_variants)
            )
            if allowed_variants and not (app_variants & allowed_variants) and not title_allowed:
                return TickResult(
                    status="filtered_app",
                    reason=f"Skipped frame: app '{uia.app_name}' is not in allowed_apps.",
                    app_name=uia.app_name,
                    window_title=uia.window_title,
                    frame_wiped=True,
                )

            # Stage 1: Fullscreen, active media/video, and idle/lock filter
            if not self.config.capture.bypass_media_filter:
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
                        app_name=uia.app_name,
                        window_title=uia.window_title,
                        source_uri=uia.source_uri,
                        frame_wiped=True,
                    )

            # Stage 2: Perceptual hash + settle debounce + rate limit
            power: PowerStatus = get_power_status(
                capture_config=self.config.capture,
                vlm_config=self.config.vlm,
                battery_reader=self.power_reader,
                was_vlm_paused_low_battery=self._vlm_paused_low_battery,
            )
            self._vlm_paused_low_battery = power.is_vlm_low_battery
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
                    app_name=uia.app_name,
                    window_title=uia.window_title,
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

            # Tier 3: Selective VLM (async queue when wired, else synchronous fallback)
            vlm_payload: VisionPayload | None = None
            vlm_ran = False
            vlm_queued = False
            if self.config.vlm.vlm_enabled and not isinstance(
                self.vlm_extractor, NullVisionExtractor
            ):
                vlm_needed, _vlm_reason = should_run_vlm(
                    uia,
                    ocr_text,
                    power_status=power,
                    config=self.config.vlm,
                    rate_limiter=self.vlm_limiter,
                )
                if vlm_needed:
                    if self.vlm_queue is not None:
                        staged_vlm_frame = clone_frame_for_vlm(
                            frame,
                            max_dim=self.config.vlm.vlm_max_dim,
                        )
                    else:
                        self.vlm_limiter.record()
                        vlm_payload = self.vlm_extractor.extract(frame, uia, ocr_text)
                        vlm_ran = vlm_payload is not None
        finally:
            # Strictly wipe raw pixel buffers from RAM before privacy/DB persistence
            frame.wipe()

        try:
            # Stage 3: Privacy Gate evaluation
            vlm_summary = vlm_payload.visual_summary if vlm_payload is not None else ""
            if not self.config.privacy.bypass_privacy_gate:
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
                        app_name=uia.app_name,
                        window_title=uia.window_title,
                        source_uri=uia.source_uri,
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

            # Layer 3 OCR URL fallback when browser UIA missed source_uri
            resolved_source_uri = uia.source_uri
            if (
                resolved_source_uri is None
                and ocr_text
                and uia.app_name.strip().lower()
                in {"chrome.exe", "msedge.exe", "brave.exe", "firefox.exe", "opera.exe"}
            ):
                resolved_source_uri = extract_url_from_text_fallback(
                    ocr_text,
                    window_title=uia.window_title,
                )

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
                source_uri=resolved_source_uri,
            )

            structured_payload: dict[str, object] = {}
            if vlm_payload is not None:
                structured_payload = json.loads(
                    vlm_payload.to_compact_json(self.config.vlm.max_payload_bytes)
                )
            if uia.open_tabs:
                structured_payload["open_tabs"] = list(uia.open_tabs)
            if is_shopping_domain(resolved_source_uri):
                uia_meta_text = "\n".join(
                    p for p in (uia.window_title, uia.ui_text) if p and p.strip()
                )
                product_meta = extract_shopping_product_meta(
                    uia_meta_text,
                    resolved_source_uri,
                )
                if ocr_text and ocr_text.strip():
                    ocr_meta = extract_shopping_product_meta(ocr_text, resolved_source_uri)
                    for field in ("price", "mrp", "discount", "coupon"):
                        if not product_meta.get(field) and ocr_meta.get(field):
                            product_meta[field] = ocr_meta[field]
                inherited_meta = get_latest_product_meta_for_uri(self.conn, resolved_source_uri)
                for field in ("price", "mrp", "discount", "coupon"):
                    if not product_meta.get(field) and inherited_meta.get(field):
                        product_meta[field] = inherited_meta[field]
                if product_meta:
                    structured_payload["product_meta"] = product_meta
            structured_json = (
                json.dumps(structured_payload, ensure_ascii=False, separators=(",", ":"))
                if structured_payload
                else None
            )

            capture = CaptureRecord(
                capture_id=f"cap_{uuid.uuid4().hex[:16]}",
                session_id=session.session_id,
                captured_at_ms=frame.captured_at_ms,
                phash_hex=phash_hex,
                app_name=uia.app_name,
                window_title=uia.window_title,
                source_uri=resolved_source_uri,
                source_locator=uia.source_locator,
                extraction_route=extraction_route,
                structured_json=structured_json,
                session_topic_snap=session.session_topic,
            )

            if uia.ui_text and uia.ui_text.strip():
                effective_ui_text: str | None = uia.ui_text.strip()
            elif ocr_text and ocr_text.strip():
                effective_ui_text = None
            elif vlm_payload is not None and vlm_payload.visual_summary:
                effective_ui_text = None
            else:
                header_parts = [p.strip() for p in (uia.app_name, uia.window_title) if p and p.strip()]
                effective_ui_text = " | ".join(header_parts) or None

            index_res = self.indexer.index_capture(
                capture,
                visual_summary=vlm_payload.visual_summary if vlm_payload is not None else None,
                ui_text=effective_ui_text,
                ocr_text=ocr_text or None,
                topic=session.session_topic,
                open_tabs=uia.open_tabs or None,
            )
            if not index_res.indexed:
                return TickResult(
                    status="skipped_duplicate",
                    reason=index_res.skipped_reason or "Skipped duplicate capture.",
                    app_name=uia.app_name,
                    window_title=uia.window_title,
                    source_uri=resolved_source_uri,
                    session_id=session.session_id,
                    extraction_route=extraction_route,
                    ocr_ran=ocr_ran,
                    vlm_ran=vlm_ran,
                    phash_hex=phash_hex,
                    frame_wiped=frame.wiped,
                )

            if (
                staged_vlm_frame is not None
                and self.vlm_queue is not None
                and index_res.capture_id is not None
            ):
                vlm_queued = self.vlm_queue.submit(
                    capture_id=index_res.capture_id,
                    frame=staged_vlm_frame,
                    uia=uia,
                    ocr_text=ocr_text,
                )

            return TickResult(
                status="indexed",
                reason="Capture extracted, privacy-cleared, and indexed.",
                app_name=uia.app_name,
                window_title=uia.window_title,
                source_uri=resolved_source_uri,
                capture_id=index_res.capture_id,
                session_id=session.session_id,
                chunk_count=index_res.chunk_count,
                extraction_route=extraction_route,
                ocr_ran=ocr_ran,
                vlm_ran=vlm_ran,
                vlm_queued=vlm_queued,
                phash_hex=phash_hex,
                frame_wiped=frame.wiped,
            )
        finally:
            if staged_vlm_frame is not None:
                staged_vlm_frame.wipe()
