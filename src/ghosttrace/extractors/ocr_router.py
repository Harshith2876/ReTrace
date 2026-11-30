"""Tier 2 (Conditional Native OCR) wrapper and routing logic."""

from __future__ import annotations

import asyncio
from typing import Protocol

from ghosttrace.capture.ram_capture import CapturedFrame
from ghosttrace.config import ExtractionConfig, load_config
from ghosttrace.extractors.uia_windows import UIAContext


class OCRProvider(Protocol):
    """Protocol for in-RAM OCR text extraction."""

    def recognize(self, frame: CapturedFrame) -> str: ...


class WinOCRProvider:
    """Windows Native OCR wrapper using ``winocr`` strictly in RAM with safe fallback."""

    def __init__(self, language: str = "en") -> None:
        self.language = language

    def recognize(self, frame: CapturedFrame) -> str:
        if frame.wiped or frame.rgb_array is None:
            return ""
        try:
            import winocr  # type: ignore[import-not-found]
        except Exception:
            return ""

        img = frame.to_pil()
        try:
            sync_fn = getattr(winocr, "recognize_pil_sync", None)
            if callable(sync_fn):
                result = sync_fn(img, self.language)
            else:
                result = winocr.recognize_pil(img, self.language)
                if asyncio.iscoroutine(result):
                    result = asyncio.run(result)
            if isinstance(result, dict):
                return str(result.get("text", "")).strip()
            text = getattr(result, "text", None)
            if text:
                return str(text).strip()
            lines = getattr(result, "lines", None)
            if lines:
                return "\n".join(
                    str(getattr(line, "text", "") or "").strip() for line in lines
                ).strip()
            return ""
        except Exception:
            return ""
        finally:
            img.close()


_BROWSER_APPS = frozenset({"chrome.exe", "msedge.exe", "brave.exe", "firefox.exe", "opera.exe"})
_BROWSER_MIN_UIA_CHARS = 150


def crop_browser_frame_for_ocr(frame: CapturedFrame, uia: UIAContext) -> CapturedFrame:
    """Return an in-RAM cropped ``CapturedFrame`` covering browser document area only."""
    if frame.wiped or frame.rgb_array is None:
        return frame
    is_browser = uia.app_name.strip().lower() in _BROWSER_APPS or uia.document_bounds is not None
    if not is_browser or frame.height <= 250 or frame.width <= 120:
        return frame

    arr = frame.rgb_array
    h, w = arr.shape[:2]

    if uia.document_bounds is not None:
        left, top, right, bottom = uia.document_bounds
        x1 = max(0, min(w - 1, left))
        y1 = max(0, min(h - 1, top))
        x2 = max(x1 + 1, min(w, right))
        y2 = max(y1 + 1, min(h, bottom))
        if (x2 - x1) >= 100 and (y2 - y1) >= 100:
            return CapturedFrame(
                rgb_array=arr[y1:y2, x1:x2].copy(),
                width=x2 - x1,
                height=y2 - y1,
                captured_at_ms=frame.captured_at_ms,
            )

    # Fallback trim: remove top ~125px Chrome toolbar/tab strip and bottom ~50px taskbar
    y1 = min(125, h // 4)
    y2 = max(y1 + 100, h - min(50, h // 8))
    return CapturedFrame(
        rgb_array=arr[y1:y2, 0:w].copy(),
        width=w,
        height=y2 - y1,
        captured_at_ms=frame.captured_at_ms,
    )


def should_run_ocr(
    uia: UIAContext,
    config: ExtractionConfig | None = None,
) -> tuple[bool, str]:
    """Decide whether Tier 2 OCR is needed for the current UIA context."""
    cfg = config if config is not None else load_config().extraction

    app_lower = uia.app_name.strip().lower()
    title_lower = uia.window_title.strip().lower()
    uri_lower = (uia.source_uri or "").strip().lower()

    is_browser = app_lower in _BROWSER_APPS or uia.document_bounds is not None
    min_chars = max(cfg.min_uia_text_chars, _BROWSER_MIN_UIA_CHARS) if is_browser else cfg.min_uia_text_chars

    if len(uia.ui_text.strip()) < min_chars:
        return (
            True,
            f"UIA text is sparse ({len(uia.ui_text.strip())} < {min_chars} chars).",
        )

    for forced_app in cfg.ocr_force_apps:
        if forced_app.strip().lower() == app_lower and app_lower:
            return True, f"App '{uia.app_name}' configured for OCR enrichment."

    for kw in cfg.ocr_force_title_keywords:
        token = kw.strip().lower()
        if token and (token in title_lower or token in uri_lower):
            return True, f"Window/URI matched OCR trigger keyword '{kw}'."

    return False, "UIA text is sufficiently dense and app does not require OCR."


def run_conditional_ocr(
    frame: CapturedFrame,
    uia: UIAContext,
    provider: OCRProvider | None = None,
    config: ExtractionConfig | None = None,
) -> tuple[str, bool, str]:
    """Run OCR only when ``should_run_ocr`` approves. Returns ``(text, ran, reason)``."""
    needed, reason = should_run_ocr(uia, config=config)
    if not needed:
        return "", False, reason

    ocr = provider if provider is not None else WinOCRProvider()
    target_frame = crop_browser_frame_for_ocr(frame, uia)
    try:
        text = ocr.recognize(target_frame).strip()
        return text, True, reason
    finally:
        if target_frame is not frame:
            target_frame.wipe()
