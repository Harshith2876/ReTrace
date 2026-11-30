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


def should_run_ocr(
    uia: UIAContext,
    config: ExtractionConfig | None = None,
) -> tuple[bool, str]:
    """Decide whether Tier 2 OCR is needed for the current UIA context."""
    cfg = config if config is not None else load_config().extraction

    app_lower = uia.app_name.strip().lower()
    title_lower = uia.window_title.strip().lower()
    uri_lower = (uia.source_uri or "").strip().lower()

    if len(uia.ui_text.strip()) < cfg.min_uia_text_chars:
        return (
            True,
            f"UIA text is sparse ({len(uia.ui_text.strip())} < {cfg.min_uia_text_chars} chars).",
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
    text = ocr.recognize(frame).strip()
    return text, True, reason
