"""Tier 3 (Selective VLM) extractor protocol, Ollama SmolVLM2 runner, and routing."""

from __future__ import annotations

import json
from typing import Literal, Protocol

from pydantic import BaseModel, Field

from ghosttrace.capture.media_filter import PowerStatus
from ghosttrace.capture.ram_capture import CapturedFrame
from ghosttrace.config import VLMConfig, load_config
from ghosttrace.extractors.uia_windows import UIAContext
from ghosttrace.schemas import PrivacyRisk

_VISUAL_TEXT_HINTS = (
    "diagram",
    "flowchart",
    "architecture",
    "chart",
    "graph",
    "slide",
    "add to cart",
    "buy now",
    "price",
    "checkout",
    "dashboard",
    "canvas",
)


class VisionPayload(BaseModel):
    """Compact structured output emitted by the selective VLM tier."""

    screen_type: str
    visual_summary: str
    key_entities: list[str] = Field(default_factory=list)
    privacy_risk: PrivacyRisk = "none"
    privacy_reason: str | None = None

    def to_compact_json(self, max_bytes: int = 1800) -> str:
        """Serialize payload to compact JSON guaranteed <= ``max_bytes`` UTF-8 bytes."""
        payload = self.model_copy(deep=True)

        def _dump(obj: VisionPayload) -> str:
            return json.dumps(obj.model_dump(), ensure_ascii=False, separators=(",", ":"))

        encoded = _dump(payload)
        while len(encoded.encode("utf-8")) > max_bytes and payload.key_entities:
            payload.key_entities.pop()
            encoded = _dump(payload)

        if len(encoded.encode("utf-8")) > max_bytes and payload.privacy_reason:
            payload.privacy_reason = payload.privacy_reason[:80]
            encoded = _dump(payload)

        base_summary = payload.visual_summary
        while len(encoded.encode("utf-8")) > max_bytes and len(base_summary) > 0:
            excess = len(encoded.encode("utf-8")) - max_bytes
            step = min(len(base_summary), max(4, excess + 3))
            base_summary = base_summary[:-step].rstrip()
            payload.visual_summary = f"{base_summary}..." if base_summary else "..."
            encoded = _dump(payload)

        return encoded


class VisionExtractor(Protocol):
    """Protocol for swappable local VLM visual-semantic extractors."""

    def extract(
        self,
        frame: CapturedFrame,
        uia: UIAContext,
        ocr_text: str = "",
    ) -> VisionPayload | None: ...


class NullVisionExtractor:
    """Deterministic no-op fallback when Ollama / local VLM is unavailable."""

    def extract(
        self,
        frame: CapturedFrame,
        uia: UIAContext,
        ocr_text: str = "",
    ) -> VisionPayload | None:
        return None


class OllamaSmolVLMExtractor:
    """Calls local ``smolvlm2:500m`` via ``ollama`` using in-RAM JPEG bytes only."""

    def __init__(self, config: VLMConfig | None = None) -> None:
        self.config = config if config is not None else load_config().vlm

    def extract(
        self,
        frame: CapturedFrame,
        uia: UIAContext,
        ocr_text: str = "",
    ) -> VisionPayload | None:
        if frame.wiped or frame.rgb_array is None:
            return None

        try:
            import ollama  # type: ignore[import-not-found]
        except Exception:
            return None

        jpeg_bytes = frame.to_jpeg_bytes(quality=self.config.jpeg_quality)
        prompt = (
            "Summarize the visual content of this desktop screenshot as compact JSON. "
            f"App: {uia.app_name}. Window: {uia.window_title}. "
            "Set privacy_risk to 'high' if passwords, secrets, banking, or sensitive PII are visible."
        )

        try:
            response = ollama.chat(
                model=self.config.model_name,
                messages=[
                    {
                        "role": "user",
                        "content": prompt,
                        "images": [jpeg_bytes],
                    }
                ],
                format=VisionPayload.model_json_schema(),
            )
            content = (
                response["message"]["content"]
                if isinstance(response, dict)
                else response.message.content
            )
            payload = VisionPayload.model_validate_json(content)
            # Re-validate after enforcing compact byte cap
            compact = payload.to_compact_json(max_bytes=self.config.max_payload_bytes)
            return VisionPayload.model_validate_json(compact)
        except Exception:
            return None
        finally:
            del jpeg_bytes


def should_run_vlm(
    uia: UIAContext,
    ocr_text: str = "",
    *,
    power_status: PowerStatus | None = None,
    config: VLMConfig | None = None,
) -> tuple[bool, str]:
    """Route to Tier 3 VLM only when visual semantics add value beyond UIA + OCR."""
    cfg = config if config is not None else load_config().vlm

    if power_status is not None and power_status.pause_vlm:
        return False, "Paused VLM extraction due to low battery."

    app_lower = uia.app_name.strip().lower()
    title_lower = uia.window_title.strip().lower()
    uri_lower = (uia.source_uri or "").strip().lower()
    combined_text_lower = f"{uia.ui_text}\n{ocr_text}".lower()

    for plain_app in cfg.skip_plain_apps:
        if plain_app.strip().lower() == app_lower and app_lower:
            return False, f"Skipped VLM: plain text/code app '{uia.app_name}' covered by UIA+OCR."

    for kw in cfg.eligible_title_keywords:
        token = kw.strip().lower()
        if token and (token in title_lower or token in uri_lower):
            return True, f"Visual-semantic title/URI keyword matched '{kw}'."

    for hint in _VISUAL_TEXT_HINTS:
        if hint in combined_text_lower:
            return True, f"Visual-semantic content hint matched '{hint}'."

    total_text_len = len(uia.ui_text.strip()) + len(ocr_text.strip())
    if total_text_len < 40:
        return True, "Sparse UIA+OCR text on non-plain app; running VLM for visual context."

    return False, "Skipped VLM: UIA+OCR text sufficiently captures screen semantics."
