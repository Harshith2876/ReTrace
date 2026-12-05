"""Tier 3 (Selective VLM) extractor protocol, Ollama SmolVLM2 runner, and routing."""

from __future__ import annotations

import inspect
import json
import threading
import time
from collections import deque
from typing import Any, Callable, Protocol, Sequence

from pydantic import BaseModel, Field

from ghosttrace.capture.media_filter import PowerStatus, get_power_status
from ghosttrace.capture.ram_capture import CapturedFrame
from ghosttrace.config import VLMConfig, load_config
from ghosttrace.extractors.uia_windows import UIAContext
from ghosttrace.schemas import PrivacyRisk

VLM_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "screen_type": {
            "type": "string",
            "enum": [
                "diagram",
                "shopping",
                "media_player",
                "photo",
                "slides_doc",
                "code_terminal",
                "other",
            ],
        },
        "visual_summary": {"type": "string"},
        "key_entities": {"type": "array", "items": {"type": "string"}},
        "privacy_risk": {"type": "string", "enum": ["none", "low", "high"]},
    },
    "required": ["screen_type", "visual_summary", "key_entities", "privacy_risk"],
}

VLM_DEFAULT_OPTIONS: dict[str, Any] = {
    "temperature": 0.2,
    "repeat_penalty": 1.25,
    "repeat_last_n": 64,
    "num_predict": 140,
    "num_ctx": 1024,
}

SUMMARY_DEFAULT_OPTIONS: dict[str, Any] = {
    "temperature": 0.0,
    "repeat_penalty": 1.15,
    "repeat_last_n": 64,
    "num_predict": 120,
    "num_ctx": 1024,
}

_BUILTIN_VISUAL_APPS: frozenset[str] = frozenset(
    {
        "photos.exe",
        "microsoft.photos.exe",
        "screensketch.exe",
        "powerpnt.exe",
        "spotify.exe",
        "figma.exe",
        "mspaint.exe",
    }
)

_BROWSER_APPS: frozenset[str] = frozenset(
    {
        "chrome.exe",
        "msedge.exe",
        "brave.exe",
        "firefox.exe",
        "opera.exe",
    }
)

_PDF_APPS: frozenset[str] = frozenset(
    {
        "acrobat.exe",
        "acrord32.exe",
        "foxitpdfreader.exe",
        "sumatrapdf.exe",
    }
)

_BUILTIN_SKIP_APPS: frozenset[str] = frozenset(
    {
        "code.exe",
        "windowsterminal.exe",
        "powershell.exe",
        "pwsh.exe",
        "cmd.exe",
        "explorer.exe",
        "notepad.exe",
        "notepad++.exe",
        "devenv.exe",
        "pycharm64.exe",
    }
)


def _wipe_bytearray(buf: bytearray | None) -> None:
    """Zero mutable byte buffers in place and release storage."""
    if buf is None:
        return
    try:
        if len(buf) > 0:
            mv = memoryview(buf)
            try:
                mv[:] = b"\x00" * len(mv)
            finally:
                mv.release()
        buf.clear()
    except Exception:
        pass


def _dedupe_entities(entities: Sequence[str], max_items: int = 6) -> list[str]:
    """Preserve order while removing empty and duplicate entities case-insensitively."""
    seen: set[str] = set()
    cleaned: list[str] = []
    for raw in entities:
        val = " ".join(str(raw).split()).strip()
        if not val:
            continue
        key = val.lower()
        if key in seen:
            continue
        seen.add(key)
        cleaned.append(val)
        if len(cleaned) >= max_items:
            break
    return cleaned


def _extract_message_content(response: Any) -> str:
    if isinstance(response, dict):
        return str(response.get("message", {}).get("content", "") or "")
    msg = getattr(response, "message", None)
    if msg is not None:
        return str(getattr(msg, "content", "") or "")
    return ""


def _call_ollama_chat(
    ollama_mod: Any,
    *,
    model: str,
    messages: list[dict[str, Any]],
    format: dict[str, Any] | None = None,
    options: dict[str, Any] | None = None,
    timeout_sec: float = 25.0,
) -> Any:
    """Invoke ``ollama.Client(timeout=...).chat`` or ``ollama.chat`` safely."""
    client_cls = getattr(ollama_mod, "Client", None)
    if callable(client_cls):
        client = client_cls(timeout=timeout_sec)
        chat_fn = client.chat
    else:
        chat_fn = ollama_mod.chat

    kwargs: dict[str, Any] = {
        "model": model,
        "messages": messages,
    }
    if format is not None:
        kwargs["format"] = format

    if options is not None:
        try:
            sig = inspect.signature(chat_fn)
            has_var_kw = any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
            )
            if has_var_kw or "options" in sig.parameters:
                kwargs["options"] = options
        except (TypeError, ValueError):
            kwargs["options"] = options

    return chat_fn(**kwargs)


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
        payload.key_entities = _dedupe_entities(payload.key_entities, max_items=12)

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


class VLMCooldownTracker:
    """Thread-safe sliding 60-second rate limiter for Tier 3 VLM calls."""

    def __init__(self, max_calls_per_min: int = 3) -> None:
        self.max_calls_per_min = max_calls_per_min
        self._lock = threading.Lock()
        self._timestamps: deque[float] = deque()

    def _prune_locked(self, now_s: float) -> None:
        cutoff = now_s - 60.0
        while self._timestamps and self._timestamps[0] <= cutoff:
            self._timestamps.popleft()

    def can_call(
        self,
        *,
        now_s: float | None = None,
        max_calls_per_min: int | None = None,
    ) -> bool:
        limit = self.max_calls_per_min if max_calls_per_min is None else max_calls_per_min
        if limit <= 0:
            return False
        ts = time.monotonic() if now_s is None else float(now_s)
        with self._lock:
            self._prune_locked(ts)
            return len(self._timestamps) < limit

    def record(self, *, now_s: float | None = None) -> None:
        ts = time.monotonic() if now_s is None else float(now_s)
        with self._lock:
            self._prune_locked(ts)
            self._timestamps.append(ts)

    def recent_count(self, *, now_s: float | None = None) -> int:
        ts = time.monotonic() if now_s is None else float(now_s)
        with self._lock:
            self._prune_locked(ts)
            return len(self._timestamps)


def _build_visual_prompt(uia: UIAContext, ocr_text: str) -> str:
    hints: list[str] = []
    if uia.app_name:
        hints.append(f"App={uia.app_name}")
    if uia.window_title:
        hints.append(f"Title={' '.join(uia.window_title.split())[:90]}")
    if uia.source_uri:
        hints.append(f"URL={uia.source_uri[:110]}")
    uia_hint = " ".join((uia.ui_text or "").split())[:150]
    ocr_hint = " ".join((ocr_text or "").split())[:150]
    if uia_hint:
        hints.append(f"UIA={uia_hint}")
    if ocr_hint:
        hints.append(f"OCR={ocr_hint}")
    context_line = " | ".join(hints)

    return (
        "Describe this screen's visual layout, colors, UI elements, diagrams, product appearance, "
        "photo subjects, or active media in 1 concise sentence. "
        "Do NOT transcribe long text already present in hints. "
        "List up to 4 unique key_entities with no duplicates. "
        "Set privacy_risk to 'high' if passwords, API keys, banking credentials, or sensitive PII are visible. "
        f"Context: {context_line}"
    )


def summarize_text_snapshot(
    text: str,
    neighbor_context: str = "",
    *,
    config: VLMConfig | None = None,
) -> str:
    """Summarize captured snapshot text + optional neighbor context via local Ollama."""
    cleaned_text = (text or "").strip()
    if not cleaned_text:
        return ""

    cfg = config if config is not None else load_config().vlm
    try:
        import ollama  # type: ignore[import-not-found]
    except Exception:
        return ""

    if ollama is None:
        return ""

    clipped_text = cleaned_text[:1800]
    clipped_neighbor = (neighbor_context or "").strip()[:500]
    prompt = (
        "Summarize ONLY the facts explicitly written in the screen text below in 2-3 short, factual bullet points. "
        "Include exact product names, prices/MRP, specs, error names, or chat topics "
        "(including Telugu/Hindi/English mixed chat). "
        "Never invent meetings, roles, or facts not written in the text.\n\n"
        f"Screen text:\n{clipped_text}"
    )
    if clipped_neighbor:
        prompt += f"\n\nAdjacent timeline context:\n{clipped_neighbor}"

    try:
        response = _call_ollama_chat(
            ollama,
            model=cfg.resolved_summary_model,
            messages=[{"role": "user", "content": prompt}],
            format=None,
            options=dict(SUMMARY_DEFAULT_OPTIONS),
            timeout_sec=float(cfg.vlm_timeout_sec),
        )
        return _extract_message_content(response).strip()
    except Exception:
        return ""


class OllamaSmolVLMExtractor:
    """Calls local ``SmolVLM2-256M`` via ``ollama`` using in-RAM JPEG bytes only."""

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

        if ollama is None:
            return None

        jpeg_buf: bytearray | None = None
        image_bytes: bytes | None = None
        try:
            jpeg_buf = bytearray(
                frame.to_jpeg_bytes(
                    quality=self.config.jpeg_quality,
                    max_dim=self.config.vlm_max_dim,
                )
            )
            image_bytes = bytes(jpeg_buf)
            prompt = _build_visual_prompt(uia, ocr_text)

            response = _call_ollama_chat(
                ollama,
                model=self.config.vlm_model,
                messages=[
                    {
                        "role": "user",
                        "content": prompt,
                        "images": [image_bytes],
                    }
                ],
                format=VLM_JSON_SCHEMA,
                options=dict(VLM_DEFAULT_OPTIONS),
                timeout_sec=float(self.config.vlm_timeout_sec),
            )
            content = _extract_message_content(response)
            if not content:
                return None
            payload = VisionPayload.model_validate_json(content)
            payload.key_entities = _dedupe_entities(payload.key_entities, max_items=6)
            compact = payload.to_compact_json(max_bytes=self.config.max_payload_bytes)
            return VisionPayload.model_validate_json(compact)
        except Exception:
            return None
        finally:
            _wipe_bytearray(jpeg_buf)
            image_bytes = None
            del jpeg_buf
            del image_bytes

    def summarize_text_snapshot(self, text: str, neighbor_context: str = "") -> str:
        """On-demand text summarization using this extractor's configured Ollama model."""
        return summarize_text_snapshot(text, neighbor_context, config=self.config)


def should_run_vlm(
    uia: UIAContext,
    ocr_text: str = "",
    *,
    power_status: PowerStatus | None = None,
    config: VLMConfig | None = None,
    recent_call_timestamps: Sequence[float] | None = None,
    now_s: float | None = None,
    rate_limiter: VLMCooldownTracker | None = None,
    record_if_allowed: bool = False,
    battery_reader: Callable[[], object | None] | None = None,
) -> tuple[bool, str]:
    """Route to Tier 3 VLM only on visual-first or sparse-UIA screens within power/rate budgets."""
    cfg = config if config is not None else load_config().vlm

    effective_power = power_status
    if effective_power is None:
        effective_power = get_power_status(vlm_config=cfg, battery_reader=battery_reader)

    if effective_power.pause_vlm or (cfg.vlm_pause_on_battery and effective_power.on_battery):
        return False, (effective_power.vlm_pause_reason or "Paused VLM extraction on battery power.")

    max_calls = int(cfg.vlm_max_calls_per_min)
    if effective_power.on_battery:
        max_calls = min(max_calls, int(cfg.vlm_max_calls_per_min_battery))
    if max_calls <= 0:
        return False, "Skipped VLM: vlm_max_calls_per_min <= 0."

    ts_now = time.monotonic() if now_s is None else float(now_s)
    if rate_limiter is not None:
        if not rate_limiter.can_call(now_s=ts_now, max_calls_per_min=max_calls):
            return False, f"Skipped VLM: per-minute cooldown ({max_calls}/min) reached."
    elif recent_call_timestamps is not None:
        active_calls = sum(1 for ts in recent_call_timestamps if (ts_now - float(ts)) < 60.0)
        if active_calls >= max_calls:
            return False, f"Skipped VLM: per-minute cooldown ({max_calls}/min) reached."

    app_lower = uia.app_name.strip().lower()
    title_lower = uia.window_title.strip().lower()
    uri_lower = (uia.source_uri or "").strip().lower()

    skip_apps = {a.strip().lower() for a in cfg.skip_plain_apps if a.strip()} | _BUILTIN_SKIP_APPS
    if app_lower and app_lower in skip_apps:
        return False, f"Skipped VLM: plain text/code/shell app '{uia.app_name}' covered by UIA+OCR."

    def _allow(reason: str) -> tuple[bool, str]:
        if record_if_allowed and rate_limiter is not None:
            rate_limiter.record(now_s=ts_now)
        return True, reason

    visual_apps = {a.strip().lower() for a in cfg.eligible_apps if a.strip()} | _BUILTIN_VISUAL_APPS
    if app_lower and app_lower in visual_apps:
        return _allow(f"Visual-first app matched '{uia.app_name}'.")

    for kw in cfg.eligible_title_keywords:
        token = kw.strip().lower()
        if token and (token in title_lower or token in uri_lower):
            return _allow(f"Visual-semantic title/URI keyword matched '{kw}'.")

    uia_len = len(uia.ui_text.strip())
    ocr_len = len(ocr_text.strip())
    total_text_len = uia_len + ocr_len

    is_browser_or_pdf = (
        app_lower in _BROWSER_APPS
        or app_lower in _PDF_APPS
        or ".pdf" in title_lower
        or ".pdf" in uri_lower
    )

    if is_browser_or_pdf:
        if uia_len >= 80 or total_text_len >= 220:
            return False, "Skipped VLM: dense UIA+OCR text already captures page content."
        return _allow("Sparse UIA text on browser/PDF screen; running VLM for visual context.")

    return False, "Skipped VLM: UIA+OCR text sufficiently captures screen semantics."
