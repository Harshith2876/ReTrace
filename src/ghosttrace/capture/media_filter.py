"""Stage 1 ingestion filter: fullscreen, active media/video, idle/lock, and power throttling."""

from __future__ import annotations

from typing import Callable
from urllib.parse import urlparse

from pydantic import BaseModel

from ghosttrace.config import CaptureConfig, VLMConfig, load_config


class PowerStatus(BaseModel):
    """Battery and power-aware throttling status."""

    on_battery: bool = False
    percent: float | None = None
    is_low_battery: bool = False
    is_vlm_low_battery: bool = False
    debounce_multiplier: float = 1.0
    pause_vlm: bool = False
    vlm_pause_reason: str | None = None


class MediaFilterResult(BaseModel):
    """Outcome of Stage 1 media, fullscreen, and idle filtering."""

    allowed: bool
    reason: str
    matched_rule: str | None = None


def get_power_status(
    *,
    capture_config: CaptureConfig | None = None,
    vlm_config: VLMConfig | None = None,
    battery_reader: Callable[[], object | None] | None = None,
    was_vlm_paused_low_battery: bool = False,
) -> PowerStatus:
    """Inspect system battery state via ``psutil`` (with safe desktop fallback)."""
    full_cfg = load_config() if (capture_config is None or vlm_config is None) else None
    cap_cfg = capture_config if capture_config is not None else full_cfg.capture  # type: ignore[union-attr]
    v_cfg = vlm_config if vlm_config is not None else full_cfg.vlm  # type: ignore[union-attr]

    battery = None
    if battery_reader is not None:
        battery = battery_reader()
    else:
        try:
            import psutil

            battery = psutil.sensors_battery()
        except Exception:
            battery = None

    if battery is None:
        return PowerStatus()

    plugged = getattr(battery, "power_plugged", True)
    percent = getattr(battery, "percent", None)
    on_battery = not bool(plugged)
    if not on_battery or percent is None:
        pause_vlm = bool(on_battery and v_cfg.vlm_pause_on_battery)
        return PowerStatus(
            on_battery=on_battery,
            percent=float(percent) if percent is not None else None,
            pause_vlm=pause_vlm,
            vlm_pause_reason="Paused VLM extraction on battery power." if pause_vlm else None,
        )

    pct = float(percent)
    is_low = pct <= float(cap_cfg.low_battery_percent)

    vlm_threshold = float(v_cfg.vlm_low_battery_percent)
    hysteresis = max(0.0, float(v_cfg.vlm_low_battery_hysteresis_percent))
    resume_threshold = min(100.0, vlm_threshold + hysteresis)
    if was_vlm_paused_low_battery:
        is_vlm_low = pct < resume_threshold
    else:
        is_vlm_low = pct < vlm_threshold

    pause_on_low = bool(is_vlm_low and v_cfg.vlm_pause_on_low_battery)
    pause_vlm = bool(v_cfg.vlm_pause_on_battery or pause_on_low)
    pause_reason: str | None = None
    if v_cfg.vlm_pause_on_battery:
        pause_reason = "Paused VLM extraction on battery power."
    elif pause_on_low:
        if was_vlm_paused_low_battery and pct >= vlm_threshold:
            pause_reason = (
                f"Paused VLM: low battery hysteresis ({pct:.0f}% < {resume_threshold:.0f}%)."
            )
        else:
            pause_reason = f"Paused VLM: low battery ({pct:.0f}% < {vlm_threshold:.0f}%)."

    return PowerStatus(
        on_battery=True,
        percent=pct,
        is_low_battery=is_low,
        is_vlm_low_battery=is_vlm_low,
        debounce_multiplier=cap_cfg.low_battery_debounce_multiplier if is_low else 1.0,
        pause_vlm=pause_vlm,
        vlm_pause_reason=pause_reason,
    )


def is_fullscreen_window(
    window_bounds: tuple[int, int, int, int] | None,
    screen_size: tuple[int, int] | None,
) -> bool:
    """Return True if ``window_bounds`` (left, top, right, bottom) covers the screen."""
    if not window_bounds or not screen_size:
        return False
    left, top, right, bottom = window_bounds
    screen_w, screen_h = screen_size
    if screen_w <= 0 or screen_h <= 0:
        return False
    win_w = max(0, right - left)
    win_h = max(0, bottom - top)
    return (
        left <= 0
        and top <= 0
        and win_w >= int(screen_w * 0.98)
        and win_h >= int(screen_h * 0.98)
    )


def _extract_hostname(source_uri: str | None) -> str:
    """Extract normalized lowercase hostname from a URI or bare domain."""
    if not source_uri:
        return ""
    candidate = source_uri.strip()
    if not candidate:
        return ""
    parsed = urlparse(candidate if "://" in candidate else f"https://{candidate}")
    return (parsed.hostname or "").lower().rstrip(".")


def _domain_matches(host: str, domain: str) -> bool:
    """Return True if ``host`` equals or is a subdomain of ``domain``."""
    target = domain.lower().strip().lstrip(".")
    if not host or not target:
        return False
    return host == target or host.endswith(f".{target}")


def _is_youtube_context(host: str, title_lower: str) -> bool:
    """Return True for YouTube URLs/titles so pHash settle/motion guard handles playback."""
    if host:
        return _domain_matches(host, "youtube.com") or _domain_matches(host, "youtu.be")
    return "youtube" in title_lower


def evaluate_media_filter(
    app_name: str | None,
    window_title: str | None,
    source_uri: str | None = None,
    *,
    is_fullscreen: bool = False,
    window_bounds: tuple[int, int, int, int] | None = None,
    screen_size: tuple[int, int] | None = None,
    is_idle_or_locked: bool = False,
    config: CaptureConfig | None = None,
) -> MediaFilterResult:
    """Stage 1 filter: skip fullscreen media portals, dedicated players, and idle/locked screens."""
    cfg = config if config is not None else load_config().capture

    app_lower = (app_name or "").strip().lower()
    title_lower = (window_title or "").strip().lower()
    uri_lower = (source_uri or "").strip().lower()
    host = _extract_hostname(source_uri)

    if is_idle_or_locked:
        return MediaFilterResult(
            allowed=False,
            reason="Skipped frame: system is idle or lock screen is active.",
            matched_rule="idle_or_locked",
        )

    for lock_kw in cfg.idle_lock_titles:
        kw = lock_kw.strip().lower()
        if kw and (kw in app_lower or kw in title_lower):
            return MediaFilterResult(
                allowed=False,
                reason=f"Skipped frame: lock/idle window matched '{lock_kw}'.",
                matched_rule=f"idle_lock_title:{lock_kw}",
            )

    blocked_apps = {
        app.strip().lower()
        for app in (*cfg.blocked_media_apps, *cfg.media_blocked_apps)
        if app.strip()
    }
    if app_lower and app_lower in blocked_apps:
        return MediaFilterResult(
            allowed=False,
            reason=f"Skipped frame: active media player app '{app_name}'.",
            matched_rule=f"media_blocked_app:{app_lower}",
        )

    if is_fullscreen or is_fullscreen_window(window_bounds, screen_size):
        if host:
            for domain in cfg.fullscreen_media_domains:
                if _domain_matches(host, domain):
                    return MediaFilterResult(
                        allowed=False,
                        reason=f"Skipped frame: fullscreen media domain '{domain}'.",
                        matched_rule=f"fullscreen_media_domain:{domain}",
                    )
        if not _is_youtube_context(host, title_lower):
            return MediaFilterResult(
                allowed=False,
                reason="Skipped frame: active window is fullscreen.",
                matched_rule="fullscreen_window",
            )

    for media_kw in cfg.media_blocked_title_keywords:
        kw = media_kw.strip().lower()
        if kw and (kw in title_lower or kw in uri_lower):
            return MediaFilterResult(
                allowed=False,
                reason=f"Skipped frame: active media/video heuristic matched '{media_kw}'.",
                matched_rule=f"media_blocked_keyword:{media_kw}",
            )

    return MediaFilterResult(
        allowed=True,
        reason="Allowed: passed Stage 1 media, fullscreen, and idle filter.",
        matched_rule=None,
    )
