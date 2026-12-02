"""Screenpipe-inspired HiDPI Spotlight drawer & fullscreen memory workspace."""

from __future__ import annotations

import ctypes
import json
import re
import signal
import sys
import threading
from datetime import datetime, timedelta
from typing import Any, Callable, Literal
from urllib.parse import urlparse

from pydantic import BaseModel, Field

from ghosttrace.config import RecallConfig, UIConfig, VLMConfig, load_config
from ghosttrace.extractors.vlm_runner import summarize_text_snapshot
from ghosttrace.recall.hybrid_search import HybridSearcher, SearchHit, clean_snippet
from ghosttrace.recall.query_parser import (
    QueryPlan,
    build_refined_query_string,
    parse_query_plan,
    refine_query_with_local_ai,
)
from ghosttrace.recall.source_jump import (
    JumpAction,
    app_display_name,
    execute_jump,
    resolve_jump_target,
    reveal_in_explorer,
)
from ghosttrace.recall.temporal_search import (
    ParsedTemporalQuery,
    TemporalAnchorInfo,
    TemporalOccurrence,
    TemporalReferenceInfo,
    TemporalRelation,
    TimelineItem,
    TimelineWindow,
    format_short_clock,
    format_window_label,
    get_global_timeline_window,
    list_around_cursor_page,
    parse_temporal_query,
)
from ghosttrace.schemas import CaptureRecord
from ghosttrace.storage.db import (
    connect_db,
    get_known_sources,
    list_timeline_cursor,
    resolve_db_path_from_conn,
)
from ghosttrace.storage.indexer import (
    format_product_meta_line,
    get_capture_on_demand_summary,
    save_capture_on_demand_summary,
)

# Win32 RegisterHotKey constants
MOD_ALT = 0x0001
MOD_CONTROL = 0x0002
MOD_SHIFT = 0x0004
MOD_WIN = 0x0008
MOD_NOREPEAT = 0x4000
WM_HOTKEY = 0x0312
PM_REMOVE = 0x0001

LayoutMode = Literal["drawer", "fullscreen"]

_VK_MAP: dict[str, int] = {
    "space": 0x20,
    "enter": 0x0D,
    "return": 0x0D,
    "tab": 0x09,
    "esc": 0x1B,
    "escape": 0x1B,
    **{chr(c): c for c in range(ord("A"), ord("Z") + 1)},
    **{str(d): ord(str(d)) for d in range(10)},
    **{f"f{i}": 0x6F + i for i in range(1, 13)},
}

_MOD_MAP: dict[str, int] = {
    "alt": MOD_ALT,
    "ctrl": MOD_CONTROL,
    "control": MOD_CONTROL,
    "shift": MOD_SHIFT,
    "win": MOD_WIN,
    "super": MOD_WIN,
}

_FRIENDLY_APP_NAMES: dict[str, str] = {
    "chrome.exe": "Chrome",
    "msedge.exe": "Edge",
    "brave.exe": "Brave",
    "firefox.exe": "Firefox",
    "opera.exe": "Opera",
    "code.exe": "VS Code",
    "devenv.exe": "Visual Studio",
    "pycharm64.exe": "PyCharm",
    "windowsterminal.exe": "Terminal",
    "powershell.exe": "PowerShell",
    "pwsh.exe": "PowerShell",
    "cmd.exe": "Command Prompt",
    "explorer.exe": "Explorer",
    "acrobat.exe": "Acrobat",
    "acrord32.exe": "Acrobat Reader",
    "powerpnt.exe": "PowerPoint",
    "winword.exe": "Word",
    "excel.exe": "Excel",
    "notepad.exe": "Notepad",
    "notepad++.exe": "Notepad++",
    "slack.exe": "Slack",
    "discord.exe": "Discord",
    "teams.exe": "Teams",
    "ms-teams.exe": "Teams",
    "spotify.exe": "Spotify",
    "whatsapp.root.exe": "WhatsApp",
    "whatsapp.exe": "WhatsApp",
    "antigravity.exe": "Antigravity",
    "snippingtool.exe": "Snipping Tool",
    "screensketch.exe": "Snipping Tool",
    "figma.exe": "Figma",
    "obsidian.exe": "Obsidian",
    "notion.exe": "Notion",
}

_BROWSER_TITLE_SUFFIX_RE = re.compile(
    r"\s*[-–—]\s*(?:Google Chrome|Microsoft Edge|Brave|Mozilla Firefox|Opera)\s*$",
    re.IGNORECASE,
)


def extract_highlight_terms(
    query: str,
    *,
    dismissed_filters: set[str] | None = None,
) -> list[str]:
    """Return cleaned keyword tokens from ``QueryPlan.fts_query`` for highlighting."""
    cleaned_query = (query or "").strip()
    if not cleaned_query:
        return []
    plan = parse_query_plan(cleaned_query, dismissed_filters=dismissed_filters)
    target_text = plan.fts_query
    if not target_text:
        return []
    tokens = [tok for tok in re.findall(r"[A-Za-z0-9_]+", target_text) if len(tok) >= 2]
    if not tokens:
        tokens = re.findall(r"[A-Za-z0-9_]+", target_text)
    return list(dict.fromkeys(tokens))


def find_highlight_spans(
    text: str,
    query: str,
    *,
    dismissed_filters: set[str] | None = None,
) -> list[tuple[int, int]]:
    """Find case-insensitive word-boundary highlight spans for cleaned ``QueryPlan`` terms."""
    if not text or not query or not query.strip():
        return []
    terms = extract_highlight_terms(query, dismissed_filters=dismissed_filters)
    if not terms:
        return []
    patterns: list[str] = []
    for tok in terms:
        low = tok.lower()
        stem = tok[:-1] if (len(tok) > 3 and low.endswith("s") and not low.endswith("ss")) else tok
        patterns.append(rf"\b{re.escape(stem)}\w*\b")
    combined_re = re.compile("|".join(patterns), re.IGNORECASE)
    return [(m.start(), m.end()) for m in combined_re.finditer(text)]

# Matte-black monochrome palette (zero blue tints)
_BG_ROOT = "#09090B"
_BG_SURFACE = "#111113"
_BG_ELEVATED = "#111113"
_BG_CARD = "#141417"
_BG_CARD_SELECTED = "#1D1D21"
_BORDER_DEFAULT = "#27272A"
_BORDER_ACCENT = "#E4E4E7"
_TEXT_PRIMARY = "#FAFAFA"
_TEXT_SECONDARY = "#A1A1AA"
_TEXT_MUTED = "#71717A"
_LINK_TEXT = "#E4E4E7"
_LINK_HOVER = "#FFFFFF"
_PILL_BG = "#18181B"
_PILL_TEXT = "#D4D4D8"
_PILL_ACTIVE_BG = "#FAFAFA"
_PILL_ACTIVE_FG = "#09090B"
_BTN_PRIMARY = "#FAFAFA"
_BTN_PRIMARY_FG = "#09090B"
_BTN_PRIMARY_HOVER = "#E4E4E7"
_BTN_SECONDARY_BG = "#18181B"
_BTN_SECONDARY_HOVER = "#27272A"


def enable_windows_dpi_awareness() -> None:
    """Enable Windows system DPI awareness for sharp HiDPI tkinter rendering."""
    if sys.platform != "win32":
        return
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(1)  # type: ignore[attr-defined]
    except Exception:
        try:
            ctypes.windll.user32.SetProcessDPIAware()  # type: ignore[attr-defined]
        except Exception:
            pass


def compute_spotlight_geometry(
    screen_w: int,
    screen_h: int,
    mode: LayoutMode = "drawer",
) -> tuple[int, int, int, int]:
    """Compute ``(width, height, pos_x, pos_y)`` for 1/4-screen drawer or fullscreen mode."""
    safe_w = max(800, int(screen_w))
    safe_h = max(600, int(screen_h))

    if mode == "fullscreen":
        width = max(780, int(safe_w * 0.96))
        height = max(560, int(safe_h * 0.94))
        pos_x = max(0, (safe_w - width) // 2)
        pos_y = max(0, (safe_h - height) // 2)
        return width, height, pos_x, pos_y

    # Mode A: 1/4-Screen Portrait Drawer docked to the right edge (~30% width x ~94% height)
    width = max(380, int(safe_w * 0.30))
    height = max(540, int(safe_h * 0.94))
    margin_right = max(8, int(safe_w * 0.008))
    pos_x = max(0, safe_w - width - margin_right)
    pos_y = max(0, (safe_h - height) // 2)
    return width, height, pos_x, pos_y


def parse_hotkey_spec(hotkey: str) -> tuple[int, int]:
    """Parse a hotkey string like ``'alt+space'`` into Win32 ``(modifiers, vk)``."""
    parts = [p.strip().lower() for p in hotkey.split("+") if p.strip()]
    if not parts:
        return MOD_ALT | MOD_NOREPEAT, _VK_MAP["space"]

    modifiers = MOD_NOREPEAT
    vk: int | None = None
    for part in parts:
        if part in _MOD_MAP:
            modifiers |= _MOD_MAP[part]
        elif part in _VK_MAP:
            vk = _VK_MAP[part]
        elif part.upper() in _VK_MAP:
            vk = _VK_MAP[part.upper()]

    if vk is None:
        vk = _VK_MAP["space"]
    return modifiers, vk


def format_timestamp_ms(ts_ms: int) -> str:
    """Format epoch milliseconds into a compact local timestamp string."""
    return datetime.fromtimestamp(ts_ms / 1000.0).strftime("%Y-%m-%d %H:%M:%S")


def format_card_time(ts_ms: int, *, now_dt: datetime | None = None) -> str:
    """Format epoch milliseconds into a human label like ``'6:17 PM • Today'``."""
    dt = datetime.fromtimestamp(ts_ms / 1000.0)
    ref = now_dt if now_dt is not None else datetime.now()
    hour_12 = dt.strftime("%I").lstrip("0") or "12"
    time_part = f"{hour_12}:{dt.strftime('%M %p')}"
    if dt.date() == ref.date():
        date_part = "Today"
    elif dt.date() == (ref.date() - timedelta(days=1)):
        date_part = "Yesterday"
    else:
        date_part = f"{dt.strftime('%b')} {dt.day}"
    return f"{time_part} • {date_part}"


def friendly_app_name(app_name: str) -> str:
    """Convert an executable name like ``'chrome.exe'`` into a clean display name."""
    cleaned = (app_name or "").strip()
    if not cleaned:
        return "Unknown"
    lower = cleaned.lower()
    if lower in _FRIENDLY_APP_NAMES:
        return _FRIENDLY_APP_NAMES[lower]
    stem = cleaned[:-4] if lower.endswith(".exe") else cleaned
    return stem.replace("_", " ").replace("-", " ").title() if stem else "Unknown"


def clean_display_title(window_title: str, fallback_app: str = "") -> str:
    """Strip noisy browser suffixes (e.g. ``' - Google Chrome'``) from card titles."""
    cleaned = _BROWSER_TITLE_SUFFIX_RE.sub("", (window_title or "").strip()).strip()
    return cleaned or friendly_app_name(fallback_app)


def clamp_inspector_title(title: str, max_chars: int = 105) -> str:
    """Clamp Inspector title to at most ~2 readable lines with ellipsis."""
    collapsed = " ".join((title or "").split()).strip()
    if len(collapsed) <= max_chars:
        return collapsed
    cutoff = collapsed.rfind(" ", 0, max_chars - 3)
    if cutoff <= 0:
        cutoff = max_chars - 3
    return collapsed[:cutoff].rstrip(" ,;:-|") + "..."


def format_inspector_topic(
    session_topic: str | None,
    window_title: str,
    max_chars: int = 72,
) -> str | None:
    """Return compact ``'Topic: ...'`` only if distinct from ``window_title``; else ``None``."""
    topic_clean = clean_display_title(session_topic or "") if session_topic else ""
    topic_clean = " ".join(topic_clean.split()).strip()
    if not topic_clean:
        return None
    title_clean = " ".join(clean_display_title(window_title).split()).strip()
    if topic_clean.lower() == title_clean.lower() or topic_clean.lower() in title_clean.lower():
        return None
    if len(topic_clean) > max_chars:
        cutoff = topic_clean.rfind(" ", 0, max_chars - 3)
        if cutoff <= 0:
            cutoff = max_chars - 3
        topic_clean = topic_clean[:cutoff].rstrip(" ,;:-|") + "..."
    return f"Topic: {topic_clean}"


def _format_display_target(raw: str) -> str:
    """Normalize web URLs and local file paths into clean forward-slash display strings."""
    cleaned = (raw or "").strip()
    if cleaned.lower().startswith("file:///"):
        cleaned = cleaned[8:]
    elif cleaned.lower().startswith("file://"):
        cleaned = cleaned[7:]
    for prefix in ("https://www.", "http://www.", "https://", "http://"):
        if cleaned.lower().startswith(prefix):
            return cleaned[len(prefix) :]
    norm = cleaned.replace("\\", "/")
    try:
        from pathlib import Path

        home_prefix = str(Path.home()).replace("\\", "/").rstrip("/") + "/"
        if norm.lower().startswith(home_prefix.lower()):
            rel = norm[len(home_prefix) :]
            if rel:
                return rel
    except Exception:
        pass
    return norm


def _format_desktop_jump_label(
    jump_action: JumpAction | None,
    source_uri: str | None = None,
) -> str | None:
    """Format clean display labels for ``whatsapp://``, ``app://``, and intercepted bare-drive jumps."""
    if jump_action is not None:
        if jump_action.kind == "whatsapp_chat":
            raw_target = (jump_action.target or "").strip()
            if raw_target and raw_target.lower() not in {"whatsapp.root.exe", "whatsapp.exe"}:
                return f"↗ WhatsApp • {raw_target}"
            return "↗ Open WhatsApp"
        if jump_action.kind == "app_focus":
            friendly = app_display_name(jump_action.app_name or jump_action.target)
            return f"↗ Open {friendly}"

    raw_uri = (source_uri or "").strip()
    if raw_uri.lower().startswith("whatsapp://"):
        from urllib.parse import parse_qs, unquote

        parsed = urlparse(raw_uri)
        chat_name = unquote((parse_qs(parsed.query).get("name") or [""])[0]).strip()
        if chat_name:
            return f"↗ WhatsApp • {chat_name}"
        return "↗ Open WhatsApp"
    if raw_uri.lower().startswith("app://"):
        parsed = urlparse(raw_uri)
        exe = (parsed.netloc or parsed.path.lstrip("/")).strip()
        if exe.lower() in {"whatsapp.root.exe", "whatsapp.exe"}:
            return "↗ Open WhatsApp"
        return f"↗ Open {app_display_name(exe)}"
    return None


def middle_truncate_link(target: str, max_len: int = 56) -> str:
    """Format a clickable source link on 1 compact line with middle truncation."""
    raw = (target or "").strip()
    if not raw:
        return "No link available"
    desktop_label = _format_desktop_jump_label(None, raw)
    if desktop_label is not None:
        return desktop_label
    display = _format_display_target(raw)
    if len(display) <= max_len:
        return f"↗ {display}"
    keep_head = max(14, int((max_len - 3) * 0.54))
    keep_tail = max(10, (max_len - 3) - keep_head)
    return f"↗ {display[:keep_head].rstrip('/')}...{display[-keep_tail:].lstrip('/')}"


def shorten_source_link(
    jump_action: JumpAction,
    source_uri: str | None = None,
    max_len: int = 44,
) -> str:
    """Format a compact clickable badge string for a memory card's source link."""
    desktop_label = _format_desktop_jump_label(jump_action, source_uri)
    if desktop_label is not None:
        if len(desktop_label) > max_len:
            return desktop_label[: max_len - 3].rstrip() + "..."
        return desktop_label

    target = jump_action.target or source_uri
    if jump_action.kind == "none" or not target:
        return "No link"

    if jump_action.kind == "web_url":
        parsed = urlparse(target)
        host = (parsed.netloc or "").lower()
        if host.startswith("www."):
            host = host[4:]
        path = parsed.path or ""
        if path == "/":
            path = ""
        display = f"{host}{path}" if host else target
        if len(display) > max_len:
            display = display[: max_len - 3].rstrip("/") + "..."
        return f"↗ {display}"

    return middle_truncate_link(target, max_len=max_len)


class SpotlightEntry(BaseModel):
    """Renderable search result item for the Spotlight popup cards and inspector."""

    capture_id: str
    timestamp_str: str
    app_name: str
    window_title: str
    session_topic_snap: str | None = None
    snippet: str
    jump_action: JumpAction
    neighbor_hint: str | None = None
    prev_summary: str | None = None
    next_summary: str | None = None
    rrf_score: float = 0.0
    friendly_app: str = ""
    card_time_str: str = ""
    short_link: str = ""
    source_uri: str | None = None
    full_text: str = ""
    open_tabs: list[str] = Field(default_factory=list)
    product_meta: dict[str, str] = Field(default_factory=dict)
    visual_summary: str | None = None
    key_entities: list[str] = Field(default_factory=list)
    screen_type: str | None = None
    on_demand_summary: str | None = None
    match_quality: str = "exact"
    captured_at_ms: int = 0
    temporal_anchor: TemporalAnchorInfo | None = None
    occurrence_id: str | None = None
    occurrence_label: str | None = None

    def format_lines(self) -> tuple[str, str]:
        """Return a concise two-line representation for headless inspection."""
        app_label = self.friendly_app or friendly_app_name(self.app_name)
        time_label = self.card_time_str or self.timestamp_str
        title = clean_display_title(self.window_title, self.app_name)
        header = f"{title} ({app_label} • {time_label})"
        snippet_short = clean_snippet(self.snippet, max_chars=110)
        link_label = self.short_link or shorten_source_link(self.jump_action, self.source_uri)
        detail = f"  {snippet_short}  [{link_label}]"
        return header, detail


def _strip_app_header_from_text(text: str, app_name: str, window_title: str) -> str:
    """Remove trailing ``app.exe | window_title`` metadata line from body display text."""
    lines = [ln for ln in (text or "").splitlines()]
    if len(lines) > 1:
        last_lower = lines[-1].strip().lower()
        if app_name.lower() in last_lower and "|" in last_lower:
            lines = lines[:-1]
    return "\n".join(lines).strip()


def _parse_structured_metadata(structured_json: str | None) -> dict[str, Any]:
    if not structured_json:
        return {}
    try:
        parsed = json.loads(structured_json)
        if isinstance(parsed, dict):
            return parsed
    except Exception:
        pass
    return {}


def _extract_open_tabs_from_json(structured_json: str | None) -> list[str]:
    parsed = _parse_structured_metadata(structured_json)
    tabs = parsed.get("open_tabs")
    if isinstance(tabs, list):
        return [str(t).strip() for t in tabs if str(t).strip()]
    return []


def format_hit_to_entry(hit: SearchHit, *, full_text: str | None = None) -> SpotlightEntry:
    """Convert a ``SearchHit`` into a ``SpotlightEntry`` with resolved ``JumpAction``."""
    cap = hit.capture
    primary_chunks = [
        mc for mc in hit.matched_chunks if mc.chunk_type not in ("open_tabs", "topic")
    ]
    raw_snippet = hit.snippet or (
        primary_chunks[0].content_text
        if primary_chunks
        else (hit.matched_chunks[0].content_text if hit.matched_chunks else cap.window_title)
    )
    cleaned_body_snippet = _strip_app_header_from_text(
        raw_snippet, cap.app_name, cap.window_title
    )
    snippet = clean_snippet(cleaned_body_snippet or raw_snippet, max_chars=200)
    jump = resolve_jump_target(cap.source_uri, cap.source_locator, app_name=cap.app_name)

    prev_summary = (
        f"{friendly_app_name(hit.prev_capture.app_name)} — "
        f"{clean_display_title(hit.prev_capture.window_title, hit.prev_capture.app_name)}"
        if hit.prev_capture is not None
        else None
    )
    next_summary = (
        f"{friendly_app_name(hit.next_capture.app_name)} — "
        f"{clean_display_title(hit.next_capture.window_title, hit.next_capture.app_name)}"
        if hit.next_capture is not None
        else None
    )
    neighbor_parts: list[str] = []
    if prev_summary:
        neighbor_parts.append(f"Previous (t-1): {prev_summary}")
    if next_summary:
        neighbor_parts.append(f"Next (t+1): {next_summary}")
    neighbor_hint = "\n".join(neighbor_parts) if neighbor_parts else None

    resolved_full_text = _strip_app_header_from_text(
        full_text or "", cap.app_name, cap.window_title
    )
    if not resolved_full_text:
        resolved_full_text = "\n\n".join(
            _strip_app_header_from_text(mc.content_text, cap.app_name, cap.window_title)
            for mc in primary_chunks
            if mc.content_text.strip()
        ).strip()
    if not resolved_full_text:
        resolved_full_text = cap.window_title

    display_title = clean_display_title(cap.window_title, cap.app_name)
    meta = _parse_structured_metadata(cap.structured_json)
    open_tabs = _extract_open_tabs_from_json(cap.structured_json)
    raw_vis = meta.get("visual_summary")
    visual_summary = str(raw_vis).strip() if isinstance(raw_vis, str) and raw_vis.strip() else None
    raw_ents = meta.get("key_entities")
    key_entities = (
        [str(e).strip() for e in raw_ents if str(e).strip()]
        if isinstance(raw_ents, list)
        else []
    )
    raw_stype = meta.get("screen_type")
    screen_type = str(raw_stype).strip() if isinstance(raw_stype, str) and raw_stype.strip() else None
    raw_ods = meta.get("on_demand_summary")
    on_demand_summary = (
        str(raw_ods).strip() if isinstance(raw_ods, str) and raw_ods.strip() else None
    )
    raw_pm = meta.get("product_meta")
    product_meta = (
        {
            str(k): str(v)
            for k, v in raw_pm.items()
            if isinstance(k, str) and v is not None and str(v).strip()
        }
        if isinstance(raw_pm, dict)
        else {}
    )

    return SpotlightEntry(
        capture_id=cap.capture_id,
        timestamp_str=format_timestamp_ms(cap.captured_at_ms),
        app_name=cap.app_name,
        window_title=display_title,
        session_topic_snap=cap.session_topic_snap,
        snippet=snippet,
        jump_action=jump,
        neighbor_hint=neighbor_hint,
        prev_summary=prev_summary,
        next_summary=next_summary,
        rrf_score=hit.rrf_score,
        friendly_app=friendly_app_name(cap.app_name),
        card_time_str=format_card_time(cap.captured_at_ms),
        short_link=shorten_source_link(jump, cap.source_uri),
        source_uri=cap.source_uri,
        full_text=resolved_full_text,
        open_tabs=open_tabs,
        product_meta=product_meta,
        visual_summary=visual_summary,
        key_entities=key_entities,
        screen_type=screen_type,
        on_demand_summary=on_demand_summary,
        match_quality=hit.match_quality,
        captured_at_ms=cap.captured_at_ms,
        temporal_anchor=hit.temporal_anchor,
        occurrence_id=hit.temporal_anchor.occurrence_id if hit.temporal_anchor is not None else None,
        occurrence_label=hit.temporal_anchor.occurrence_label if hit.temporal_anchor is not None else None,
    )


PaginationMode = Literal[
    "empty_timeline",
    "temporal_chronological",
    "temporal_targeted",
    "standard",
]


class CardPaginationState(BaseModel):
    """Unified 10-card load-on-scroll & 100-card widget cap state across all 3 Spotlight modes."""

    mode: PaginationMode = "empty_timeline"
    query: str = ""
    app_filter: str | None = None
    domain_filter: str | None = None
    min_ts_ms: int | None = None
    max_ts_ms: int | None = None
    query_plan: QueryPlan | None = None
    page_size: int = 10
    max_rendered_cards: int = 100
    entries: list[SpotlightEntry] = Field(default_factory=list)
    ranked_cache: list[SpotlightEntry] = Field(default_factory=list)
    has_more: bool = False
    temporal_reference: TemporalReferenceInfo | None = None
    occurrences: list[TemporalOccurrence] = Field(default_factory=list)
    active_occurrence_id: str | None = None
    window_minutes: int | None = None
    next_window_minutes: int | None = None
    cursor_ms: int | None = None
    cursor_id: str | None = None
    relation: TemporalRelation = "before"
    ref_ms: int | None = None
    ref_id: str | None = None
    parsed_temporal: ParsedTemporalQuery | None = None
    around_before_ms: int | None = None
    around_before_id: str | None = None
    around_after_ms: int | None = None
    around_after_id: str | None = None
    around_before_exhausted: bool = False
    around_after_exhausted: bool = False

    def can_load_more(self) -> bool:
        return self.has_more and len(self.entries) < self.max_rendered_cards

    def hit_widget_cap(self) -> bool:
        return self.has_more and len(self.entries) >= self.max_rendered_cards

    def next_batch_limit(self) -> int:
        return max(0, min(self.page_size, self.max_rendered_cards - len(self.entries)))

    def append_in_memory_page(self) -> list[SpotlightEntry]:
        """Append the next page_size entries from ``ranked_cache`` respecting ``max_rendered_cards``."""
        limit = self.next_batch_limit()
        if limit <= 0 or not self.has_more:
            return []
        start = len(self.entries)
        batch = self.ranked_cache[start : start + limit]
        if not batch:
            self.has_more = False
            return []
        self.entries.extend(batch)
        self.has_more = len(self.entries) < len(self.ranked_cache)
        return batch

    def footer_summary_text(self) -> str:
        base = f"Showing {len(self.entries)} memories"
        if self.window_minutes is not None and (
            self.mode == "temporal_targeted" or (len(self.occurrences) > 1 and self.active_occurrence_id is None)
        ):
            base += f" • within {format_window_label(self.window_minutes)}"
        return base

    def load_more_button_text(self) -> str:
        step = self.next_batch_limit() or self.page_size
        if self.mode == "empty_timeline" or (
            self.mode == "temporal_chronological" and self.relation == "before"
        ):
            return f"Load Older (+{step})"
        return f"Load More (+{step})"

    def cap_hint_text(self) -> str:
        return f"{self.max_rendered_cards}-card view limit reached • Narrow with search or app filters"

    def wider_button_text(self) -> str | None:
        if self.next_window_minutes is not None and (
            self.mode == "temporal_targeted" or (len(self.occurrences) > 1 and self.active_occurrence_id is None)
        ):
            return f"Search wider ({format_window_label(self.next_window_minutes)})"
        return None


class SpotlightController:
    """Headless controller backing the Spotlight popup search, recent browse, and jump behavior."""

    def __init__(
        self,
        searcher: HybridSearcher,
        *,
        config: RecallConfig | None = None,
        ui_config: UIConfig | None = None,
        vlm_config: VLMConfig | None = None,
        jump_executor: Callable[[JumpAction], bool] | None = None,
        summarizer: Callable[[str, str], str] | None = None,
        scope_label: str = "Scanning all apps",
    ) -> None:
        self.searcher = searcher
        full_cfg = (
            load_config()
            if (config is None or ui_config is None or vlm_config is None)
            else None
        )
        self.config = config if config is not None else full_cfg.recall  # type: ignore[union-attr]
        self.ui_config = ui_config if ui_config is not None else full_cfg.ui  # type: ignore[union-attr]
        self.vlm_config = vlm_config if vlm_config is not None else full_cfg.vlm  # type: ignore[union-attr]
        self.jump_executor = jump_executor if jump_executor is not None else execute_jump
        self.summarizer = (
            summarizer
            if summarizer is not None
            else (lambda text, ctx: summarize_text_snapshot(text, ctx, config=self.vlm_config))
        )
        self.scope_label = scope_label
        self.last_temporal_reference: TemporalReferenceInfo | None = None
        self.last_temporal_anchor: TemporalReferenceInfo | None = None

    def _fetch_capture_full_text(self, capture_id: str) -> str:
        try:
            rows = self.searcher.conn.execute(
                """
                SELECT content_text
                FROM chunks
                WHERE capture_id = ? AND chunk_type NOT IN ('topic', 'open_tabs')
                ORDER BY chunk_index ASC
                """,
                (capture_id,),
            ).fetchall()
            parts = [str(row["content_text"]).strip() for row in rows if row["content_text"]]
            return "\n\n".join(parts)
        except Exception:
            return ""

    def _fetch_capture_row(self, capture_id: str | None) -> CaptureRecord | None:
        if not capture_id:
            return None
        row = self.searcher.conn.execute(
            "SELECT * FROM captures WHERE capture_id = ? AND is_deleted = 0",
            (capture_id,),
        ).fetchone()
        if row is None:
            return None
        data = dict(row)
        data["is_deleted"] = bool(data["is_deleted"])
        return CaptureRecord(**data)

    def _hydrate_capture_to_entry(
        self,
        cap: CaptureRecord,
        *,
        temporal_ref: TemporalReferenceInfo | None = None,
        rrf_score: float = 1.0,
    ) -> SpotlightEntry:
        full_text = self._fetch_capture_full_text(cap.capture_id)
        prev_cap = (
            self._fetch_capture_row(cap.prev_capture_id)
            if self.config.expand_neighbors
            else None
        )
        next_cap = (
            self._fetch_capture_row(cap.next_capture_id)
            if self.config.expand_neighbors
            else None
        )
        hit = SearchHit(
            capture=cap,
            rrf_score=rrf_score,
            match_quality="exact",
            snippet=clean_snippet(full_text or cap.window_title, max_chars=200),
            prev_capture=prev_cap,
            next_capture=next_cap,
            temporal_anchor=temporal_ref,
        )
        return format_hit_to_entry(hit, full_text=full_text)

    def _hydrate_chronological_items(
        self,
        items: list[CaptureRecord],
        *,
        ref_cap: CaptureRecord | None,
        parsed: ParsedTemporalQuery | None,
        occurrence: TemporalOccurrence | None = None,
    ) -> list[SpotlightEntry]:
        entries: list[SpotlightEntry] = []
        for cap in items:
            ref_info = (
                self.searcher._build_temporal_ref_info(
                    ref_cap,
                    parsed=parsed,
                    target_ms=cap.captured_at_ms,
                    window_minutes=None,
                    is_targeted=False,
                    occurrence=occurrence,
                )
                if ref_cap is not None and parsed is not None
                else None
            )
            entries.append(self._hydrate_capture_to_entry(cap, temporal_ref=ref_info))
        return entries

    def start_paginated_query(
        self,
        query: str = "",
        *,
        app_filter: str | None = None,
        window_minutes: int = 30,
        page_size: int | None = None,
        max_rendered_cards: int | None = None,
        dismissed_filters: set[str] | None = None,
        now_ms: int | None = None,
        selected_occurrence_id: str | None = None,
    ) -> CardPaginationState:
        """Initialize a paginated session across Empty Timeline, Temporal, or Standard Search."""
        cleaned = query.strip()
        eff_page_size = page_size if page_size is not None else self.ui_config.timeline_page_size
        eff_max_cards = (
            max_rendered_cards
            if max_rendered_cards is not None
            else self.ui_config.max_rendered_cards
        )
        first_batch_limit = max(0, min(eff_page_size, eff_max_cards))

        self.last_temporal_reference = None
        self.last_temporal_anchor = None

        # Mode 1: Empty Timeline Browse via O(log N) B-tree cursor
        if not cleaned:
            page = list_timeline_cursor(
                self.searcher.conn,
                app_name=app_filter,
                cursor_ms=None,
                cursor_id=None,
                direction="before",
                limit=first_batch_limit,
                collapse_consecutive=True,
            )
            entries = self._hydrate_chronological_items(page.items, ref_cap=None, parsed=None)
            return CardPaginationState(
                mode="empty_timeline",
                query=cleaned,
                app_filter=app_filter,
                page_size=eff_page_size,
                max_rendered_cards=eff_max_cards,
                entries=entries,
                has_more=page.has_more,
                cursor_ms=page.next_cursor_ms,
                cursor_id=page.next_cursor_id,
                relation="before",
            )

        known_apps, known_domains = get_known_sources(self.searcher.conn)
        plan = parse_query_plan(
            cleaned,
            now_ms=now_ms,
            dismissed_filters=dismissed_filters,
            known_apps=known_apps,
            known_domains=known_domains,
        )
        effective_app = app_filter if (app_filter and app_filter.strip()) else plan.app_filter
        parsed = plan.temporal_relation

        # Pure-Filter Chronological Fast Path via O(log N) B-tree cursor
        if (
            not plan.fts_query
            and not plan.vector_query
            and parsed is None
            and (
                effective_app is not None
                or plan.domain_filter is not None
                or plan.min_captured_at_ms is not None
                or plan.max_captured_at_ms is not None
            )
        ):
            page = list_timeline_cursor(
                self.searcher.conn,
                app_name=effective_app,
                domain_filter=plan.domain_filter,
                min_captured_at_ms=plan.min_captured_at_ms,
                max_captured_at_ms=plan.max_captured_at_ms,
                cursor_ms=None,
                cursor_id=None,
                direction="before",
                limit=first_batch_limit,
                collapse_consecutive=True,
            )
            entries = self._hydrate_chronological_items(page.items, ref_cap=None, parsed=None)
            return CardPaginationState(
                mode="empty_timeline",
                query=cleaned,
                app_filter=effective_app,
                domain_filter=plan.domain_filter,
                min_ts_ms=plan.min_captured_at_ms,
                max_ts_ms=plan.max_captured_at_ms,
                query_plan=plan,
                page_size=eff_page_size,
                max_rendered_cards=eff_max_cards,
                entries=entries,
                has_more=page.has_more,
                cursor_ms=page.next_cursor_ms,
                cursor_id=page.next_cursor_id,
                relation="before",
            )

        if parsed is not None and not parsed.target_query:
            occurrences, cap_map = self.searcher._resolve_temporal_occurrences(
                parsed,
                min_ts_ms=plan.min_captured_at_ms,
                max_ts_ms=plan.max_captured_at_ms,
                domain_filter=plan.domain_filter,
            )
            if occurrences:
                selected_occ = (
                    next((o for o in occurrences if o.occurrence_id == selected_occurrence_id), None)
                    if selected_occurrence_id is not None
                    else None
                )
                # Multi-Occurrence "All" Mode: grouped descending feed
                if len(occurrences) > 1 and selected_occ is None:
                    result = self.searcher.search_with_metadata(
                        cleaned,
                        max_results=30,
                        window_minutes=window_minutes,
                        app_name=app_filter,
                        expand_neighbors=self.config.expand_neighbors,
                        enable_temporal=True,
                        dismissed_filters=dismissed_filters,
                        now_ms=now_ms,
                        selected_occurrence_id=None,
                    )
                    self.last_temporal_reference = result.temporal_reference
                    self.last_temporal_anchor = result.temporal_reference
                    ranked_entries = [
                        format_hit_to_entry(
                            hit,
                            full_text=self._fetch_capture_full_text(hit.capture.capture_id),
                        )
                        for hit in result.hits
                    ]
                    initial_entries = ranked_entries[:first_batch_limit]
                    return CardPaginationState(
                        mode="standard",
                        query=cleaned,
                        app_filter=effective_app,
                        domain_filter=plan.domain_filter,
                        min_ts_ms=plan.min_captured_at_ms,
                        max_ts_ms=plan.max_captured_at_ms,
                        query_plan=result.query_plan or plan,
                        page_size=eff_page_size,
                        max_rendered_cards=eff_max_cards,
                        entries=initial_entries,
                        ranked_cache=ranked_entries,
                        has_more=len(ranked_entries) > len(initial_entries),
                        temporal_reference=result.temporal_reference,
                        occurrences=result.occurrences,
                        active_occurrence_id=None,
                        window_minutes=result.window_minutes,
                        next_window_minutes=result.next_window_minutes,
                    )

                # Single-Occurrence Mode: keyset cursor pagination on chosen episode
                chosen_occ = selected_occ if selected_occ is not None else occurrences[0]
                chosen_ref_cap = cap_map[chosen_occ.capture_id]
                chosen_entries: list[SpotlightEntry] = []
                next_ms: int | None = None
                next_id: str | None = None
                has_more = False
                b_ms = b_id = a_ms = a_id = None
                b_exh = a_exh = False

                if parsed.relation in {"before", "after"}:
                    page = list_timeline_cursor(
                        self.searcher.conn,
                        app_name=app_filter,
                        cursor_ms=chosen_occ.anchor_ms,
                        cursor_id=chosen_occ.capture_id,
                        direction=parsed.relation,
                        limit=first_batch_limit,
                        collapse_consecutive=True,
                    )
                    if page.items:
                        chosen_entries = self._hydrate_chronological_items(
                            page.items,
                            ref_cap=chosen_ref_cap,
                            parsed=parsed,
                            occurrence=chosen_occ,
                        )
                        next_ms = page.next_cursor_ms
                        next_id = page.next_cursor_id
                        has_more = page.has_more
                else:
                    around_page = list_around_cursor_page(
                        self.searcher.conn,
                        ref_ms=chosen_occ.anchor_ms,
                        ref_id=chosen_occ.capture_id,
                        app_name=app_filter,
                        limit=first_batch_limit,
                        collapse_consecutive=True,
                    )
                    if around_page.items:
                        chosen_entries = self._hydrate_chronological_items(
                            around_page.items,
                            ref_cap=chosen_ref_cap,
                            parsed=parsed,
                            occurrence=chosen_occ,
                        )
                        b_ms = around_page.next_before_ms
                        b_id = around_page.next_before_id
                        a_ms = around_page.next_after_ms
                        a_id = around_page.next_after_id
                        b_exh = around_page.before_exhausted
                        a_exh = around_page.after_exhausted
                        has_more = around_page.has_more

                header_ref = self.searcher._build_temporal_ref_info(
                    chosen_ref_cap,
                    parsed=parsed,
                    target_ms=chosen_entries[0].captured_at_ms
                    if chosen_entries
                    else chosen_occ.anchor_ms,
                    window_minutes=None,
                    is_targeted=False,
                    occurrence=chosen_occ,
                )
                self.last_temporal_reference = header_ref
                self.last_temporal_anchor = header_ref
                return CardPaginationState(
                    mode="temporal_chronological",
                    query=cleaned,
                    app_filter=effective_app,
                    query_plan=plan,
                    page_size=eff_page_size,
                    max_rendered_cards=eff_max_cards,
                    entries=chosen_entries,
                    has_more=has_more,
                    temporal_reference=header_ref,
                    occurrences=occurrences,
                    active_occurrence_id=chosen_occ.occurrence_id,
                    cursor_ms=next_ms,
                    cursor_id=next_id,
                    relation=parsed.relation,
                    ref_ms=chosen_occ.anchor_ms,
                    ref_id=chosen_occ.capture_id,
                    parsed_temporal=parsed,
                    around_before_ms=b_ms,
                    around_before_id=b_id,
                    around_after_ms=a_ms,
                    around_after_id=a_id,
                    around_before_exhausted=b_exh,
                    around_after_exhausted=a_exh,
                )

        # Mode 3A & 3B: Bounded top-30 in-memory ranked pagination (Targeted Temporal or Standard)
        result = self.searcher.search_with_metadata(
            cleaned,
            max_results=30,
            window_minutes=window_minutes,
            app_name=app_filter,
            expand_neighbors=self.config.expand_neighbors,
            enable_temporal=(parsed is not None and bool(parsed.target_query)),
            dismissed_filters=dismissed_filters,
            now_ms=now_ms,
            selected_occurrence_id=selected_occurrence_id,
        )
        self.last_temporal_reference = result.temporal_reference
        self.last_temporal_anchor = result.temporal_reference

        ranked_entries = [
            format_hit_to_entry(
                hit,
                full_text=self._fetch_capture_full_text(hit.capture.capture_id),
            )
            for hit in result.hits
        ]
        initial_entries = ranked_entries[:first_batch_limit]
        is_targeted = result.is_targeted_temporal
        return CardPaginationState(
            mode="temporal_targeted" if is_targeted else "standard",
            query=cleaned,
            app_filter=effective_app,
            domain_filter=plan.domain_filter,
            min_ts_ms=plan.min_captured_at_ms,
            max_ts_ms=plan.max_captured_at_ms,
            query_plan=result.query_plan or plan,
            page_size=eff_page_size,
            max_rendered_cards=eff_max_cards,
            entries=initial_entries,
            ranked_cache=ranked_entries,
            has_more=len(ranked_entries) > len(initial_entries),
            temporal_reference=result.temporal_reference,
            occurrences=result.occurrences,
            active_occurrence_id=result.active_occurrence_id,
            window_minutes=result.window_minutes,
            next_window_minutes=result.next_window_minutes,
        )

    def load_next_page(self, state: CardPaginationState) -> list[SpotlightEntry]:
        """Load up to ``page_size`` additional cards for ``state`` respecting the widget cap."""
        if not state.can_load_more():
            return []

        if state.mode in {"standard", "temporal_targeted"}:
            return state.append_in_memory_page()

        batch_limit = state.next_batch_limit()
        if batch_limit <= 0:
            return []

        if state.mode == "empty_timeline":
            page = list_timeline_cursor(
                self.searcher.conn,
                app_name=state.app_filter,
                domain_filter=state.domain_filter,
                min_captured_at_ms=state.min_ts_ms,
                max_captured_at_ms=state.max_ts_ms,
                cursor_ms=state.cursor_ms,
                cursor_id=state.cursor_id,
                direction="before",
                limit=batch_limit,
                collapse_consecutive=True,
            )
            new_entries = self._hydrate_chronological_items(page.items, ref_cap=None, parsed=None)
            state.entries.extend(new_entries)
            state.cursor_ms = page.next_cursor_ms
            state.cursor_id = page.next_cursor_id
            state.has_more = page.has_more
            return new_entries

        # temporal_chronological
        ref_cap = self._fetch_capture_row(state.ref_id)
        if ref_cap is None:
            state.has_more = False
            return []

        if state.relation in {"before", "after"}:
            page = list_timeline_cursor(
                self.searcher.conn,
                app_name=state.app_filter,
                cursor_ms=state.cursor_ms,
                cursor_id=state.cursor_id,
                direction=state.relation,
                limit=batch_limit,
                collapse_consecutive=True,
            )
            new_entries = self._hydrate_chronological_items(
                page.items, ref_cap=ref_cap, parsed=state.parsed_temporal
            )
            state.entries.extend(new_entries)
            state.cursor_ms = page.next_cursor_ms
            state.cursor_id = page.next_cursor_id
            state.has_more = page.has_more
            return new_entries

        around_page = list_around_cursor_page(
            self.searcher.conn,
            ref_ms=ref_cap.captured_at_ms,
            ref_id=ref_cap.capture_id,
            app_name=state.app_filter,
            before_cursor_ms=state.around_before_ms,
            before_cursor_id=state.around_before_id,
            after_cursor_ms=state.around_after_ms,
            after_cursor_id=state.around_after_id,
            before_exhausted=state.around_before_exhausted,
            after_exhausted=state.around_after_exhausted,
            limit=batch_limit,
            collapse_consecutive=True,
        )
        new_entries = self._hydrate_chronological_items(
            around_page.items, ref_cap=ref_cap, parsed=state.parsed_temporal
        )
        state.entries.extend(new_entries)
        state.around_before_ms = around_page.next_before_ms
        state.around_before_id = around_page.next_before_id
        state.around_after_ms = around_page.next_after_ms
        state.around_after_id = around_page.next_after_id
        state.around_before_exhausted = around_page.before_exhausted
        state.around_after_exhausted = around_page.after_exhausted
        state.has_more = around_page.has_more
        return new_entries

    def search(
        self,
        query: str,
        *,
        app_filter: str | None = None,
        window_minutes: int = 30,
        limit: int | None = None,
    ) -> list[SpotlightEntry]:
        """Run Hybrid RAG search for ``query`` and format entries for the UI."""
        cleaned = query.strip()
        self.last_temporal_reference = None
        self.last_temporal_anchor = None
        if not cleaned:
            return []
        max_items = limit if limit is not None else 30
        result = self.searcher.search_with_metadata(
            cleaned,
            limit=max_items,
            window_minutes=window_minutes,
            app_name=app_filter,
            expand_neighbors=self.config.expand_neighbors,
        )
        self.last_temporal_reference = result.temporal_reference
        self.last_temporal_anchor = result.temporal_reference
        return [
            format_hit_to_entry(
                hit,
                full_text=self._fetch_capture_full_text(hit.capture.capture_id),
            )
            for hit in result.hits
        ]

    def fetch_entry_by_id(self, capture_id: str) -> SpotlightEntry | None:
        """Load and hydrate a single capture by ``capture_id`` for timeline scrubbing."""
        cap = self._fetch_capture_row(capture_id)
        if cap is None:
            return None
        return self._hydrate_capture_to_entry(cap)

    def get_timeline(
        self,
        capture_id: str,
        *,
        before: int = 2,
        after: int = 2,
    ) -> TimelineWindow | None:
        """Return cross-app global ``TimelineWindow`` centered on ``capture_id``."""
        try:
            return get_global_timeline_window(
                self.searcher.conn,
                capture_id,
                before=before,
                after=after,
            )
        except Exception:
            return None

    def list_recent(
        self,
        *,
        app_filter: str | None = None,
        limit: int | None = None,
    ) -> list[SpotlightEntry]:
        """List recent chronological memories via keyset cursor pagination."""
        self.last_temporal_reference = None
        self.last_temporal_anchor = None
        max_items = limit if limit is not None else self.ui_config.timeline_page_size
        try:
            page = list_timeline_cursor(
                self.searcher.conn,
                app_name=app_filter,
                direction="before",
                limit=max_items,
                collapse_consecutive=True,
            )
        except Exception:
            return []
        return self._hydrate_chronological_items(page.items, ref_cap=None, parsed=None)

    def available_apps(self, limit: int = 6) -> list[tuple[str, str]]:
        """Return distinct ``(raw_app_name, friendly_name)`` pairs from recent captures."""
        try:
            rows = self.searcher.conn.execute(
                """
                SELECT LOWER(app_name) AS app_key, MIN(app_name) AS app_name, COUNT(*) AS cnt
                FROM (
                    SELECT app_name, captured_at_ms
                    FROM captures
                    WHERE is_deleted = 0
                    AND TRIM(app_name) != ''
                    AND LOWER(TRIM(window_title)) NOT IN ('program manager', 'task switching')
                    AND NOT (LOWER(TRIM(app_name)) = 'explorer.exe' AND TRIM(window_title) = '')
                    ORDER BY captured_at_ms DESC, capture_id DESC
                    LIMIT 2500
                )
                GROUP BY app_key
                ORDER BY cnt DESC, MAX(captured_at_ms) DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
            return [(str(r["app_name"]), friendly_app_name(str(r["app_name"]))) for r in rows]
        except Exception:
            return []

    def activate(self, entry: SpotlightEntry) -> bool:
        """Execute the one-click source jump for ``entry``."""
        return self.jump_executor(entry.jump_action)

    def capture_count(self) -> int:
        """Return the number of active (non-deleted) captures in SQLite."""
        try:
            row = self.searcher.conn.execute(
                """
                SELECT COUNT(*) FROM captures
                WHERE is_deleted = 0
                AND LOWER(TRIM(window_title)) NOT IN ('program manager', 'task switching')
                AND NOT (LOWER(TRIM(app_name)) = 'explorer.exe' AND TRIM(window_title) = '')
                """
            ).fetchone()
            return int(row[0]) if row is not None else 0
        except Exception:
            return 0

    def get_cached_summary(self, capture_id: str) -> str | None:
        """Return cached on-demand summary from SQLite ``structured_json`` if present."""
        try:
            return get_capture_on_demand_summary(self.searcher.conn, capture_id)
        except Exception:
            return None

    def cache_on_demand_summary(self, capture_id: str, summary: str) -> bool:
        """Persist ``structured_json['on_demand_summary']`` into SQLite."""
        try:
            return save_capture_on_demand_summary(self.searcher.conn, capture_id, summary)
        except Exception:
            return False

    def build_summary_context(self, capture_id: str) -> tuple[str, str]:
        """Gather preserved capture text and ``t-1`` / ``t+1`` neighbor context."""
        cap = self._fetch_capture_row(capture_id)
        if cap is None:
            return "", ""

        full_text = self._fetch_capture_full_text(capture_id)
        meta = _parse_structured_metadata(cap.structured_json)
        price_line = format_product_meta_line(
            meta.get("product_meta") if isinstance(meta.get("product_meta"), dict) else None
        )
        header = f"App: {friendly_app_name(cap.app_name)} | Window: {cap.window_title}"
        if cap.source_uri:
            header += f" | Source: {cap.source_uri}"
        body_parts = [p for p in (header, price_line, full_text) if p]
        snapshot_text = "\n".join(body_parts).strip()

        prev_cap = self._fetch_capture_row(cap.prev_capture_id)
        next_cap = self._fetch_capture_row(cap.next_capture_id)
        if prev_cap is None or next_cap is None:
            tl = self.get_timeline(capture_id, before=1, after=1)
            if tl is not None:
                if prev_cap is None and tl.before:
                    prev_cap = self._fetch_capture_row(tl.before[-1].capture_id)
                if next_cap is None and tl.after:
                    next_cap = self._fetch_capture_row(tl.after[0].capture_id)

        neighbor_parts: list[str] = []
        for label, n_cap in (("Previous (t-1)", prev_cap), ("Next (t+1)", next_cap)):
            if n_cap is None:
                continue
            n_title = clean_display_title(n_cap.window_title, n_cap.app_name)
            n_text = clean_snippet(self._fetch_capture_full_text(n_cap.capture_id), max_chars=160)
            line = f"{label}: {friendly_app_name(n_cap.app_name)} — {n_title}"
            if n_text and n_text.lower() != n_title.lower():
                line += f" ({n_text})"
            neighbor_parts.append(line)

        return snapshot_text, "\n".join(neighbor_parts)

    def run_summarizer(self, snapshot_text: str, neighbor_context: str = "") -> str:
        """Execute the configured text summarizer without touching SQLite."""
        if not snapshot_text.strip():
            return ""
        return (self.summarizer(snapshot_text, neighbor_context) or "").strip()

    def summarize_entry(self, capture_id: str, *, force_refresh: bool = False) -> str:
        """Return cached or freshly generated on-demand summary and cache it into SQLite."""
        if not force_refresh:
            cached = self.get_cached_summary(capture_id)
            if cached:
                return cached

        snapshot_text, neighbor_context = self.build_summary_context(capture_id)
        if not snapshot_text.strip():
            return ""

        summary = self.run_summarizer(snapshot_text, neighbor_context)
        if summary:
            self.cache_on_demand_summary(capture_id, summary)
        return summary


class _MSG(ctypes.Structure):
    _fields_ = [
        ("hwnd", ctypes.c_void_p),
        ("message", ctypes.c_uint),
        ("wParam", ctypes.c_size_t),
        ("lParam", ctypes.c_ssize_t),
        ("time", ctypes.c_uint),
        ("pt_x", ctypes.c_long),
        ("pt_y", ctypes.c_long),
    ]


class WindowsHotkeyListener:
    """Global Win32 ``RegisterHotKey`` listener with safe fallback on non-Windows/headless hosts."""

    def __init__(
        self,
        hotkey: str,
        on_trigger: Callable[[], None],
        *,
        hotkey_id: int = 1,
        user32: Any | None = None,
    ) -> None:
        self.hotkey = hotkey
        self.on_trigger = on_trigger
        self.hotkey_id = hotkey_id
        self._user32 = user32
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self.registered = False

    def _resolve_user32(self) -> Any | None:
        if self._user32 is not None:
            return self._user32
        if sys.platform != "win32":
            return None
        try:
            return ctypes.windll.user32  # type: ignore[attr-defined]
        except Exception:
            return None

    def start(self) -> bool:
        """Start the background hotkey polling thread. Returns True if thread started."""
        user32 = self._resolve_user32()
        if user32 is None:
            return False
        if self._thread is not None and self._thread.is_alive():
            return True

        self._stop_event.clear()
        ready_event = threading.Event()
        self._thread = threading.Thread(
            target=self._run_loop,
            args=(user32, ready_event),
            name="ghosttrace-hotkey",
            daemon=True,
        )
        self._thread.start()
        ready_event.wait(timeout=1.0)
        return self.registered

    def _run_loop(self, user32: Any, ready_event: threading.Event) -> None:
        modifiers, vk = parse_hotkey_spec(self.hotkey)
        try:
            ok = bool(user32.RegisterHotKey(None, self.hotkey_id, modifiers, vk))
        except Exception:
            ok = False

        self.registered = ok
        ready_event.set()
        if not ok:
            return

        msg = _MSG()
        try:
            while not self._stop_event.is_set():
                has_msg = bool(user32.PeekMessageW(ctypes.byref(msg), None, 0, 0, PM_REMOVE))
                if has_msg and msg.message == WM_HOTKEY and msg.wParam == self.hotkey_id:
                    try:
                        self.on_trigger()
                    except Exception:
                        pass
                else:
                    self._stop_event.wait(0.03)
        finally:
            try:
                user32.UnregisterHotKey(None, self.hotkey_id)
            except Exception:
                pass
            self.registered = False

    def stop(self) -> None:
        """Signal the hotkey thread to unregister and exit."""
        self._stop_event.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=1.5)


class _WidgetTooltip:
    """Lightweight monochrome hover tooltip for compact icon buttons."""

    def __init__(self, widget: Any, text: str) -> None:
        self._widget = widget
        self._text = text
        self._after_id: str | None = None
        self._tip_win: Any = None
        widget.bind("<Enter>", self._schedule, add="+")
        widget.bind("<Leave>", self.hide, add="+")
        widget.bind("<ButtonPress>", self.hide, add="+")

    def set_text(self, text: str) -> None:
        self._text = text
        if self._tip_win is not None:
            self.hide()

    def _schedule(self, _event: Any = None) -> None:
        self._cancel()
        try:
            self._after_id = self._widget.after(350, self._show)
        except Exception:
            pass

    def _cancel(self) -> None:
        if self._after_id is not None:
            try:
                self._widget.after_cancel(self._after_id)
            except Exception:
                pass
            self._after_id = None

    def _show(self) -> None:
        self._after_id = None
        if self._tip_win is not None:
            return
        try:
            import tkinter as tk

            x = self._widget.winfo_rootx() + 4
            y = self._widget.winfo_rooty() + self._widget.winfo_height() + 4
            win = tk.Toplevel(self._widget)
            win.overrideredirect(True)
            win.attributes("-topmost", True)
            win.geometry(f"+{x}+{y}")
            lbl = tk.Label(
                win,
                text=self._text,
                bg=_PILL_BG,
                fg=_TEXT_PRIMARY,
                highlightbackground=_BORDER_DEFAULT,
                highlightthickness=1,
                font=("Segoe UI", 8),
                padx=7,
                pady=3,
            )
            lbl.pack()
            self._tip_win = win
        except Exception:
            self._tip_win = None

    def hide(self, _event: Any = None) -> None:
        self._cancel()
        if self._tip_win is not None:
            try:
                self._tip_win.destroy()
            except Exception:
                pass
            self._tip_win = None


class SpotlightPopupApp:
    """Screenpipe-inspired HiDPI Spotlight drawer (default) and toggleable fullscreen workspace."""

    def __init__(
        self,
        controller: SpotlightController,
        *,
        hotkey: str | None = None,
        enable_global_hotkey: bool = True,
        on_close: Callable[[], None] | None = None,
        initial_mode: LayoutMode = "drawer",
        ui_config: UIConfig | None = None,
        ui_active_event: threading.Event | None = None,
    ) -> None:
        enable_windows_dpi_awareness()
        import tkinter as tk
        from tkinter import ttk

        self.tk = tk
        self.ttk = ttk
        self.controller = controller
        self.ui_config = ui_config if ui_config is not None else controller.ui_config
        self.on_close = on_close
        self.ui_active_event = ui_active_event
        self.layout_mode: LayoutMode = initial_mode
        self.active_app_filter: str | None = None
        self.entries: list[SpotlightEntry] = []
        self._pagination = CardPaginationState(
            page_size=self.ui_config.timeline_page_size,
            max_rendered_cards=self.ui_config.max_rendered_cards,
        )
        self._window_minutes: int = 30
        self._loading_more: bool = False
        self._footer_frame: Any = None
        self._selected_idx: int | None = None
        self._active_entry: SpotlightEntry | None = None
        self._timeline_window: TimelineWindow | None = None
        self._scrubbed_from_idx: int | None = None
        self._card_frames: list[Any] = []
        self._pill_buttons: dict[str | None, Any] = {}
        self._visible = False
        self._pinned = self.layout_mode == "drawer"
        self._dragging = False
        self._drag_origin_x = 0
        self._drag_origin_y = 0
        self._window_origin_x = 0
        self._window_origin_y = 0
        self._custom_drawer_pos: tuple[int, int] | None = None
        self._stop_requested = False
        self._destroyed = False
        self._summarize_req_id: int = 0
        self._ai_retry_req_id: int = 0
        self._summarizing_capture_id: str | None = None
        self._force_next_summarize: bool = False
        self._inspector_view_mode: Literal["original", "summary"] = "original"
        self._search_gen: int = 0
        self._rendered_search_gen: int = 0
        self._results_confirmed_for_query: bool = False
        self._dismissed_filters: set[str] = set()
        self._dismissed_query_text: str = ""
        self._selected_occurrence_id: str | None = None
        self._last_rendered_occ_id: str | None = None
        self._search_cv = threading.Condition()
        self._pending_search: tuple[int, str, str | None, int, int, int, tuple[str, ...], str | None] | None = None
        self._heartbeat_id: str | None = None
        self._search_after_id: str | None = None
        self._search_thread = threading.Thread(
            target=self._search_worker_loop,
            name="ghosttrace-ui-search",
            daemon=True,
        )
        self._search_thread.start()

        self.root = tk.Tk()
        self.root.title("GhostTrace Recall")
        self.root.overrideredirect(True)
        self.root.attributes("-topmost", self._pinned)
        self.root.configure(bg=_BG_ROOT)

        style = ttk.Style(self.root)
        try:
            style.theme_use("clam")
        except Exception:
            pass
        style.configure(
            "GhostTrace.Vertical.TScrollbar",
            troughcolor=_BG_SURFACE,
            background="#2E2E34",
            bordercolor=_BG_SURFACE,
            darkcolor="#2E2E34",
            lightcolor="#2E2E34",
            arrowcolor=_TEXT_MUTED,
            relief="flat",
            width=8,
        )
        style.map(
            "GhostTrace.Vertical.TScrollbar",
            background=[("active", "#3F3F46"), ("pressed", "#52525B")],
        )

        outer = tk.Frame(
            self.root,
            bg=_BG_ROOT,
            highlightbackground=_BORDER_DEFAULT,
            highlightthickness=1,
        )
        outer.pack(fill="both", expand=True)

        # Top Header Bar (draggable in Side Panel mode)
        self.header_bar = tk.Frame(outer, bg=_BG_SURFACE, padx=14, pady=10, cursor="fleur")
        self.header_bar.pack(fill="x")

        self.title_row = tk.Frame(self.header_bar, bg=_BG_SURFACE, cursor="fleur")
        self.title_row.pack(fill="x", pady=(0, 8))

        self.title_lbl = tk.Label(
            self.title_row,
            text="GhostTrace",
            bg=_BG_SURFACE,
            fg=_TEXT_PRIMARY,
            font=("Segoe UI", 11, "bold"),
            anchor="w",
            cursor="fleur",
        )
        self.title_lbl.pack(side="left")

        self.badge_lbl = tk.Label(
            self.title_row,
            text="",
            bg=_PILL_BG,
            fg=_TEXT_SECONDARY,
            highlightbackground=_BORDER_DEFAULT,
            highlightthickness=1,
            font=("Segoe UI", 8),
            padx=8,
            pady=2,
            cursor="fleur",
        )
        self.badge_lbl.pack(side="left", padx=(8, 0))

        self.close_btn = tk.Button(
            self.title_row,
            text="\u2715",
            command=self.hide,
            bg=_BTN_SECONDARY_BG,
            fg=_TEXT_SECONDARY,
            activebackground=_BTN_SECONDARY_HOVER,
            activeforeground=_TEXT_PRIMARY,
            highlightbackground=_BORDER_DEFAULT,
            highlightthickness=1,
            relief="flat",
            font=("Segoe UI", 9, "bold"),
            padx=7,
            pady=2,
            cursor="hand2",
        )
        self.close_btn.pack(side="right")

        self.mode_btn = tk.Button(
            self.title_row,
            text="\u2750" if self.layout_mode == "fullscreen" else "\u29c9",
            command=self.toggle_layout_mode,
            bg=_BTN_SECONDARY_BG,
            fg=_TEXT_SECONDARY,
            activebackground=_BTN_SECONDARY_HOVER,
            activeforeground=_TEXT_PRIMARY,
            highlightbackground=_BORDER_DEFAULT,
            highlightthickness=1,
            relief="flat",
            font=("Segoe UI", 9, "bold"),
            padx=7,
            pady=2,
            cursor="hand2",
        )
        self.mode_btn.pack(side="right", padx=(0, 4))

        for icon_btn in (self.close_btn, self.mode_btn):
            icon_btn.bind(
                "<Enter>",
                lambda _e, b=icon_btn: b.configure(bg=_BTN_SECONDARY_HOVER, fg=_TEXT_PRIMARY),
                add="+",
            )
            icon_btn.bind(
                "<Leave>",
                lambda _e, b=icon_btn: b.configure(bg=_BTN_SECONDARY_BG, fg=_TEXT_SECONDARY),
                add="+",
            )

        self._close_tooltip = _WidgetTooltip(self.close_btn, "Hide (Esc)")
        self._mode_tooltip = _WidgetTooltip(
            self.mode_btn,
            "Dock Side Panel (F11)"
            if self.layout_mode == "fullscreen"
            else "Expand Fullscreen (F11)",
        )

        self.pin_btn = tk.Button(
            self.title_row,
            text="Pinned" if self._pinned else "Pin",
            command=self.toggle_pin,
            bg=_PILL_ACTIVE_BG if self._pinned else _BTN_SECONDARY_BG,
            fg=_PILL_ACTIVE_FG if self._pinned else _PILL_TEXT,
            activebackground=_BTN_PRIMARY_HOVER if self._pinned else _BTN_SECONDARY_HOVER,
            activeforeground=_PILL_ACTIVE_FG if self._pinned else _TEXT_PRIMARY,
            highlightbackground=_BORDER_DEFAULT,
            highlightthickness=1,
            relief="flat",
            font=("Segoe UI", 8, "bold") if self._pinned else ("Segoe UI", 8),
            padx=8,
            pady=3,
            cursor="hand2",
        )
        self.pin_btn.pack(side="right", padx=(0, 6))

        for drag_widget in (self.header_bar, self.title_row, self.title_lbl, self.badge_lbl):
            drag_widget.bind("<ButtonPress-1>", self._on_drag_start)
            drag_widget.bind("<B1-Motion>", self._on_drag_motion)
            drag_widget.bind("<ButtonRelease-1>", self._on_drag_end)

        # Search input row
        search_row = tk.Frame(
            self.header_bar,
            bg=_BG_ELEVATED,
            highlightbackground=_BORDER_DEFAULT,
            highlightthickness=1,
        )
        search_row.pack(fill="x")

        self.query_var = tk.StringVar()
        self.query_var.trace_add("write", self._on_query_var_changed)
        entry_wrap = tk.Frame(search_row, bg=_BG_ELEVATED)
        entry_wrap.pack(side="left", fill="x", expand=True)

        self.search_entry = tk.Entry(
            entry_wrap,
            textvariable=self.query_var,
            bg=_BG_ELEVATED,
            fg=_TEXT_PRIMARY,
            insertbackground=_TEXT_PRIMARY,
            selectbackground="#27272A",
            selectforeground=_TEXT_PRIMARY,
            relief="flat",
            font=("Segoe UI", 12),
        )
        self.search_entry.pack(fill="x", padx=10, pady=8)

        self.placeholder_lbl = tk.Label(
            entry_wrap,
            text="Search anything you've seen...",
            bg=_BG_ELEVATED,
            fg=_TEXT_MUTED,
            font=("Segoe UI", 12),
            anchor="w",
            cursor="xterm",
        )
        self.placeholder_lbl.place(in_=self.search_entry, x=2, y=0, relheight=1.0)
        self.placeholder_lbl.bind("<Button-1>", lambda _e: self.search_entry.focus_set())

        self.clear_btn = tk.Button(
            search_row,
            text="Clear",
            command=self._clear_query,
            bg=_BTN_SECONDARY_BG,
            fg=_PILL_TEXT,
            activebackground=_BTN_SECONDARY_HOVER,
            activeforeground=_TEXT_PRIMARY,
            highlightbackground=_BORDER_DEFAULT,
            highlightthickness=1,
            relief="flat",
            font=("Segoe UI", 8, "bold"),
            padx=10,
            pady=4,
            cursor="hand2",
        )
        self.clear_btn.pack(side="right", padx=6, pady=4)

        # Dynamic App Filter Pills row
        self.pills_frame = tk.Frame(self.header_bar, bg=_BG_SURFACE)
        self.pills_frame.pack(fill="x", pady=(8, 0))

        # Dismissible QueryPlan Filter Pills row (packed conditionally beneath App Filter Pills)
        self.filter_pills_frame = tk.Frame(self.header_bar, bg=_BG_SURFACE)
        self._header_divider = tk.Frame(outer, bg=_BORDER_DEFAULT, height=1)
        self._header_divider.pack(fill="x")

        # Sleek Temporal Context Banner + Occurrence Switcher Bar
        self.context_banner = tk.Frame(
            outer,
            bg=_BG_CARD,
            highlightbackground=_BORDER_DEFAULT,
            highlightthickness=1,
            padx=12,
            pady=5,
        )
        self._context_top_row = tk.Frame(self.context_banner, bg=_BG_CARD)
        self._context_top_row.pack(fill="x")
        self.context_lbl = tk.Label(
            self._context_top_row,
            text="",
            bg=_BG_CARD,
            fg=_LINK_TEXT,
            font=("Segoe UI", 8, "bold"),
            anchor="w",
        )
        self.context_lbl.pack(side="left", fill="x", expand=True)

        self.jump_ref_btn = tk.Button(
            self._context_top_row,
            text="Jump",
            command=self._on_jump_to_reference,
            bg=_BTN_SECONDARY_BG,
            fg=_PILL_TEXT,
            activebackground=_BTN_SECONDARY_HOVER,
            activeforeground=_TEXT_PRIMARY,
            highlightbackground=_BORDER_DEFAULT,
            highlightthickness=1,
            relief="flat",
            font=("Segoe UI", 8),
            padx=8,
            pady=1,
            cursor="hand2",
        )
        self.jump_ref_btn.pack(side="right")

        self.occurrence_bar = tk.Frame(self.context_banner, bg=_BG_CARD)

        # Responsive Draggable Split Body (vertical in Drawer mode, horizontal in Fullscreen)
        self.body = tk.Frame(outer, bg=_BG_ROOT, padx=12, pady=10)
        self.body.pack(fill="both", expand=True)

        self.paned = tk.PanedWindow(
            self.body,
            orient="vertical",
            bg=_BORDER_DEFAULT,
            sashwidth=4,
            sashrelief="flat",
            bd=0,
            relief="flat",
            opaqueresize=True,
        )
        self.paned.pack(fill="both", expand=True)

        # Cards Container
        self.left_pane = tk.Frame(self.paned, bg=_BG_ROOT)
        self.left_pane.grid_rowconfigure(0, weight=1)
        self.left_pane.grid_columnconfigure(0, weight=1)

        self.cards_canvas = tk.Canvas(
            self.left_pane,
            bg=_BG_ROOT,
            highlightthickness=0,
            bd=0,
        )
        self.cards_canvas.grid(row=0, column=0, sticky="nsew")

        self.cards_scroll = ttk.Scrollbar(
            self.left_pane,
            orient="vertical",
            command=self.cards_canvas.yview,
            style="GhostTrace.Vertical.TScrollbar",
        )
        self.cards_scroll.grid(row=0, column=1, sticky="ns")
        self.cards_canvas.configure(yscrollcommand=self._on_canvas_yscroll)

        self.cards_frame = tk.Frame(self.cards_canvas, bg=_BG_ROOT)
        self._canvas_window_id = self.cards_canvas.create_window(
            (0, 0),
            window=self.cards_frame,
            anchor="nw",
        )
        self.cards_frame.bind("<Configure>", self._on_cards_frame_configure)
        self.cards_canvas.bind("<Configure>", self._on_cards_canvas_configure)
        self.left_pane.bind("<MouseWheel>", self._on_mousewheel)
        self.cards_canvas.bind("<MouseWheel>", self._on_mousewheel)
        self.cards_frame.bind("<MouseWheel>", self._on_mousewheel)

        # Memory Inspector Container (header top, action buttons bottom, scrollable text flexes)
        self.right_pane = tk.Frame(
            self.paned,
            bg=_BG_SURFACE,
            highlightbackground=_BORDER_DEFAULT,
            highlightthickness=1,
            padx=14,
            pady=10,
        )

        self.inspector_header = tk.Frame(self.right_pane, bg=_BG_SURFACE)
        self.inspector_header.pack(side="top", fill="x")

        self.detail_title_lbl = tk.Label(
            self.inspector_header,
            text="Select a memory",
            bg=_BG_SURFACE,
            fg=_TEXT_PRIMARY,
            font=("Segoe UI", 11, "bold"),
            anchor="w",
            justify="left",
            wraplength=360,
        )
        self.detail_title_lbl.pack(fill="x")

        self.detail_meta_lbl = tk.Label(
            self.inspector_header,
            text="",
            bg=_BG_SURFACE,
            fg=_TEXT_MUTED,
            font=("Segoe UI", 8),
            anchor="w",
            justify="left",
        )
        self.detail_meta_lbl.pack(fill="x", pady=(2, 2))

        self.detail_topic_lbl = tk.Label(
            self.inspector_header,
            text="",
            bg=_BG_SURFACE,
            fg=_TEXT_SECONDARY,
            font=("Segoe UI", 8, "italic"),
            anchor="w",
            justify="left",
        )
        # Packed dynamically only when topic adds distinct info

        self.detail_link_lbl = tk.Label(
            self.inspector_header,
            text="",
            bg=_BG_SURFACE,
            fg=_LINK_TEXT,
            font=("Segoe UI", 9, "underline"),
            anchor="w",
            justify="left",
            cursor="hand2",
        )
        self.detail_link_lbl.pack(fill="x", pady=(2, 6))
        self.detail_link_lbl.bind("<Button-1>", lambda _e: self._on_activate())
        self.detail_link_lbl.bind("<Enter>", lambda _e: self.detail_link_lbl.configure(fg=_LINK_HOVER))
        self.detail_link_lbl.bind("<Leave>", lambda _e: self.detail_link_lbl.configure(fg=_LINK_TEXT))

        # Reversible Original | AI Summary segmented toggle (packed only when cached summary exists)
        self.inspector_view_row = tk.Frame(self.inspector_header, bg=_BG_SURFACE)
        self.view_toggle_frame = tk.Frame(
            self.inspector_view_row,
            bg=_PILL_BG,
            highlightbackground=_BORDER_DEFAULT,
            highlightthickness=1,
        )
        self.view_toggle_frame.pack(side="left")

        self.view_original_btn = tk.Button(
            self.view_toggle_frame,
            text="Original",
            command=lambda: self._set_inspector_view("original"),
            bg=_PILL_ACTIVE_BG,
            fg=_PILL_ACTIVE_FG,
            activebackground=_BTN_PRIMARY_HOVER,
            activeforeground=_PILL_ACTIVE_FG,
            bd=0,
            relief="flat",
            font=("Segoe UI", 8, "bold"),
            padx=9,
            pady=2,
            cursor="hand2",
        )
        self.view_original_btn.pack(side="left")

        self.view_summary_btn = tk.Button(
            self.view_toggle_frame,
            text="AI Summary",
            command=lambda: self._set_inspector_view("summary"),
            bg=_PILL_BG,
            fg=_TEXT_SECONDARY,
            activebackground=_BTN_SECONDARY_HOVER,
            activeforeground=_TEXT_PRIMARY,
            bd=0,
            relief="flat",
            font=("Segoe UI", 8),
            padx=9,
            pady=2,
            cursor="hand2",
        )
        self.view_summary_btn.pack(side="left")

        self.summary_ready_lbl = tk.Label(
            self.inspector_view_row,
            text="AI Summary ready",
            bg=_PILL_BG,
            fg=_TEXT_SECONDARY,
            highlightbackground=_BORDER_DEFAULT,
            highlightthickness=1,
            font=("Segoe UI", 8),
            padx=7,
            pady=2,
        )
        self.summary_ready_lbl.pack(side="left", padx=(8, 0))

        # Pack action buttons at bottom BEFORE expanding text container so buttons never clip
        self.action_row = tk.Frame(self.right_pane, bg=_BG_SURFACE)
        self.action_row.pack(side="bottom", fill="x", pady=(8, 0))

        self.open_btn = tk.Button(
            self.action_row,
            text="Open Source (Enter)",
            command=self._on_activate,
            bg=_BTN_PRIMARY,
            fg=_BTN_PRIMARY_FG,
            activebackground=_BTN_PRIMARY_HOVER,
            activeforeground=_BTN_PRIMARY_FG,
            relief="flat",
            font=("Segoe UI", 9, "bold"),
            padx=12,
            pady=6,
            cursor="hand2",
            state="disabled",
        )
        self.open_btn.pack(side="left")

        self.copy_btn = tk.Button(
            self.action_row,
            text="Copy Link",
            command=self._copy_selected_link,
            bg=_BTN_SECONDARY_BG,
            fg=_PILL_TEXT,
            activebackground=_BTN_SECONDARY_HOVER,
            activeforeground=_TEXT_PRIMARY,
            highlightbackground=_BORDER_DEFAULT,
            highlightthickness=1,
            relief="flat",
            font=("Segoe UI", 9),
            padx=10,
            pady=6,
            cursor="hand2",
            state="disabled",
        )
        self.copy_btn.pack(side="left", padx=(8, 0))

        self.summarize_btn = tk.Button(
            self.action_row,
            text="Summarize",
            command=self._on_summarize,
            bg=_BTN_SECONDARY_BG,
            fg=_PILL_TEXT,
            activebackground=_BTN_SECONDARY_HOVER,
            activeforeground=_TEXT_PRIMARY,
            highlightbackground=_BORDER_DEFAULT,
            highlightthickness=1,
            relief="flat",
            font=("Segoe UI", 9),
            padx=10,
            pady=6,
            cursor="hand2",
            state="disabled",
        )
        self.summarize_btn.pack(side="left", padx=(8, 0))
        self.summarize_btn.bind("<Shift-Button-1>", self._on_summarize_shift_press)

        self.reveal_btn = tk.Button(
            self.action_row,
            text="Reveal",
            command=self._reveal_selected_file,
            bg=_BTN_SECONDARY_BG,
            fg=_PILL_TEXT,
            activebackground=_BTN_SECONDARY_HOVER,
            activeforeground=_TEXT_PRIMARY,
            highlightbackground=_BORDER_DEFAULT,
            highlightthickness=1,
            relief="flat",
            font=("Segoe UI", 9),
            padx=10,
            pady=6,
            cursor="hand2",
        )
        # Packed dynamically only when selected memory has a local file:/// URI

        # Compact single-row Global Cross-App Timeline Strip above action buttons
        self.timeline_bar = tk.Frame(
            self.right_pane,
            bg=_BG_SURFACE,
            pady=4,
        )
        self.timeline_bar.pack(side="bottom", fill="x", pady=(6, 0))

        self.earlier_btn = tk.Button(
            self.timeline_bar,
            text="← Earlier",
            command=self._step_earlier,
            bg=_BTN_SECONDARY_BG,
            fg=_PILL_TEXT,
            activebackground=_BTN_SECONDARY_HOVER,
            activeforeground=_TEXT_PRIMARY,
            highlightbackground=_BORDER_DEFAULT,
            highlightthickness=1,
            relief="flat",
            font=("Segoe UI", 8),
            padx=6,
            pady=2,
            cursor="hand2",
            state="disabled",
        )
        self.earlier_btn.pack(side="left")

        self.timeline_chips_frame = tk.Frame(self.timeline_bar, bg=_BG_SURFACE)
        self.timeline_chips_frame.pack(side="left", fill="x", expand=True, padx=4)

        self.back_match_btn = tk.Button(
            self.timeline_bar,
            text="Back to Match",
            command=self._back_to_match,
            bg=_PILL_ACTIVE_BG,
            fg=_PILL_ACTIVE_FG,
            activebackground=_BTN_PRIMARY_HOVER,
            activeforeground=_PILL_ACTIVE_FG,
            relief="flat",
            font=("Segoe UI", 8, "bold"),
            padx=6,
            pady=2,
            cursor="hand2",
        )
        # Packed dynamically only when scrubbed away from selected search match

        self.later_btn = tk.Button(
            self.timeline_bar,
            text="Later →",
            command=self._step_later,
            bg=_BTN_SECONDARY_BG,
            fg=_PILL_TEXT,
            activebackground=_BTN_SECONDARY_HOVER,
            activeforeground=_TEXT_PRIMARY,
            highlightbackground=_BORDER_DEFAULT,
            highlightthickness=1,
            relief="flat",
            font=("Segoe UI", 8),
            padx=6,
            pady=2,
            cursor="hand2",
            state="disabled",
        )
        self.later_btn.pack(side="right")

        text_frame = tk.Frame(
            self.right_pane,
            bg=_BG_ELEVATED,
            highlightbackground=_BORDER_DEFAULT,
            highlightthickness=1,
        )
        text_frame.pack(side="top", fill="both", expand=True)
        text_frame.grid_rowconfigure(0, weight=1)
        text_frame.grid_columnconfigure(0, weight=1)

        # height=1 allows tk.Text to flex cleanly without pushing bottom buttons off-screen
        self.detail_text = tk.Text(
            text_frame,
            height=1,
            wrap="word",
            bg=_BG_ELEVATED,
            fg=_TEXT_SECONDARY,
            selectbackground="#27272A",
            selectforeground=_TEXT_PRIMARY,
            inactiveselectbackground="#27272A",
            relief="flat",
            borderwidth=0,
            padx=10,
            pady=8,
            font=("Segoe UI", 9),
            state="disabled",
        )
        self.detail_text.grid(row=0, column=0, sticky="nsew")

        detail_scroll = ttk.Scrollbar(
            text_frame,
            orient="vertical",
            command=self.detail_text.yview,
            style="GhostTrace.Vertical.TScrollbar",
        )
        detail_scroll.grid(row=0, column=1, sticky="ns")
        self.detail_text.configure(yscrollcommand=detail_scroll.set)

        # Bottom Status Bar
        self.status_lbl = tk.Label(
            outer,
            text="",
            bg=_BG_ROOT,
            fg=_TEXT_MUTED,
            font=("Segoe UI", 8),
            anchor="w",
            padx=14,
            pady=5,
        )
        self.status_lbl.pack(fill="x")

        # Keybindings
        self.search_entry.bind("<KeyRelease>", self._on_query_key_release)
        self.search_entry.bind("<Down>", self._on_move_down)
        self.search_entry.bind("<Up>", self._on_move_up)
        self.search_entry.bind("<Prior>", self._on_page_up)
        self.search_entry.bind("<Next>", self._on_page_down)
        self.search_entry.bind("<Return>", self._on_return_key)
        self.root.bind("<Escape>", lambda _e: self.hide())
        self.root.bind("<F11>", lambda _e: self.toggle_layout_mode())
        self.root.bind("<Prior>", self._on_page_up)
        self.root.bind("<Next>", self._on_page_down)
        self.root.bind("<Alt-Left>", lambda _e: self._step_earlier())
        self.root.bind("<Alt-Right>", lambda _e: self._step_later())
        self.search_entry.bind("<Alt-Left>", lambda _e: self._step_earlier())
        self.search_entry.bind("<Alt-Right>", lambda _e: self._step_later())

        self._apply_layout_mode()
        self._close_tooltip.hide()
        self._mode_tooltip.hide()
        self.root.withdraw()
        self._refresh_header_state()
        self._render_empty_state("")

        self.hotkey_listener: WindowsHotkeyListener | None = None
        if enable_global_hotkey:
            hk = hotkey or controller.config.hotkey
            self.hotkey_listener = WindowsHotkeyListener(
                hk,
                on_trigger=lambda: self.root.after(0, self.toggle),
            )
            self.hotkey_listener.start()

    def _current_wrap_width(self) -> int:
        screen_w = self.root.winfo_screenwidth()
        screen_h = self.root.winfo_screenheight()
        width, _h, _x, _y = compute_spotlight_geometry(screen_w, screen_h, self.layout_mode)
        if self.layout_mode == "fullscreen":
            return max(300, int(width * 0.40))
        return max(280, width - 64)

    def _apply_layout_mode(self) -> None:
        screen_w = self.root.winfo_screenwidth()
        screen_h = self.root.winfo_screenheight()
        width, height, pos_x, pos_y = compute_spotlight_geometry(
            screen_w, screen_h, self.layout_mode
        )
        if self.layout_mode == "drawer" and self._custom_drawer_pos is not None:
            pos_x, pos_y = self._custom_drawer_pos
        self.root.geometry(f"{width}x{height}+{pos_x}+{pos_y}")

        for pane_child in self.paned.panes():
            self.paned.forget(pane_child)

        if self.layout_mode == "fullscreen":
            self.mode_btn.configure(text="\u2750")
            self._mode_tooltip.set_text("Dock Side Panel (F11)")
            drag_cursor = "arrow"
            self.paned.configure(orient="horizontal")
            self.paned.add(self.left_pane, minsize=280, stretch="always")
            self.paned.add(self.right_pane, minsize=380, stretch="always")
            detail_wrap = max(360, int(width * 0.50))
        else:
            self.mode_btn.configure(text="\u29c9")
            self._mode_tooltip.set_text("Expand Fullscreen (F11)")
            drag_cursor = "fleur"
            self.paned.configure(orient="vertical")
            self.paned.add(self.left_pane, minsize=130, stretch="always")
            self.paned.add(self.right_pane, minsize=250, stretch="always")
            detail_wrap = max(280, width - 68)

        for w in (self.header_bar, self.title_row, self.title_lbl, self.badge_lbl):
            try:
                w.configure(cursor=drag_cursor)
            except Exception:
                pass

        self.detail_title_lbl.configure(wraplength=detail_wrap)
        self.root.after_idle(self._position_paned_sash)

        if self.entries:
            current = self._selected_idx if self._selected_idx is not None else 0
            self._render_cards(self.query_var.get())
            if 0 <= current < len(self.entries):
                self._select_index(current)

    def _set_pinned(self, pinned: bool) -> None:
        """Apply always-on-top pinning state and keep the Pin button in sync."""
        self._pinned = pinned
        self.root.attributes("-topmost", self._pinned)
        if self._pinned:
            self.pin_btn.configure(
                text="Pinned",
                bg=_PILL_ACTIVE_BG,
                fg=_PILL_ACTIVE_FG,
                activebackground=_BTN_PRIMARY_HOVER,
                activeforeground=_PILL_ACTIVE_FG,
                font=("Segoe UI", 8, "bold"),
            )
        else:
            self.pin_btn.configure(
                text="Pin",
                bg=_BTN_SECONDARY_BG,
                fg=_PILL_TEXT,
                activebackground=_BTN_SECONDARY_HOVER,
                activeforeground=_TEXT_PRIMARY,
                font=("Segoe UI", 8),
            )

    def toggle_pin(self) -> None:
        """Toggle always-on-top pinning."""
        self._set_pinned(not self._pinned)

    def _on_drag_start(self, event: Any) -> None:
        if self.layout_mode != "drawer":
            return
        self._dragging = True
        self._drag_origin_x = int(event.x_root)
        self._drag_origin_y = int(event.y_root)
        self._window_origin_x = int(self.root.winfo_x())
        self._window_origin_y = int(self.root.winfo_y())

    def _on_drag_motion(self, event: Any) -> None:
        if not self._dragging or self.layout_mode != "drawer":
            return
        dx = int(event.x_root) - self._drag_origin_x
        dy = int(event.y_root) - self._drag_origin_y
        new_x = self._window_origin_x + dx
        new_y = self._window_origin_y + dy
        self._custom_drawer_pos = (new_x, new_y)
        self.root.geometry(f"+{new_x}+{new_y}")

    def _on_drag_end(self, _event: Any = None) -> None:
        self._dragging = False

    def _position_paned_sash(self) -> None:
        """Position PanedWindow sash cleanly (Inspector >=52% in drawer; higher on 1-2 hits)."""
        try:
            self.root.update_idletasks()
            if self.layout_mode == "fullscreen":
                paned_w = self.paned.winfo_width()
                if paned_w > 200:
                    self.paned.sash_place(0, int(paned_w * 0.45), 0)
            else:
                paned_h = self.paned.winfo_height()
                if paned_h > 200:
                    # Give Inspector >= 52% by default; ~65% when only 1-2 cards are shown
                    top_ratio = 0.35 if 1 <= len(self.entries) <= 2 else 0.46
                    top_h = max(130, min(paned_h - 250, int(paned_h * top_ratio)))
                    self.paned.sash_place(0, 0, top_h)
        except Exception:
            pass

    def toggle_layout_mode(self) -> None:
        """Toggle between Mode A (1/4-screen portrait drawer) and Mode B (fullscreen workspace)."""
        self.layout_mode = "fullscreen" if self.layout_mode == "drawer" else "drawer"
        if self.layout_mode == "drawer":
            self._set_pinned(True)
        self._apply_layout_mode()

    def _on_cards_frame_configure(self, _event: Any = None) -> None:
        self.cards_canvas.configure(scrollregion=self.cards_canvas.bbox("all"))

    def _on_cards_canvas_configure(self, event: Any) -> None:
        self.cards_canvas.itemconfigure(self._canvas_window_id, width=event.width)

    def _on_canvas_yscroll(self, first: str, last: str) -> None:
        self.cards_scroll.set(first, last)
        try:
            if float(first) > 0.0 and float(last) >= 0.85:
                self._maybe_load_more()
        except Exception:
            pass

    def _on_mousewheel(self, event: Any) -> str:
        delta = -1 * (event.delta // 120) if getattr(event, "delta", 0) else 0
        if delta:
            self.cards_canvas.yview_scroll(delta, "units")
            self._check_scroll_load_more()
        return "break"

    def _bind_mousewheel_recursive(self, widget: Any) -> None:
        widget.bind("<MouseWheel>", self._on_mousewheel)
        for child in widget.winfo_children():
            self._bind_mousewheel_recursive(child)

    def _on_page_up(self, event: Any = None) -> str | None:
        if event is not None and getattr(event, "widget", None) is self.detail_text:
            return None
        self.cards_canvas.yview_scroll(-1, "pages")
        return "break"

    def _on_page_down(self, event: Any = None) -> str | None:
        if event is not None and getattr(event, "widget", None) is self.detail_text:
            return None
        self.cards_canvas.yview_scroll(1, "pages")
        self._check_scroll_load_more()
        return "break"

    def _check_scroll_load_more(self) -> None:
        try:
            _first, last = self.cards_canvas.yview()
            if last >= 0.85:
                self._maybe_load_more()
        except Exception:
            pass

    def _clear_loading_more(self) -> None:
        self._loading_more = False

    def _maybe_load_more(self) -> None:
        if self._loading_more or not self._pagination.can_load_more():
            return
        self._loading_more = True
        try:
            start_idx = len(self.entries)
            new_entries = self.controller.load_next_page(self._pagination)
            if new_entries:
                self.entries = self._pagination.entries
                self._append_cards_batch(new_entries, start_idx=start_idx)
            else:
                self._render_footer()
        finally:
            try:
                self.root.after_idle(self._clear_loading_more)
            except Exception:
                self._loading_more = False

    def _refresh_header_state(self) -> int:
        total = self.controller.capture_count()
        noun = "memory" if total == 1 else "memories"
        self.badge_lbl.configure(text=f"Zero-Disk • {total} {noun}")
        self._rebuild_app_pills()
        return total

    def _update_pill_styles(self) -> None:
        for app_key, btn in self._pill_buttons.items():
            is_active = (app_key is None and self.active_app_filter is None) or (
                app_key is not None
                and self.active_app_filter is not None
                and app_key.lower() == self.active_app_filter.lower()
            )
            btn.configure(
                bg=_PILL_ACTIVE_BG if is_active else _PILL_BG,
                fg=_PILL_ACTIVE_FG if is_active else _TEXT_MUTED,
                activebackground=_BTN_PRIMARY_HOVER if is_active else _BTN_SECONDARY_HOVER,
                activeforeground=_PILL_ACTIVE_FG if is_active else _TEXT_PRIMARY,
                font=("Segoe UI", 8, "bold" if is_active else "normal"),
            )

    def _rebuild_app_pills(self) -> None:
        for child in self.pills_frame.winfo_children():
            child.destroy()
        self._pill_buttons.clear()

        pills: list[tuple[str | None, str]] = [(None, "All")]
        for raw_app, friendly in self.controller.available_apps(limit=6):
            pills.append((raw_app, friendly))

        for app_key, label in pills:
            is_active = (app_key is None and self.active_app_filter is None) or (
                app_key is not None
                and self.active_app_filter is not None
                and app_key.lower() == self.active_app_filter.lower()
            )
            btn = self.tk.Button(
                self.pills_frame,
                text=label,
                command=lambda k=app_key: self._select_app_filter(k),
                bg=_PILL_ACTIVE_BG if is_active else _PILL_BG,
                fg=_PILL_ACTIVE_FG if is_active else _TEXT_MUTED,
                activebackground=_BTN_PRIMARY_HOVER if is_active else _BTN_SECONDARY_HOVER,
                activeforeground=_PILL_ACTIVE_FG if is_active else _TEXT_PRIMARY,
                highlightbackground=_BORDER_DEFAULT,
                highlightthickness=1,
                relief="flat",
                font=("Segoe UI", 8, "bold" if is_active else "normal"),
                padx=9,
                pady=2,
                cursor="hand2",
            )
            btn.pack(side="left", padx=(0, 6))
            self._pill_buttons[app_key] = btn

    def _select_app_filter(self, app_key: str | None) -> None:
        self.active_app_filter = app_key
        self._update_pill_styles()
        self._perform_search(reset_window=True)

    def _render_filter_pills(self, plan: QueryPlan | None) -> None:
        for child in self.filter_pills_frame.winfo_children():
            child.destroy()
        if plan is None or not plan.active_pills:
            self.filter_pills_frame.pack_forget()
            return
        self.filter_pills_frame.pack(fill="x", pady=(6, 0))
        for pill in plan.active_pills:
            chip = self.tk.Frame(
                self.filter_pills_frame,
                bg=_PILL_BG,
                highlightbackground=_BORDER_DEFAULT,
                highlightthickness=1,
            )
            chip.pack(side="left", padx=(0, 6))
            self.tk.Label(
                chip,
                text=pill.label,
                bg=_PILL_BG,
                fg=_TEXT_SECONDARY,
                font=("Segoe UI", 8),
                padx=7,
                pady=1,
            ).pack(side="left")
            self.tk.Button(
                chip,
                text="\u00d7",
                command=lambda k=pill.key: self._dismiss_filter_pill(k),
                bg=_PILL_BG,
                fg=_TEXT_MUTED,
                activebackground=_BTN_SECONDARY_HOVER,
                activeforeground=_TEXT_PRIMARY,
                relief="flat",
                borderwidth=0,
                font=("Segoe UI", 8, "bold"),
                padx=5,
                pady=0,
                cursor="hand2",
            ).pack(side="left")

    def _dismiss_filter_pill(self, key: str) -> None:
        self._dismissed_query_text = self.query_var.get()
        self._dismissed_filters.add(key)
        self._perform_search(reset_window=False)

    def _sync_placeholder(self) -> None:
        if self.query_var.get():
            self.placeholder_lbl.place_forget()
        else:
            self.placeholder_lbl.place(in_=self.search_entry, x=2, y=0, relheight=1.0)

    def _clear_query(self) -> None:
        if self._search_after_id is not None:
            try:
                self.root.after_cancel(self._search_after_id)
            except Exception:
                pass
            self._search_after_id = None
        self.query_var.set("")
        self._dismissed_filters.clear()
        self._dismissed_query_text = ""
        self._selected_occurrence_id = None
        self._render_filter_pills(None)
        self.active_app_filter = None
        self._update_pill_styles()
        self._sync_placeholder()
        self._perform_search(reset_window=True)
        self.search_entry.focus_set()

    def show(self) -> None:
        if self.ui_active_event is not None:
            self.ui_active_event.set()
        self._apply_layout_mode()
        self._refresh_header_state()
        self.root.attributes("-topmost", self._pinned)
        self.root.deiconify()
        self.root.lift()
        self.root.focus_force()
        self.search_entry.focus_set()
        self.search_entry.select_range(0, "end")
        self._visible = True
        self._sync_placeholder()
        self._perform_search(reset_window=True)

    def hide(self) -> None:
        self._summarize_req_id += 1
        self._summarizing_capture_id = None
        self._search_gen += 1
        if self._search_after_id is not None:
            try:
                self.root.after_cancel(self._search_after_id)
            except Exception:
                pass
            self._search_after_id = None
        self._close_tooltip.hide()
        self._mode_tooltip.hide()
        self.root.withdraw()
        self._visible = False
        if self.ui_active_event is not None:
            self.ui_active_event.clear()

    def toggle(self) -> None:
        if self._visible:
            self.hide()
        else:
            self.show()

    def _on_query_var_changed(self, *_args: Any) -> None:
        self._results_confirmed_for_query = False
        current = self.query_var.get()
        if current != self._dismissed_query_text:
            self._dismissed_filters.clear()
            self._selected_occurrence_id = None
            self._dismissed_query_text = current

    def _on_query_key_release(self, event: Any = None) -> None:
        self._sync_placeholder()
        if event is not None and event.keysym in {
            "Up",
            "Down",
            "Prior",
            "Next",
            "Return",
            "Escape",
            "F11",
            "Shift_L",
            "Shift_R",
            "Control_L",
            "Control_R",
            "Alt_L",
            "Alt_R",
            "Tab",
        }:
            return
        self._results_confirmed_for_query = False
        self._search_gen += 1
        if self._search_after_id is not None:
            try:
                self.root.after_cancel(self._search_after_id)
            except Exception:
                pass
        self._search_after_id = self.root.after(220, lambda: self._perform_search(reset_window=True))

    def _select_occurrence(self, occ_id: str | None) -> None:
        self._selected_occurrence_id = occ_id
        self._perform_search(reset_window=True)

    def _refresh_context_banner(self) -> None:
        ref = self._pagination.temporal_reference or self.controller.last_temporal_reference
        if ref is None:
            self.context_banner.pack_forget()
            return

        occs = self._pagination.occurrences
        active_occ_id = self._pagination.active_occurrence_id
        self.context_lbl.configure(
            text=ref.banner_text(
                occurrence_count=len(occs) if occs else 1,
                active_occurrence_id=active_occ_id,
            )
        )
        self.jump_ref_btn.configure(text=ref.jump_button_text())

        for child in self.occurrence_bar.winfo_children():
            child.destroy()
        if len(occs) > 1:
            self.occurrence_bar.pack(fill="x", pady=(6, 0))
            pill_specs: list[tuple[str | None, str]] = [(None, f"All ({len(occs)})")]
            for occ in occs[:5]:
                pill_specs.append((occ.occurrence_id, occ.time_label))
            for occ_key, label in pill_specs:
                is_active = occ_key == active_occ_id
                btn = self.tk.Button(
                    self.occurrence_bar,
                    text=label,
                    command=lambda k=occ_key: self._select_occurrence(k),
                    bg=_PILL_ACTIVE_BG if is_active else _PILL_BG,
                    fg=_PILL_ACTIVE_FG if is_active else _TEXT_MUTED,
                    activebackground=_BTN_PRIMARY_HOVER if is_active else _BTN_SECONDARY_HOVER,
                    activeforeground=_PILL_ACTIVE_FG if is_active else _TEXT_PRIMARY,
                    highlightbackground=_BORDER_DEFAULT,
                    highlightthickness=1,
                    relief="flat",
                    font=("Segoe UI", 8, "bold" if is_active else "normal"),
                    padx=8,
                    pady=1,
                    cursor="hand2",
                )
                btn.pack(side="left", padx=(0, 6))
        else:
            self.occurrence_bar.pack_forget()

        if not self.context_banner.winfo_manager():
            self.context_banner.pack(fill="x", before=self.body)

    def _clear_timeline_chips(self) -> None:
        for child in self.timeline_chips_frame.winfo_children():
            child.destroy()

    def _render_timeline_strip(self, capture_id: str | None) -> None:
        self._clear_timeline_chips()
        if not capture_id:
            self._timeline_window = None
            self.earlier_btn.configure(state="disabled")
            self.later_btn.configure(state="disabled")
            self.back_match_btn.pack_forget()
            return

        before_n = 3 if self.layout_mode == "fullscreen" else 2
        after_n = 3 if self.layout_mode == "fullscreen" else 2
        window = self.controller.get_timeline(capture_id, before=before_n, after=after_n)
        self._timeline_window = window
        if window is None:
            self.earlier_btn.configure(state="disabled")
            self.later_btn.configure(state="disabled")
            self.back_match_btn.pack_forget()
            return

        self.earlier_btn.configure(state="normal" if window.before else "disabled")
        self.later_btn.configure(state="normal" if window.after else "disabled")

        if self._scrubbed_from_idx is not None:
            if not self.back_match_btn.winfo_manager():
                self.back_match_btn.pack(side="right", padx=(4, 4))
        else:
            self.back_match_btn.pack_forget()

        max_app_chars = 10 if self.layout_mode == "fullscreen" else 7
        for item in window.before:
            chip = self.tk.Button(
                self.timeline_chips_frame,
                text=item.chip_label(max_app_chars=max_app_chars),
                command=lambda cid=item.capture_id: self._scrub_to_capture_id(cid),
                bg=_PILL_BG,
                fg=_TEXT_SECONDARY,
                activebackground=_BTN_SECONDARY_HOVER,
                activeforeground=_TEXT_PRIMARY,
                highlightbackground=_BORDER_DEFAULT,
                highlightthickness=1,
                relief="flat",
                font=("Segoe UI", 8),
                padx=5,
                pady=1,
                cursor="hand2",
            )
            chip.pack(side="left", padx=2)

        cur_clock = format_short_clock(window.current.captured_at_ms)
        cur_chip = self.tk.Label(
            self.timeline_chips_frame,
            text=f"● {cur_clock}",
            bg=_PILL_ACTIVE_BG,
            fg=_PILL_ACTIVE_FG,
            font=("Segoe UI", 8, "bold"),
            padx=6,
            pady=2,
        )
        cur_chip.pack(side="left", padx=3)

        for item in window.after:
            chip = self.tk.Button(
                self.timeline_chips_frame,
                text=item.chip_label(max_app_chars=max_app_chars),
                command=lambda cid=item.capture_id: self._scrub_to_capture_id(cid),
                bg=_PILL_BG,
                fg=_TEXT_SECONDARY,
                activebackground=_BTN_SECONDARY_HOVER,
                activeforeground=_TEXT_PRIMARY,
                highlightbackground=_BORDER_DEFAULT,
                highlightthickness=1,
                relief="flat",
                font=("Segoe UI", 8),
                padx=5,
                pady=1,
                cursor="hand2",
            )
            chip.pack(side="left", padx=2)

    def _scrub_to_capture_id(self, capture_id: str) -> None:
        entry = self.controller.fetch_entry_by_id(capture_id)
        if entry is None:
            return
        if self._scrubbed_from_idx is None:
            self._scrubbed_from_idx = self._selected_idx
        self._inspector_view_mode = "original"
        self._update_details_panel(entry, is_scrubbed=True)

    def _step_earlier(self) -> str:
        if self._timeline_window and self._timeline_window.before:
            self._scrub_to_capture_id(self._timeline_window.before[-1].capture_id)
        return "break"

    def _step_later(self) -> str:
        if self._timeline_window and self._timeline_window.after:
            self._scrub_to_capture_id(self._timeline_window.after[0].capture_id)
        return "break"

    def _back_to_match(self) -> None:
        idx = self._scrubbed_from_idx
        self._scrubbed_from_idx = None
        if idx is not None and 0 <= idx < len(self.entries):
            self._select_index(idx)
        elif self.entries:
            self._select_index(0)

    def _on_jump_to_reference(self) -> None:
        ref = self._pagination.temporal_reference or self.controller.last_temporal_reference
        if ref is not None:
            self._scrub_to_capture_id(ref.reference_capture_id)

    def _on_step_wider(self) -> None:
        next_win = self._pagination.next_window_minutes
        if next_win is not None:
            self._window_minutes = next_win
            self._perform_search(reset_window=False)

    def _perform_search(self, *, reset_window: bool = True) -> None:
        if self._search_after_id is not None:
            try:
                self.root.after_cancel(self._search_after_id)
            except Exception:
                pass
            self._search_after_id = None
        self._scrubbed_from_idx = None
        self._loading_more = False
        if reset_window:
            self._window_minutes = 30
        query = self.query_var.get()
        app_filter = self.active_app_filter
        win_min = self._window_minutes
        page_size = self.ui_config.timeline_page_size
        max_cards = self.ui_config.max_rendered_cards
        dismissed_snap = tuple(sorted(self._dismissed_filters))
        occ_id = self._selected_occurrence_id

        self._search_gen += 1
        gen = self._search_gen
        try:
            self.status_lbl.configure(text="Searching...")
        except Exception:
            pass

        with self._search_cv:
            self._pending_search = (
                gen,
                query,
                app_filter,
                win_min,
                page_size,
                max_cards,
                dismissed_snap,
                occ_id,
            )
            self._search_cv.notify_all()

    def _search_worker_loop(self) -> None:
        while True:
            with self._search_cv:
                while self._pending_search is None and not self._destroyed:
                    self._search_cv.wait()
                if self._destroyed:
                    self._pending_search = None
                    break
                task = self._pending_search
                self._pending_search = None

            assert task is not None
            gen, query, app_filter, win_min, page_size, max_cards, dismissed_snap, occ_id = task
            if self._destroyed or gen != self._search_gen:
                continue

            read_conn = None
            try:
                db_path = resolve_db_path_from_conn(self.controller.searcher.conn)
                if db_path is not None:
                    read_conn = connect_db(db_path)
                    read_conn.execute("PRAGMA query_only = ON;")
                    worker_searcher = HybridSearcher(
                        read_conn,
                        embedder=self.controller.searcher.embedder,
                        config=self.controller.searcher.config,
                    )
                    worker_ctrl = SpotlightController(
                        worker_searcher,
                        config=self.controller.config,
                        ui_config=self.controller.ui_config,
                        vlm_config=self.controller.vlm_config,
                        scope_label=self.controller.scope_label,
                    )
                else:
                    worker_ctrl = self.controller

                state = worker_ctrl.start_paginated_query(
                    query,
                    app_filter=app_filter,
                    window_minutes=win_min,
                    page_size=page_size,
                    max_rendered_cards=max_cards,
                    dismissed_filters=set(dismissed_snap) if dismissed_snap else None,
                    selected_occurrence_id=occ_id,
                )
                temporal_ref = worker_ctrl.last_temporal_reference
            except Exception:
                continue
            finally:
                if read_conn is not None:
                    try:
                        read_conn.close()
                    except Exception:
                        pass

            if self._destroyed or gen != self._search_gen:
                continue

            try:
                self.root.after(
                    0,
                    lambda g=gen, q=query, st=state, ref=temporal_ref: self._apply_search_result(
                        g, q, st, ref
                    ),
                )
            except Exception:
                pass

    def _execute_immediate_search(self, *, reset_window: bool = True) -> None:
        """Synchronously run and display the current query (used on first Enter confirmation)."""
        if self._search_after_id is not None:
            try:
                self.root.after_cancel(self._search_after_id)
            except Exception:
                pass
            self._search_after_id = None
        self._scrubbed_from_idx = None
        self._loading_more = False
        if reset_window:
            self._window_minutes = 30
        query = self.query_var.get()
        self._search_gen += 1
        gen = self._search_gen
        with self._search_cv:
            self._pending_search = None

        state = self.controller.start_paginated_query(
            query,
            app_filter=self.active_app_filter,
            window_minutes=self._window_minutes,
            page_size=self.ui_config.timeline_page_size,
            max_rendered_cards=self.ui_config.max_rendered_cards,
            dismissed_filters=set(self._dismissed_filters) if self._dismissed_filters else None,
            selected_occurrence_id=self._selected_occurrence_id,
        )
        self._rendered_search_gen = gen
        self._pagination = state
        self.entries = state.entries
        self._render_filter_pills(state.query_plan)
        self._refresh_context_banner()
        self._render_cards(query)

    def _apply_search_result(
        self,
        gen: int,
        query: str,
        state: CardPaginationState,
        temporal_ref: TemporalReferenceInfo | None,
    ) -> None:
        if self._destroyed or gen != self._search_gen:
            return
        self._rendered_search_gen = gen
        self.controller.last_temporal_reference = temporal_ref
        self.controller.last_temporal_anchor = temporal_ref
        self._pagination = state
        self.entries = state.entries
        self._render_filter_pills(state.query_plan)
        self._refresh_context_banner()
        self._render_cards(query)

    def _clear_cards_ui(self) -> None:
        for child in self.cards_frame.winfo_children():
            child.destroy()
        self._card_frames.clear()
        self._footer_frame = None
        self._last_rendered_occ_id = None

    def _render_footer(self) -> None:
        if self._footer_frame is not None:
            try:
                self._footer_frame.destroy()
            except Exception:
                pass
            self._footer_frame = None

        footer = self.tk.Frame(
            self.cards_frame,
            bg=_BG_SURFACE,
            highlightbackground=_BORDER_DEFAULT,
            highlightthickness=1,
            padx=12,
            pady=8,
        )
        footer.pack(fill="x", pady=(2, 6))
        self._footer_frame = footer

        summary_lbl = self.tk.Label(
            footer,
            text=self._pagination.footer_summary_text(),
            bg=_BG_SURFACE,
            fg=_TEXT_MUTED,
            font=("Segoe UI", 8),
            anchor="w",
        )
        summary_lbl.pack(fill="x")

        btn_row = self.tk.Frame(footer, bg=_BG_SURFACE)
        has_actions = False

        if self._pagination.can_load_more():
            has_actions = True
            load_btn = self.tk.Button(
                btn_row,
                text=self._pagination.load_more_button_text(),
                command=self._maybe_load_more,
                bg=_BTN_SECONDARY_BG,
                fg=_PILL_TEXT,
                activebackground=_BTN_SECONDARY_HOVER,
                activeforeground=_TEXT_PRIMARY,
                highlightbackground=_BORDER_DEFAULT,
                highlightthickness=1,
                relief="flat",
                font=("Segoe UI", 8, "bold"),
                padx=10,
                pady=4,
                cursor="hand2",
            )
            load_btn.pack(side="left", padx=(0, 6))
        elif self._pagination.hit_widget_cap():
            has_actions = True
            cap_lbl = self.tk.Label(
                btn_row,
                text=self._pagination.cap_hint_text(),
                bg=_BG_SURFACE,
                fg=_TEXT_MUTED,
                font=("Segoe UI", 8),
                anchor="w",
                justify="left",
                wraplength=self._current_wrap_width(),
            )
            cap_lbl.pack(side="left", fill="x", expand=True)

        wider_text = self._pagination.wider_button_text()
        if wider_text is not None:
            has_actions = True
            wider_btn = self.tk.Button(
                btn_row,
                text=wider_text,
                command=self._on_step_wider,
                bg=_BTN_SECONDARY_BG,
                fg=_PILL_TEXT,
                activebackground=_BTN_SECONDARY_HOVER,
                activeforeground=_TEXT_PRIMARY,
                highlightbackground=_BORDER_DEFAULT,
                highlightthickness=1,
                relief="flat",
                font=("Segoe UI", 8, "bold"),
                padx=10,
                pady=4,
                cursor="hand2",
            )
            wider_btn.pack(side="right")

        if has_actions:
            btn_row.pack(fill="x", pady=(6, 0))

        self._bind_mousewheel_recursive(footer)

    def _render_empty_state(self, query: str) -> None:
        self._clear_cards_ui()
        self._selected_idx = None
        self._active_entry = None
        self._scrubbed_from_idx = None
        self._refresh_context_banner()
        self._render_timeline_strip(None)
        total = self.controller.capture_count()

        if total == 0:
            heading = "No memories captured yet"
            body = (
                "Keep GhostTrace running and stay on any window or webpage for ~2 seconds "
                "to capture your first screen memory."
            )
            status = "No captures indexed yet — keep GhostTrace running and stay on a window for ~2s."
        elif (
            self._pagination.mode == "temporal_targeted"
            and self._pagination.window_minutes is not None
            and self._pagination.temporal_reference is not None
        ):
            win_lbl = format_window_label(self._pagination.window_minutes)
            ref_lbl = self._pagination.temporal_reference.reference_label
            heading = f'No matches within {win_lbl} of "{ref_lbl}"'
            body = (
                f"No captured windows matched inside the {win_lbl} window. "
                "Use Search wider below to expand to 2h or 24h."
            )
            status = f"Showing 0 memories • within {win_lbl}."
        elif query.strip():
            heading = "No strong matches found"
            body = (
                f"No captured windows or text strongly matched '{query.strip()}'. "
                "Try another keyword or clear the app filter."
            )
            status = "No matching memories found."
        else:
            heading = "No memories for this filter"
            body = "Switch back to 'All' or keep browsing to capture new windows."
            status = f"{total} memories indexed."

        empty_card = self.tk.Frame(
            self.cards_frame,
            bg=_BG_SURFACE,
            highlightbackground=_BORDER_DEFAULT,
            highlightthickness=1,
            padx=14,
            pady=16,
        )
        empty_card.pack(fill="x", pady=4)
        self.tk.Label(
            empty_card,
            text=heading,
            bg=_BG_SURFACE,
            fg=_TEXT_PRIMARY,
            font=("Segoe UI", 10, "bold"),
            anchor="w",
        ).pack(fill="x")
        self.tk.Label(
            empty_card,
            text=body,
            bg=_BG_SURFACE,
            fg=_TEXT_MUTED,
            font=("Segoe UI", 9),
            anchor="w",
            justify="left",
            wraplength=self._current_wrap_width(),
        ).pack(fill="x", pady=(6, 0))
        if total > 0 and len(query.strip().split()) >= 2:
            retry_row = self.tk.Frame(empty_card, bg=_BG_SURFACE)
            retry_row.pack(fill="x", pady=(10, 0))
            self.smart_retry_btn = self.tk.Button(
                retry_row,
                text="Smart Retry (Local AI)",
                command=lambda q=query.strip(): self._on_smart_retry_ai(q),
                bg=_BTN_SECONDARY_BG,
                fg=_PILL_TEXT,
                activebackground=_BTN_SECONDARY_HOVER,
                activeforeground=_TEXT_PRIMARY,
                highlightbackground=_BORDER_DEFAULT,
                highlightthickness=1,
                relief="flat",
                font=("Segoe UI", 8, "bold"),
                padx=10,
                pady=4,
                cursor="hand2",
            )
            self.smart_retry_btn.pack(side="left")
        else:
            self.smart_retry_btn = None
        self._bind_mousewheel_recursive(empty_card)

        if self._pagination.mode == "temporal_targeted":
            self._render_footer()

        self.detail_title_lbl.configure(text=heading)
        self.detail_meta_lbl.configure(text=self.controller.scope_label)
        self.detail_topic_lbl.pack_forget()
        self.detail_link_lbl.configure(text="")
        self._inspector_view_mode = "original"
        self.inspector_view_row.pack_forget()
        self._set_detail_text(body)
        self.open_btn.configure(state="disabled")
        self.copy_btn.configure(state="disabled")
        self.summarize_btn.configure(text="Summarize", state="disabled")
        self.reveal_btn.pack_forget()
        self.status_lbl.configure(text=status)
        self.root.after_idle(self._position_paned_sash)

    def _on_smart_retry_ai(self, raw_query: str) -> None:
        self._ai_retry_req_id += 1
        req_id = self._ai_retry_req_id
        btn = getattr(self, "smart_retry_btn", None)
        if btn is not None:
            try:
                btn.configure(text="Refining...", state="disabled")
            except Exception:
                pass
        try:
            self.status_lbl.configure(text="Refining query with local AI...")
        except Exception:
            pass

        def _worker() -> None:
            refined_text = ""
            read_conn = None
            try:
                db_path = resolve_db_path_from_conn(self.controller.searcher.conn)
                if db_path is not None:
                    read_conn = connect_db(db_path)
                    read_conn.execute("PRAGMA query_only = ON;")
                    known_apps, known_domains = get_known_sources(read_conn)
                else:
                    known_apps, known_domains = get_known_sources(self.controller.searcher.conn)
                refined = refine_query_with_local_ai(
                    raw_query,
                    known_apps=known_apps,
                    known_domains=known_domains,
                    config=self.controller.vlm_config,
                )
                refined_text = build_refined_query_string(refined)
            except Exception:
                refined_text = ""
            finally:
                if read_conn is not None:
                    try:
                        read_conn.close()
                    except Exception:
                        pass
            if not self._destroyed:
                try:
                    self.root.after(
                        0,
                        lambda rid=req_id, rtxt=refined_text, orig=raw_query: self._apply_ai_refined_query(
                            rid, rtxt, orig
                        ),
                    )
                except Exception:
                    pass

        threading.Thread(
            target=_worker,
            name="ghosttrace-ai-query-retry",
            daemon=True,
        ).start()

    def _apply_ai_refined_query(self, req_id: int, refined_text: str, original_query: str) -> None:
        if self._destroyed or req_id != self._ai_retry_req_id:
            return
        if not refined_text or refined_text.strip().lower() == original_query.strip().lower():
            btn = getattr(self, "smart_retry_btn", None)
            if btn is not None:
                try:
                    btn.configure(text="Smart Retry (Local AI)", state="normal")
                except Exception:
                    pass
            self.status_lbl.configure(text="Local AI could not refine this query further.")
            return
        self.query_var.set(refined_text)
        self._sync_placeholder()
        self._execute_immediate_search(reset_window=True)

    def _build_card(self, idx: int, entry: SpotlightEntry, card_wrap: int) -> Any:
        card = self.tk.Frame(
            self.cards_frame,
            bg=_BG_CARD,
            highlightbackground=_BORDER_DEFAULT,
            highlightthickness=1,
            padx=12,
            pady=9,
            cursor="hand2",
        )
        card.pack(fill="x", pady=(0, 8))

        # 1. Clean Page / Window Title
        title_lbl = self.tk.Label(
            card,
            text=entry.window_title,
            bg=_BG_CARD,
            fg=_TEXT_PRIMARY,
            font=("Segoe UI", 10, "bold"),
            anchor="w",
            justify="left",
            wraplength=card_wrap,
        )
        title_lbl.pack(fill="x")

        # 2. App Pill + Human Time + Dynamic Relative Offset Pill
        meta_row = self.tk.Frame(card, bg=_BG_CARD)
        meta_row.pack(fill="x", pady=(3, 4))

        app_pill = self.tk.Label(
            meta_row,
            text=entry.friendly_app,
            bg=_PILL_BG,
            fg=_PILL_TEXT,
            highlightbackground=_BORDER_DEFAULT,
            highlightthickness=1,
            font=("Segoe UI", 8, "bold"),
            padx=6,
            pady=1,
        )
        app_pill.pack(side="left")

        time_text = f"  •  {entry.card_time_str}"
        if entry.temporal_anchor is not None:
            time_text += f"  •  {entry.temporal_anchor.offset_pill_label()}"
        elif entry.match_quality == "semantic":
            time_text += "  •  Semantic"
        meta_lbl = self.tk.Label(
            meta_row,
            text=time_text,
            bg=_BG_CARD,
            fg=_LINK_TEXT if entry.temporal_anchor is not None else _TEXT_MUTED,
            font=("Segoe UI", 8),
            anchor="w",
        )
        meta_lbl.pack(side="left")

        # 3. Readable Content Preview (2-3 wrapped lines)
        preview_text = clean_snippet(entry.snippet, max_chars=165)
        preview_lbl = self.tk.Label(
            card,
            text=preview_text,
            bg=_BG_CARD,
            fg=_TEXT_SECONDARY,
            font=("Segoe UI", 9),
            anchor="w",
            justify="left",
            wraplength=card_wrap,
        )
        preview_lbl.pack(fill="x", pady=(0, 5))

        # 4. Clickable Monochrome Source Link Pill
        has_link = entry.jump_action.kind != "none" and bool(entry.jump_action.target)
        link_lbl = self.tk.Label(
            card,
            text=entry.short_link,
            bg=_PILL_BG if has_link else _BG_CARD,
            fg=_LINK_TEXT if has_link else _TEXT_MUTED,
            font=("Segoe UI", 8, "underline") if has_link else ("Segoe UI", 8),
            anchor="w",
            padx=6 if has_link else 0,
            pady=2 if has_link else 0,
            cursor="hand2" if has_link else "arrow",
        )
        link_lbl.pack(anchor="w")

        for widget in (card, title_lbl, meta_row, app_pill, meta_lbl, preview_lbl):
            widget.bind("<Button-1>", lambda _e, i=idx: self._select_index(i))
            widget.bind("<Double-Button-1>", lambda _e, i=idx: self._activate_index(i))

        if has_link:
            link_lbl.bind("<Button-1>", lambda _e, i=idx: self._activate_index(i))
            link_lbl.bind("<Enter>", lambda _e, w=link_lbl: w.configure(fg=_LINK_HOVER))
            link_lbl.bind("<Leave>", lambda _e, w=link_lbl: w.configure(fg=_LINK_TEXT))
        else:
            link_lbl.bind("<Button-1>", lambda _e, i=idx: self._select_index(i))

        self._bind_mousewheel_recursive(card)
        return card

    def _build_occurrence_divider(self, header_text: str) -> None:
        div = self.tk.Frame(self.cards_frame, bg=_BG_ROOT, pady=4)
        div.pack(fill="x", pady=(6, 2))
        self.tk.Label(
            div,
            text=header_text,
            bg=_BG_ROOT,
            fg=_TEXT_MUTED,
            font=("Segoe UI", 8, "bold"),
            anchor="w",
        ).pack(side="left")
        self.tk.Frame(div, bg=_BORDER_DEFAULT, height=1).pack(
            side="left", fill="x", expand=True, padx=(8, 0)
        )
        self._bind_mousewheel_recursive(div)

    def _maybe_render_occurrence_divider(self, entry: SpotlightEntry) -> None:
        if (
            len(self._pagination.occurrences) > 1
            and self._pagination.active_occurrence_id is None
            and entry.temporal_anchor is not None
        ):
            occ_id = entry.temporal_anchor.occurrence_id
            if occ_id != self._last_rendered_occ_id:
                self._build_occurrence_divider(entry.temporal_anchor.section_header_text())
                self._last_rendered_occ_id = occ_id

    def _append_cards_batch(self, new_entries: list[SpotlightEntry], *, start_idx: int) -> None:
        if self._footer_frame is not None:
            try:
                self._footer_frame.destroy()
            except Exception:
                pass
            self._footer_frame = None

        card_wrap = self._current_wrap_width()
        for offset, entry in enumerate(new_entries):
            self._maybe_render_occurrence_divider(entry)
            card = self._build_card(start_idx + offset, entry, card_wrap)
            self._card_frames.append(card)
        self._render_footer()

    def _render_cards(self, query: str) -> None:
        if not self.entries:
            self._render_empty_state(query)
            return

        self._clear_cards_ui()
        card_wrap = self._current_wrap_width()
        for idx, entry in enumerate(self.entries):
            self._maybe_render_occurrence_divider(entry)
            self._card_frames.append(self._build_card(idx, entry, card_wrap))
        self._render_footer()

        self.cards_canvas.yview_moveto(0.0)
        self._select_index(0)
        self.root.after_idle(self._position_paned_sash)

    def _set_card_bg(self, widget: Any, bg: str) -> None:
        # Keep pill badges distinct when recoloring card containers
        try:
            current_bg = widget.cget("bg")
            if current_bg != _PILL_BG:
                widget.configure(bg=bg)
        except Exception:
            pass
        for child in widget.winfo_children():
            self._set_card_bg(child, bg)

    def _select_index(self, idx: int) -> None:
        if not self.entries or idx < 0 or idx >= len(self.entries):
            return
        self._selected_idx = idx
        self._scrubbed_from_idx = None
        self._inspector_view_mode = "original"

        for i, card in enumerate(self._card_frames):
            selected = i == idx
            bg = _BG_CARD_SELECTED if selected else _BG_CARD
            border = _BORDER_ACCENT if selected else _BORDER_DEFAULT
            card.configure(highlightbackground=border, highlightthickness=1)
            self._set_card_bg(card, bg)

        self._scroll_card_into_view(idx)
        self._update_details_panel(self.entries[idx], is_scrubbed=False)

    def _scroll_card_into_view(self, idx: int) -> None:
        if idx < 0 or idx >= len(self._card_frames):
            return
        self.cards_canvas.update_idletasks()
        total_h = self.cards_frame.winfo_height()
        view_h = self.cards_canvas.winfo_height()
        if total_h <= view_h or total_h <= 0:
            return
        card = self._card_frames[idx]
        y_top = card.winfo_y()
        y_bot = y_top + card.winfo_height()
        top_frac, bot_frac = self.cards_canvas.yview()
        vis_top = top_frac * total_h
        vis_bot = bot_frac * total_h
        if y_top < vis_top:
            self.cards_canvas.yview_moveto(max(0.0, y_top / total_h))
        elif y_bot > vis_bot:
            self.cards_canvas.yview_moveto(min(1.0, (y_bot - view_h) / total_h))

    def _set_detail_text(
        self,
        text: str,
        *,
        muted_suffix: str = "",
        query: str = "",
    ) -> None:
        self.detail_text.configure(state="normal")
        self.detail_text.tag_configure("muted", foreground=_TEXT_MUTED)
        self.detail_text.tag_configure(
            "match",
            background="#27272A",
            foreground="#FFFFFF",
            font=("Segoe UI", 9, "bold"),
        )
        self.detail_text.delete("1.0", "end")
        self.detail_text.insert("1.0", text)
        body_end = self.detail_text.index("end-1c")
        if muted_suffix:
            self.detail_text.insert("end", muted_suffix, ("muted",))

        first_match: str | None = None
        cleaned_query = (query or "").strip()
        if cleaned_query:
            spans = find_highlight_spans(
                text,
                cleaned_query,
                dismissed_filters=self._dismissed_filters or None,
            )
            for start_off, end_off in spans:
                start_pos = f"1.0+{start_off}c"
                end_pos = f"1.0+{end_off}c"
                self.detail_text.tag_add("match", start_pos, end_pos)
                if first_match is None:
                    first_match = start_pos

        self.detail_text.configure(state="disabled")
        if first_match is not None:
            self.detail_text.see(first_match)
        else:
            self.detail_text.yview_moveto(0.0)

    def _update_details_panel(self, entry: SpotlightEntry, *, is_scrubbed: bool = False) -> None:
        self._active_entry = entry
        self.detail_title_lbl.configure(text=clamp_inspector_title(entry.window_title))
        self.detail_meta_lbl.configure(
            text=f"{entry.friendly_app} ({entry.app_name})  •  {entry.timestamp_str}"
        )

        topic_line = format_inspector_topic(entry.session_topic_snap, entry.window_title)
        if topic_line:
            self.detail_topic_lbl.configure(text=topic_line)
            if not self.detail_topic_lbl.winfo_manager():
                self.detail_topic_lbl.pack(
                    fill="x",
                    pady=(0, 2),
                    before=self.detail_link_lbl,
                )
        else:
            self.detail_topic_lbl.pack_forget()

        target = entry.jump_action.target or entry.source_uri
        has_link = entry.jump_action.kind != "none" and bool(target)
        if has_link and target:
            desktop_lbl = _format_desktop_jump_label(entry.jump_action, entry.source_uri)
            link_display = desktop_lbl if desktop_lbl is not None else middle_truncate_link(target)
            self.detail_link_lbl.configure(
                text=link_display,
                fg=_LINK_TEXT,
                font=("Segoe UI", 9, "underline"),
                cursor="hand2",
            )
            self.open_btn.configure(state="normal")
            self.copy_btn.configure(state="normal")
            if entry.jump_action.kind == "local_file":
                if not self.reveal_btn.winfo_manager():
                    self.reveal_btn.pack(side="left", padx=(8, 0))
            else:
                self.reveal_btn.pack_forget()
        else:
            self.detail_link_lbl.configure(
                text="No link available",
                fg=_TEXT_MUTED,
                font=("Segoe UI", 9),
                cursor="arrow",
            )
            self.open_btn.configure(state="disabled")
            self.copy_btn.configure(state="disabled")
            self.reveal_btn.pack_forget()

        if (
            self._summarizing_capture_id is not None
            and entry.capture_id != self._summarizing_capture_id
        ):
            self._summarize_req_id += 1
            self._summarizing_capture_id = None

        if self._summarizing_capture_id == entry.capture_id:
            self.summarize_btn.configure(text="Summarizing...", state="disabled")
        else:
            self.summarize_btn.configure(text="Summarize", state="normal")

        has_summary = bool(entry.on_demand_summary and entry.on_demand_summary.strip())
        if not has_summary and self._inspector_view_mode == "summary":
            self._inspector_view_mode = "original"
        self._sync_inspector_view_toggle(has_summary)

        sections: list[str] = []
        price_line = format_product_meta_line(entry.product_meta)
        if price_line:
            sections.append(price_line)

        if has_summary and self._inspector_view_mode == "summary":
            sections.append(f"── AI Summary ──\n{entry.on_demand_summary}")
            if entry.neighbor_hint:
                sections.append(f"── Temporal Context ──\n{entry.neighbor_hint}")
            body = "\n\n".join(sections)
            muted_suffix = ""
        else:
            base_body = entry.full_text or entry.snippet
            if (
                entry.visual_summary
                and entry.visual_summary.strip()
                and entry.visual_summary.strip() not in base_body
            ):
                v_label = (
                    f"── Visual Summary ({entry.screen_type}) ──"
                    if entry.screen_type
                    else "── Visual Summary ──"
                )
                v_block = f"{v_label}\n{entry.visual_summary}"
                if entry.key_entities:
                    v_block += f"\nEntities: {', '.join(entry.key_entities)}"
                sections.append(v_block)
            if base_body:
                sections.append(base_body)
            if entry.neighbor_hint:
                sections.append(f"── Temporal Context ──\n{entry.neighbor_hint}")
            body = "\n\n".join(sections)

            muted_suffix = ""
            if entry.open_tabs:
                tabs_bullets = "\n".join(f"• {tab}" for tab in entry.open_tabs)
                muted_suffix = f"\n\n--- Open Tabs (Context) ---\n{tabs_bullets}"

        query_hl = "" if is_scrubbed else self.query_var.get()
        self._set_detail_text(body, muted_suffix=muted_suffix, query=query_hl)
        self._render_timeline_strip(entry.capture_id)
        scrub_prefix = "Timeline Scrub  •  " if is_scrubbed else ""
        self.status_lbl.configure(
            text=(
                f"{scrub_prefix}{len(self.entries)} memory item(s)  •  "
                f"{entry.jump_action.display_hint}  •  Alt+←/→: Timeline  •  F11: View"
            )
        )

    def _sync_inspector_view_toggle(self, has_summary: bool) -> None:
        if not has_summary:
            self.inspector_view_row.pack_forget()
            return
        if not self.inspector_view_row.winfo_manager():
            self.inspector_view_row.pack(fill="x", pady=(0, 6))
        if self._inspector_view_mode == "summary":
            self.view_original_btn.configure(
                bg=_PILL_BG,
                fg=_TEXT_SECONDARY,
                activebackground=_BTN_SECONDARY_HOVER,
                activeforeground=_TEXT_PRIMARY,
                font=("Segoe UI", 8),
            )
            self.view_summary_btn.configure(
                bg=_PILL_ACTIVE_BG,
                fg=_PILL_ACTIVE_FG,
                activebackground=_BTN_PRIMARY_HOVER,
                activeforeground=_PILL_ACTIVE_FG,
                font=("Segoe UI", 8, "bold"),
            )
            self.summary_ready_lbl.pack_forget()
        else:
            self.view_original_btn.configure(
                bg=_PILL_ACTIVE_BG,
                fg=_PILL_ACTIVE_FG,
                activebackground=_BTN_PRIMARY_HOVER,
                activeforeground=_PILL_ACTIVE_FG,
                font=("Segoe UI", 8, "bold"),
            )
            self.view_summary_btn.configure(
                bg=_PILL_BG,
                fg=_TEXT_SECONDARY,
                activebackground=_BTN_SECONDARY_HOVER,
                activeforeground=_TEXT_PRIMARY,
                font=("Segoe UI", 8),
            )
            if not self.summary_ready_lbl.winfo_manager():
                self.summary_ready_lbl.pack(side="left", padx=(8, 0))

    def _set_inspector_view(self, mode: Literal["original", "summary"]) -> None:
        entry = self._active_entry
        if entry is None:
            return
        if mode == "summary" and not (entry.on_demand_summary and entry.on_demand_summary.strip()):
            return
        if self._inspector_view_mode == mode:
            return
        self._inspector_view_mode = mode
        self._update_details_panel(entry, is_scrubbed=(self._scrubbed_from_idx is not None))

    def _on_summarize_shift_press(self, _event: Any = None) -> None:
        self._force_next_summarize = True

    def _on_summarize(self, *, force_refresh: bool = False) -> None:
        force = force_refresh or self._force_next_summarize
        self._force_next_summarize = False

        entry = self._current_action_entry()
        if entry is None:
            return
        capture_id = entry.capture_id

        if not force:
            cached = self.controller.get_cached_summary(capture_id)
            if cached:
                entry.on_demand_summary = cached
                self._inspector_view_mode = "summary"
                self._update_details_panel(
                    entry, is_scrubbed=(self._scrubbed_from_idx is not None)
                )
                self.status_lbl.configure(
                    text="Loaded cached summary (Shift+Click Summarize to regenerate)."
                )
                return

        if self._summarizing_capture_id == capture_id:
            return

        snapshot_text, neighbor_ctx = self.controller.build_summary_context(capture_id)
        if not snapshot_text.strip():
            self.status_lbl.configure(text="No preserved text available to summarize.")
            return

        model_label = self.controller.vlm_config.resolved_summary_model
        self._summarize_req_id += 1
        req_id = self._summarize_req_id
        self._summarizing_capture_id = capture_id
        self.summarize_btn.configure(text="Summarizing...", state="disabled")
        self.status_lbl.configure(text=f"Summarizing memory locally with {model_label}...")

        def _worker() -> None:
            summary_out = ""
            err_msg: str | None = None
            try:
                summary_out = self.controller.run_summarizer(snapshot_text, neighbor_ctx)
                if not summary_out:
                    err_msg = f"Summary unavailable — check local Ollama ({model_label})."
            except Exception as exc:
                err_msg = f"Summary failed: {exc}"
            if self._destroyed or req_id != self._summarize_req_id:
                return
            try:
                self.root.after(
                    0,
                    lambda cid=capture_id, rid=req_id, s=summary_out, e=err_msg: self._on_summary_ready(
                        cid, rid, s, e
                    ),
                )
            except Exception:
                pass

        threading.Thread(
            target=_worker,
            name="ghosttrace-ui-summarize",
            daemon=True,
        ).start()

    def _on_summary_ready(
        self,
        capture_id: str,
        req_id: int,
        summary: str,
        err_msg: str | None = None,
    ) -> None:
        if self._destroyed or req_id != self._summarize_req_id:
            return
        if self._summarizing_capture_id == capture_id:
            self._summarizing_capture_id = None

        if summary:
            self.controller.cache_on_demand_summary(capture_id, summary)
            for item in self.entries:
                if item.capture_id == capture_id:
                    item.on_demand_summary = summary
            for item in self._pagination.ranked_cache:
                if item.capture_id == capture_id:
                    item.on_demand_summary = summary
            if self._active_entry is not None and self._active_entry.capture_id == capture_id:
                self._active_entry.on_demand_summary = summary
                self._inspector_view_mode = "summary"
                self._update_details_panel(
                    self._active_entry,
                    is_scrubbed=(self._scrubbed_from_idx is not None),
                )
            else:
                self.summarize_btn.configure(
                    text="Summarize",
                    state="normal" if self._active_entry is not None else "disabled",
                )
            self.status_lbl.configure(text="Summary cached locally.")
        else:
            self.summarize_btn.configure(
                text="Summarize",
                state="normal" if self._active_entry is not None else "disabled",
            )
            self.status_lbl.configure(
                text=err_msg or "Summary unavailable — check local Ollama & SmolVLM2."
            )

    def _current_action_entry(self) -> SpotlightEntry | None:
        if self._active_entry is not None:
            return self._active_entry
        if self._selected_idx is not None and 0 <= self._selected_idx < len(self.entries):
            return self.entries[self._selected_idx]
        return None

    def _copy_selected_link(self) -> None:
        entry = self._current_action_entry()
        if entry is None:
            return
        target = entry.jump_action.target or entry.source_uri
        if not target:
            return
        try:
            self.root.clipboard_clear()
            self.root.clipboard_append(target)
            self.root.update_idletasks()
            self.status_lbl.configure(text="Copied link to clipboard!")
        except Exception:
            pass

    def _reveal_selected_file(self) -> None:
        entry = self._current_action_entry()
        if entry is None or entry.jump_action.kind != "local_file":
            return
        target = entry.source_uri or entry.jump_action.target
        if reveal_in_explorer(target, app_name=entry.app_name):
            self.status_lbl.configure(text="Opened containing folder in Explorer.")

    def _on_move_down(self, _event: Any = None) -> str:
        if not self.entries:
            return "break"
        next_idx = 0 if self._selected_idx is None else min(len(self.entries) - 1, self._selected_idx + 1)
        self._select_index(next_idx)
        self._results_confirmed_for_query = True
        if next_idx >= len(self.entries) - 2:
            self._maybe_load_more()
        return "break"

    def _on_move_up(self, _event: Any = None) -> str:
        if not self.entries:
            return "break"
        prev_idx = 0 if self._selected_idx is None else max(0, self._selected_idx - 1)
        self._select_index(prev_idx)
        self._results_confirmed_for_query = True
        return "break"

    def _on_return_key(self, _event: Any = None) -> str:
        if not self._results_confirmed_for_query:
            if self._search_after_id is not None:
                try:
                    self.root.after_cancel(self._search_after_id)
                except Exception:
                    pass
                self._search_after_id = None
            if self._rendered_search_gen != self._search_gen or self._search_gen == 0:
                self._execute_immediate_search(reset_window=True)
            elif self.entries and self._selected_idx is None:
                self._select_index(0)
            self._results_confirmed_for_query = True
            if self.entries:
                self.status_lbl.configure(
                    text="Results ready — press Enter again to open selected source."
                )
            return "break"
        return self._on_activate()

    def _activate_index(self, idx: int) -> None:
        if 0 <= idx < len(self.entries):
            self._select_index(idx)
            self.controller.activate(self.entries[idx])
            self.hide()

    def _on_activate(self, _event: Any = None) -> str:
        entry = self._current_action_entry()
        if entry is not None:
            self.controller.activate(entry)
            self.hide()
        return "break"

    def request_stop(self) -> None:
        """Request clean exit from the tkinter mainloop."""
        self._stop_requested = True
        try:
            self.root.after_idle(self.root.quit)
        except Exception:
            pass

    def _heartbeat(self) -> None:
        """Periodic 150ms heartbeat so Python signal handlers (Ctrl+C) wake mainloop."""
        if self._stop_requested:
            try:
                self.root.quit()
            except Exception:
                pass
            return
        self._heartbeat_id = self.root.after(150, self._heartbeat)

    def run(self) -> None:
        is_main = threading.current_thread() is threading.main_thread()
        prev_sigint = signal.getsignal(signal.SIGINT) if is_main else None

        def _handle_sigint(_signum: int, _frame: Any) -> None:
            self.request_stop()

        if is_main:
            signal.signal(signal.SIGINT, _handle_sigint)

        self._stop_requested = False
        self._heartbeat_id = self.root.after(150, self._heartbeat)
        try:
            self.root.mainloop()
        finally:
            if self._heartbeat_id is not None:
                try:
                    self.root.after_cancel(self._heartbeat_id)
                except Exception:
                    pass
                self._heartbeat_id = None
            if self._search_after_id is not None:
                try:
                    self.root.after_cancel(self._search_after_id)
                except Exception:
                    pass
                self._search_after_id = None
            if is_main and prev_sigint is not None:
                signal.signal(signal.SIGINT, prev_sigint)
            self.shutdown()

    def shutdown(self) -> None:
        self._destroyed = True
        self._summarize_req_id += 1
        self._summarizing_capture_id = None
        self._search_gen += 1
        if self._search_after_id is not None:
            try:
                self.root.after_cancel(self._search_after_id)
            except Exception:
                pass
            self._search_after_id = None
        if self._heartbeat_id is not None:
            try:
                self.root.after_cancel(self._heartbeat_id)
            except Exception:
                pass
            self._heartbeat_id = None
        with self._search_cv:
            self._pending_search = None
            self._search_cv.notify_all()
        if self._search_thread.is_alive() and threading.current_thread() is not self._search_thread:
            self._search_thread.join(timeout=1.5)
        if self.ui_active_event is not None:
            self.ui_active_event.clear()
        if self.hotkey_listener is not None:
            self.hotkey_listener.stop()
        if self.on_close is not None:
            self.on_close()
        try:
            self.root.destroy()
        except Exception:
            pass
