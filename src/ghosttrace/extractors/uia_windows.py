"""Tier 1 (OS-First) Windows UI Automation and source URI/locator extraction."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Protocol
from urllib.parse import parse_qs, urlparse

from pydantic import BaseModel

_YOUTUBE_HOST_RE = re.compile(r"(?:^|\.)(?:youtube\.com|youtu\.be)$", re.IGNORECASE)
_TIME_TOKEN_RE = re.compile(r"^(?:(\d+)h)?(?:(\d+)m)?(\d+)s?$", re.IGNORECASE)
_URL_IN_TEXT_RE = re.compile(r"https?://[^\s<>\"']+", re.IGNORECASE)
_WIN_PATH_RE = re.compile(r"([A-Za-z]:\\[^\r\n:*?\"<>|]+\.[A-Za-z0-9]{1,8})")
_SLIDE_RE = re.compile(r"\bslide\s+(\d+)(?:\s+of\s+\d+)?\b", re.IGNORECASE)
_PAGE_RE = re.compile(
    r"(?:\bpage\s+(\d+)(?:\s*(?:of|/)\s*\d+)?\b|#page=(\d+)|\b(\d+)\s*/\s*\d+\b)",
    re.IGNORECASE,
)


class UIAContext(BaseModel):
    """Structured foreground window state captured via OS APIs."""

    app_name: str
    window_title: str
    source_uri: str | None = None
    source_locator: str | None = None
    ui_text: str = ""
    is_fullscreen: bool = False
    window_bounds: tuple[int, int, int, int] | None = None
    screen_size: tuple[int, int] | None = None


class UIAProvider(Protocol):
    """Protocol for inspecting foreground OS window metadata and UI text."""

    def inspect_foreground(self) -> UIAContext: ...


def _parse_seconds_token(raw: str) -> int | None:
    match = _TIME_TOKEN_RE.match(raw.strip())
    if not match:
        return None
    hours = int(match.group(1) or 0)
    minutes = int(match.group(2) or 0)
    seconds = int(match.group(3) or 0)
    total = hours * 3600 + minutes * 60 + seconds
    return total if total >= 0 else None


def extract_youtube_timestamp_locator(url: str) -> str | None:
    """Extract ``t=<seconds>s`` from YouTube watch/short URLs if present."""
    parsed = urlparse(url.strip())
    host = (parsed.hostname or "").lower()
    if not _YOUTUBE_HOST_RE.search(host):
        return None

    qs = parse_qs(parsed.query)
    for key in ("t", "start", "time_continue"):
        if key in qs and qs[key]:
            secs = _parse_seconds_token(qs[key][0])
            if secs is not None:
                return f"t={secs}s"

    if parsed.fragment:
        frag_qs = parse_qs(parsed.fragment)
        if "t" in frag_qs and frag_qs["t"]:
            secs = _parse_seconds_token(frag_qs["t"][0])
            if secs is not None:
                return f"t={secs}s"
    return None


def _path_to_file_uri(raw_path: str) -> str:
    cleaned = raw_path.strip().strip('"').strip("'")
    if cleaned.lower().startswith("file://"):
        return cleaned
    if re.match(r"^[A-Za-z]:\\", cleaned):
        normalized = cleaned.replace("\\", "/")
        return f"file:///{normalized}"
    return Path(cleaned).as_uri()


def normalize_source_metadata(
    window_title: str,
    raw_uri: str | None = None,
    ui_text: str = "",
) -> tuple[str | None, str | None]:
    """Derive normalized ``(source_uri, source_locator)`` from URI, title, and UI text."""
    source_uri = raw_uri.strip() if raw_uri and raw_uri.strip() else None
    combined = f"{window_title}\n{ui_text}"

    if source_uri is None:
        url_match = _URL_IN_TEXT_RE.search(combined)
        if url_match:
            source_uri = url_match.group(0)
        else:
            path_match = _WIN_PATH_RE.search(combined)
            if path_match:
                source_uri = _path_to_file_uri(path_match.group(1))
    elif re.match(r"^[A-Za-z]:\\", source_uri):
        source_uri = _path_to_file_uri(source_uri)

    locator: str | None = None
    if source_uri:
        yt_loc = extract_youtube_timestamp_locator(source_uri)
        if yt_loc:
            locator = yt_loc

    if locator is None:
        slide_match = _SLIDE_RE.search(combined)
        if slide_match:
            locator = f"slide={slide_match.group(1)}"

    if locator is None:
        page_target = f"{source_uri or ''}\n{combined}"
        page_match = _PAGE_RE.search(page_target)
        if page_match:
            page_num = page_match.group(1) or page_match.group(2) or page_match.group(3)
            if page_num:
                locator = f"page={page_num}"

    return source_uri, locator


class WindowsUIAProvider:
    """Windows UI Automation extractor with safe fallback when unavailable."""

    def __init__(self, max_controls: int = 80) -> None:
        self.max_controls = max_controls

    def inspect_foreground(self) -> UIAContext:
        try:
            import uiautomation as auto  # type: ignore[import-not-found]
        except Exception:
            return UIAContext(app_name="unknown", window_title="", ui_text="")

        try:
            win = auto.GetForegroundControl()
            if win is None:
                return UIAContext(app_name="unknown", window_title="", ui_text="")

            window_title = win.Name or ""
            app_name = self._resolve_process_name(win.ProcessId)
            rect = win.BoundingRectangle
            bounds = (
                (int(rect.left), int(rect.top), int(rect.right), int(rect.bottom))
                if rect is not None
                else None
            )

            texts: list[str] = []
            raw_uri: str | None = None
            visited = 0
            for ctrl, _depth in auto.WalkTree(
                win,
                getChildren=lambda c: c.GetChildren(),
                includeTop=False,
                maxDepth=6,
            ):
                visited += 1
                if visited > self.max_controls:
                    break
                name = (getattr(ctrl, "Name", "") or "").strip()
                if name and len(name) > 1:
                    texts.append(name)
                if raw_uri is None and getattr(ctrl, "ControlTypeName", "") == "EditControl":
                    try:
                        val = ctrl.GetValuePattern().Value
                        if val and ("." in val or "://" in val):
                            raw_uri = val
                    except Exception:
                        pass

            ui_text = "\n".join(dict.fromkeys(texts))
            source_uri, source_locator = normalize_source_metadata(
                window_title, raw_uri=raw_uri, ui_text=ui_text
            )
            return UIAContext(
                app_name=app_name,
                window_title=window_title,
                source_uri=source_uri,
                source_locator=source_locator,
                ui_text=ui_text,
                window_bounds=bounds,
            )
        except Exception:
            return UIAContext(app_name="unknown", window_title="", ui_text="")

    @staticmethod
    def _resolve_process_name(pid: int | None) -> str:
        if not pid:
            return "unknown"
        try:
            import psutil

            return psutil.Process(pid).name()
        except Exception:
            return "unknown"
