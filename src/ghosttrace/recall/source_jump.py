"""One-click source jump resolution and OS launcher execution."""

from __future__ import annotations

import os
import re
import webbrowser
from pathlib import Path
from typing import Callable, Literal
from urllib.parse import parse_qsl, unquote, urlencode, urlparse, urlunparse

from pydantic import BaseModel

JumpKind = Literal["web_url", "local_file", "none"]

_YOUTUBE_HOST_RE = re.compile(r"(?:^|\.)(?:youtube\.com|youtu\.be)$", re.IGNORECASE)
_TIME_LOCATOR_RE = re.compile(r"\bt=(\d+)s?\b", re.IGNORECASE)
_SLIDE_LOCATOR_RE = re.compile(r"\bslide=(\d+)\b", re.IGNORECASE)
_PAGE_LOCATOR_RE = re.compile(r"\bpage=(\d+)\b", re.IGNORECASE)
_WIN_DRIVE_URI_PATH_RE = re.compile(r"^/([A-Za-z]:/.*)$")


class JumpAction(BaseModel):
    """Resolved target and UI hint for jumping back to a memory's origin."""

    kind: JumpKind
    target: str | None = None
    display_hint: str
    locator: str | None = None


def _file_uri_to_os_path(uri: str) -> str:
    """Convert a ``file://`` URI or raw filesystem path to a normalized OS path."""
    cleaned = uri.strip()
    if cleaned.lower().startswith("file://"):
        parsed = urlparse(cleaned)
        raw_path = unquote(parsed.path or "")
        if parsed.netloc and parsed.netloc.lower() != "localhost":
            # UNC network path: file://server/share/path -> \\server\share\path
            raw_path = f"//{parsed.netloc}{raw_path}"
        else:
            win_match = _WIN_DRIVE_URI_PATH_RE.match(raw_path)
            if win_match:
                raw_path = win_match.group(1)
        return os.path.normpath(raw_path)
    return os.path.normpath(cleaned)


def _format_locator_label(source_locator: str | None) -> str:
    if not source_locator:
        return ""
    slide_m = _SLIDE_LOCATOR_RE.search(source_locator)
    if slide_m:
        return f"Slide {slide_m.group(1)}"
    page_m = _PAGE_LOCATOR_RE.search(source_locator)
    if page_m:
        return f"Page {page_m.group(1)}"
    time_m = _TIME_LOCATOR_RE.search(source_locator)
    if time_m:
        return f"t={time_m.group(1)}s"
    return source_locator.strip()


def resolve_jump_target(
    source_uri: str | None,
    source_locator: str | None = None,
) -> JumpAction:
    """Resolve a stored ``source_uri`` and ``source_locator`` into an actionable ``JumpAction``."""
    if not source_uri or not source_uri.strip():
        return JumpAction(
            kind="none",
            target=None,
            display_hint="No source URI available",
            locator=source_locator,
        )

    uri = source_uri.strip()
    locator_label = _format_locator_label(source_locator)

    # Local file:// URI or filesystem path (Windows drive path or POSIX absolute path)
    if (
        uri.lower().startswith("file://")
        or re.match(r"^[A-Za-z]:[\\/]", uri)
        or uri.startswith(("\\\\", "/"))
    ):
        os_path = _file_uri_to_os_path(uri)
        hint = f"Open {os_path}"
        if locator_label:
            hint = f"{hint} ({locator_label})"
        return JumpAction(
            kind="local_file",
            target=os_path,
            display_hint=hint,
            locator=source_locator,
        )

    parsed = urlparse(uri)
    if parsed.scheme.lower() in {"http", "https"}:
        host = (parsed.hostname or "").lower()
        final_url = uri

        if source_locator and _YOUTUBE_HOST_RE.search(host):
            time_m = _TIME_LOCATOR_RE.search(source_locator)
            if time_m:
                t_val = f"{time_m.group(1)}s"
                pairs = [
                    (k, v)
                    for k, v in parse_qsl(parsed.query, keep_blank_values=True)
                    if k.lower() != "t"
                ]
                pairs.append(("t", t_val))
                final_url = urlunparse(parsed._replace(query=urlencode(pairs)))
        elif source_locator and parsed.path.lower().endswith(".pdf") and not parsed.fragment:
            page_m = _PAGE_LOCATOR_RE.search(source_locator)
            if page_m:
                final_url = urlunparse(parsed._replace(fragment=f"page={page_m.group(1)}"))

        hint = f"Open {final_url}"
        if locator_label and locator_label not in final_url:
            hint = f"{hint} ({locator_label})"
        return JumpAction(
            kind="web_url",
            target=final_url,
            display_hint=hint,
            locator=source_locator,
        )

    # Other custom URI schemes (e.g. vscode://)
    hint = f"Open {uri}"
    if locator_label:
        hint = f"{hint} ({locator_label})"
    return JumpAction(
        kind="web_url",
        target=uri,
        display_hint=hint,
        locator=source_locator,
    )


def _default_file_opener(path: str) -> None:
    if hasattr(os, "startfile"):
        os.startfile(path)  # type: ignore[attr-defined]
    else:
        webbrowser.open(Path(path).resolve().as_uri())


def execute_jump(
    action: JumpAction,
    *,
    url_opener: Callable[[str], object] | None = None,
    file_opener: Callable[[str], object] | None = None,
) -> bool:
    """Execute a resolved ``JumpAction`` using OS/browser launchers.

    Returns ``False`` cleanly when ``action.kind == "none"`` or launching fails.
    """
    if action.kind == "none" or not action.target:
        return False

    try:
        if action.kind == "web_url":
            opener = url_opener if url_opener is not None else webbrowser.open
            result = opener(action.target)
            return result is not False

        if action.kind == "local_file":
            opener = file_opener if file_opener is not None else _default_file_opener
            result = opener(action.target)
            return result is not False
    except Exception:
        return False

    return False
