"""Tier 1 (OS-First) Windows UI Automation and source URI/locator extraction."""

from __future__ import annotations

import ctypes
import re
import sys
from pathlib import Path
from typing import Protocol
from urllib.parse import parse_qs, urlparse

from pydantic import BaseModel, Field

from ghosttrace.extractors.source_resolver import SourceResolver, extract_source_locator

_YOUTUBE_HOST_RE = re.compile(r"(?:^|\.)(?:youtube\.com|youtu\.be)$", re.IGNORECASE)
_TIME_TOKEN_RE = re.compile(r"^(?:(\d+)h)?(?:(\d+)m)?(\d+)s?$", re.IGNORECASE)
_URL_IN_TEXT_RE = re.compile(r"https?://[^\s<>\"']+", re.IGNORECASE)
_WIN_PATH_RE = re.compile(r"([A-Za-z]:[\\/][^\r\n:*?\"<>|]+\.[A-Za-z0-9]{1,8})")
_SLIDE_RE = re.compile(r"\bslide\s+(\d+)(?:\s+of\s+\d+)?\b", re.IGNORECASE)
_PAGE_RE = re.compile(
    r"(?:\bpage\s+(\d+)(?:\s*(?:of|/)\s*\d+)?\b|#page=(\d+)|\b(\d+)\s*/\s*\d+\b)",
    re.IGNORECASE,
)
_DOMAIN_PATH_RE = re.compile(
    r"^(?:localhost(?::\d+)?|[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+(?::\d+)?)(?:[/?#][^\s]*)?$",
    re.IGNORECASE,
)
_DOMAIN_IN_TEXT_RE = re.compile(
    r"(?:file:///[^\s<>\"']+|https?://[^\s<>\"']+|\b(?:[A-Za-z0-9-]+\.)+(?:com|org|net|io|dev|ai|in|co|edu|gov|app|xyz|me|info|uk|de|jp|gg|tv)(?:/[^\s<>\"']*)?)",
    re.IGNORECASE,
)
_IGNORED_BROWSER_SCHEMES = (
    "chrome://",
    "edge://",
    "brave://",
    "opera://",
    "about:",
    "devtools://",
    "chrome-extension://",
    "extension://",
)
_BROWSER_APPS = frozenset({"chrome.exe", "msedge.exe", "brave.exe", "firefox.exe", "opera.exe"})
_ADDRESS_BAR_NAMES = (
    "Address and search bar",
    "Search or enter web address",
    "Search with Google or enter address",
    "Address field",
)
_TASKBAR_NOISE_RE = re.compile(
    r"\b(?:ENG|US|UK|HIN)\s+(?:IN|US|UK)\s+\d{1,2}:\d{2}\s*(?:AM|PM)\s+\d{1,2}/\d{1,2}/\d{2,4}\b"
    r"|\b\d{1,2}:\d{2}\s*(?:AM|PM)\s+\d{1,2}/\d{1,2}/\d{2,4}\b",
    re.IGNORECASE,
)
_STICKY_NAVBAR_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"(?i)\bMEN\s+WOMEN\s+KIDS(?:\s+HOME)?(?:\s+BEAUTY)?(?:\s+GENZ)?(?:\s+NEW)?(?:\s+STUDIO)?\b"
    ),
    re.compile(r"(?i)(?:\bQ\s+)?Search\s+for\s+products,\s*brands\s+and\s+more\b"),
    re.compile(r"(?i)\bProfile\s+Wishlist\s+Bag\b"),
    re.compile(r"(?i)\bDelivering\s+to\s+[^\n|]{2,40}\s+Update\s+location\b"),
    re.compile(r"(?i)\bAll\s+Fresh\s+MX\s+Player\s+Sell\s+Bestsellers\s+Today'?s\s+Deals\b"),
    re.compile(r"(?i)\bReturns\s*&\s*Orders\b"),
    re.compile(r"(?i)\bBecome\s+a\s+Seller\s+More\s+Cart\b"),
)
_OCR_ICON_ARTIFACT_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bI-IOPI\b"),
    re.compile(r"(?<!\S)v'/(?!\S)"),
    re.compile(r"(?<!\S)00\.(?!\S)"),
    re.compile(r"(?i)\bENG\s*[x×]\b"),
)
_STANDALONE_NAV_AND_ICON_NOISE = frozenset(
    {
        "men",
        "women",
        "kids",
        "home",
        "beauty",
        "genz",
        "new",
        "studio",
        "profile",
        "wishlist",
        "bag",
        "search for products, brands and more",
        "q search for products, brands and more",
        "i-iopi",
        "v'/",
        "00.",
        "eng x",
    }
)
_BROWSER_CHROME_NOISE = frozenset(
    {
        "new tab",
        "close",
        "minimize",
        "maximize",
        "restore",
        "reload",
        "refresh",
        "back",
        "forward",
        "extensions",
        "search tabs",
        "tab search",
        "side panel",
        "bookmark this tab",
        "customize and control google chrome",
        "settings and more",
        "address and search bar",
        "search or enter web address",
        "search with google or enter address",
        "address field",
        "chrome",
        "microsoft edge",
        "x",
    }
)


class UIAContext(BaseModel):
    """Structured foreground window state captured via OS APIs."""

    app_name: str
    window_title: str
    source_uri: str | None = None
    source_locator: str | None = None
    url_layer: str = "none"
    resolver_layer: str = "none"
    ui_text: str = ""
    open_tabs: list[str] = Field(default_factory=list)
    is_fullscreen: bool = False
    window_bounds: tuple[int, int, int, int] | None = None
    document_bounds: tuple[int, int, int, int] | None = None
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
    if re.match(r"^[A-Za-z]:[\\/]", cleaned):
        normalized = cleaned.replace("\\", "/")
        return f"file:///{normalized}"
    return Path(cleaned).as_uri()


def normalize_browser_url(raw_url: str | None) -> str | None:
    """Normalize a browser address-bar string into a valid URL, ignoring internal pages."""
    if not raw_url:
        return None
    cleaned = raw_url.strip()
    if not cleaned:
        return None
    lower = cleaned.lower()
    if lower.startswith(_IGNORED_BROWSER_SCHEMES):
        return None
    if re.match(r"^[A-Za-z]:[\\/]", cleaned):
        return _path_to_file_uri(cleaned)
    if lower.startswith(("http://", "https://", "file://")):
        return cleaned
    if _DOMAIN_PATH_RE.match(cleaned):
        return f"https://{cleaned}"
    return None


def _looks_like_url_or_domain(val: str) -> bool:
    cleaned = val.strip()
    if not cleaned or " " in cleaned:
        return False
    lower = cleaned.lower()
    if lower.startswith(_IGNORED_BROWSER_SCHEMES):
        return False
    if lower.startswith(("http://", "https://", "file://", "localhost")):
        return True
    if re.match(r"^[A-Za-z]:[\\/]", cleaned):
        return True
    return bool(_DOMAIN_PATH_RE.match(cleaned))


_PRODUCT_ID_RE = re.compile(r"(?<![₹$#\d])\b(\d{5,})\b")
_CURRENCY_PREFIX_ID_RE = re.compile(r"(?i)(?:₹|Rs\.?|INR|MRP|\$|#)\s*(\d{5,})\b")
_URL_PRODUCT_ID_RE = re.compile(r"(?:^|[/=?&_-])(\d{5,})(?=$|[/&?#_-])")


def _extract_title_product_ids(window_title: str | None) -> set[str]:
    if not window_title or not window_title.strip():
        return set()
    currency_nums = set(_CURRENCY_PREFIX_ID_RE.findall(window_title))
    return {m for m in _PRODUCT_ID_RE.findall(window_title) if m not in currency_nums}


def _extract_url_product_ids(url: str | None) -> set[str]:
    if not url or not url.strip():
        return set()
    raw = url.strip()
    parsed = urlparse(raw if "://" in raw else f"https://{raw}")
    target = f"{parsed.path}?{parsed.query}" if parsed.query else parsed.path
    return set(_URL_PRODUCT_ID_RE.findall(target))


def has_url_title_product_id_conflict(
    url: str | None,
    window_title: str | None,
    *,
    strict_layer3: bool = False,
) -> bool:
    """Return True when ``window_title`` contains numeric product ID(s) conflicting with ``url``."""
    if not url or not window_title:
        return False
    title_ids = _extract_title_product_ids(window_title)
    if not title_ids:
        return False
    url_ids = _extract_url_product_ids(url)
    if url_ids:
        return not bool(title_ids & url_ids)
    return strict_layer3


def extract_url_from_text_fallback(
    text: str,
    *,
    window_title: str | None = None,
) -> str | None:
    """Layer 3 URL fallback: extract first valid non-internal URL or domain/path from text."""
    if not text:
        return None
    for match in _DOMAIN_IN_TEXT_RE.finditer(text):
        candidate = match.group(0).rstrip(".,;:!?)\"'")
        normalized = normalize_browser_url(candidate)
        if normalized is not None:
            if has_url_title_product_id_conflict(normalized, window_title, strict_layer3=True):
                continue
            return normalized
    return None


_NOISY_ICON_RE = re.compile(r"^[+\-]?\d{1,2}$|^[^\w\s]{1,4}$")
_TAB_STATUS_SUFFIX_RE = re.compile(
    r"\s*[-–—]\s*(?:Google Chrome|Microsoft Edge|Brave|Mozilla Firefox|Opera|Audio playing|Memory usage.*)$",
    re.IGNORECASE,
)


def _is_body_noise_line(line: str) -> bool:
    stripped = line.strip()
    if len(stripped) <= 2:
        return True
    if _NOISY_ICON_RE.match(stripped):
        return True
    return False


def _clean_tab_title(raw_title: str) -> str:
    cleaned = " ".join((raw_title or "").split()).strip()
    if not cleaned:
        return ""
    cleaned = _TAB_STATUS_SUFFIX_RE.sub("", cleaned).strip()
    if cleaned.lower() in {"new tab", "close", "close tab", "search tabs", "x"}:
        return ""
    return cleaned


_VSCODE_MENU_NOISE = frozenset(
    {
        "file",
        "edit",
        "selection",
        "view",
        "go",
        "run",
        "terminal",
        "help",
        "file edit selection view go run terminal help",
        "open editors",
        "outline",
        "timeline",
    }
)
_IDE_APPS = frozenset({"code.exe", "cursor.exe", "vscodium.exe"})


def _clean_line_noise(raw: str) -> str:
    """Strip taskbar timestamps, sticky shopping navbar blocks, and OCR icon artifacts."""
    line = _TASKBAR_NOISE_RE.sub("", raw)
    for pat in _STICKY_NAVBAR_PATTERNS:
        line = pat.sub(" ", line)
    for pat in _OCR_ICON_ARTIFACT_PATTERNS:
        line = pat.sub(" ", line)
    return " ".join(line.split()).strip()


def strip_sticky_navbar_and_ocr_noise(text: str, *, max_chars: int = 5500) -> str:
    """Sanitize raw OCR/UIA text by dropping sticky shopping headers and icon artifacts."""
    if not text or not text.strip():
        return ""
    cleaned_lines: list[str] = []
    seen: set[str] = set()
    total_chars = 0
    for raw in text.splitlines():
        line = _clean_line_noise(raw)
        if not line or _is_body_noise_line(line):
            continue
        lower = line.lower()
        if lower in _STANDALONE_NAV_AND_ICON_NOISE:
            continue
        if lower in seen:
            continue
        if total_chars + len(line) + 1 > max_chars:
            break
        seen.add(lower)
        cleaned_lines.append(line)
        total_chars += len(line) + 1
    return "\n".join(cleaned_lines)


def clean_ui_text_lines(
    lines: list[str],
    *,
    is_browser: bool = False,
    is_ide: bool = False,
    window_title: str = "",
    max_chars: int = 5500,
) -> str:
    """Deduplicate UI lines and strip noisy Windows taskbar, browser, or IDE menu-bar clutter."""
    clean_title = re.sub(
        r"\s*[-–—]\s*(?:Google Chrome|Microsoft Edge|Brave|Mozilla Firefox|Opera)\s*$",
        "",
        window_title.strip(),
        flags=re.IGNORECASE,
    ).strip().lower()

    cleaned_lines: list[str] = []
    seen: set[str] = set()
    total_chars = 0
    for raw in lines:
        line = _clean_line_noise(raw)
        if not line or _is_body_noise_line(line):
            continue
        lower = line.lower()
        if lower in _STANDALONE_NAV_AND_ICON_NOISE:
            continue
        if is_browser:
            if lower in _BROWSER_CHROME_NOISE:
                continue
            if lower.endswith((" - google chrome", " - microsoft edge", " - brave", " - mozilla firefox")):
                continue
            if clean_title and lower == clean_title and len(cleaned_lines) > 0:
                continue
        if is_ide and lower in _VSCODE_MENU_NOISE:
            continue
        if lower in seen:
            continue
        if total_chars + len(line) + 1 > max_chars:
            break
        seen.add(lower)
        cleaned_lines.append(line)
        total_chars += len(line) + 1
    return "\n".join(cleaned_lines)


def normalize_source_metadata(
    window_title: str,
    raw_uri: str | None = None,
    ui_text: str = "",
) -> tuple[str | None, str | None]:
    """Derive normalized ``(source_uri, source_locator)`` from URI, title, and UI text."""
    source_uri: str | None = None
    if raw_uri and raw_uri.strip():
        cleaned_raw = raw_uri.strip()
        source_uri = normalize_browser_url(cleaned_raw)
        if source_uri is None and not cleaned_raw.lower().startswith(_IGNORED_BROWSER_SCHEMES):
            if "://" in cleaned_raw:
                source_uri = cleaned_raw

    combined = f"{window_title}\n{ui_text}"

    if source_uri is None and not (
        raw_uri and raw_uri.strip().lower().startswith(_IGNORED_BROWSER_SCHEMES)
    ):
        url_match = _URL_IN_TEXT_RE.search(combined)
        if url_match:
            source_uri = normalize_browser_url(url_match.group(0))
        else:
            path_match = _WIN_PATH_RE.search(combined)
            if path_match:
                source_uri = _path_to_file_uri(path_match.group(1))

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

    def __init__(
        self,
        max_controls: int = 80,
        source_resolver: SourceResolver | None = None,
    ) -> None:
        self.max_controls = max_controls
        self.source_resolver = source_resolver if source_resolver is not None else SourceResolver()

    def inspect_foreground(self) -> UIAContext:
        fg_hwnd = self._get_foreground_hwnd()
        fg_pid = self._resolve_pid_from_hwnd(fg_hwnd) if fg_hwnd else None
        win32_title = self._get_window_title_win32(fg_hwnd) if fg_hwnd else ""
        win32_app = self._resolve_process_name(fg_pid, hwnd=fg_hwnd) if fg_hwnd else "unknown"

        try:
            import uiautomation as auto  # type: ignore[import-not-found]
        except Exception:
            resolved = self.source_resolver.resolve(
                app_name=win32_app,
                window_title=win32_title,
                hwnd=fg_hwnd,
                pid=fg_pid,
            )
            source_uri, source_locator = normalize_source_metadata(
                win32_title, raw_uri=resolved.source_uri
            )
            return UIAContext(
                app_name=win32_app,
                window_title=win32_title,
                source_uri=source_uri or resolved.source_uri,
                source_locator=resolved.source_locator or source_locator,
                resolver_layer=resolved.layer,
                ui_text="",
            )

        try:
            win = None
            if fg_hwnd:
                try:
                    win = auto.ControlFromHandle(fg_hwnd)
                except Exception:
                    win = None
            if win is None:
                win = auto.GetForegroundControl()
            if win is None:
                resolved = self.source_resolver.resolve(
                    app_name=win32_app,
                    window_title=win32_title,
                    hwnd=fg_hwnd,
                    pid=fg_pid,
                )
                return UIAContext(
                    app_name=win32_app,
                    window_title=win32_title,
                    source_uri=resolved.source_uri,
                    source_locator=resolved.source_locator,
                    resolver_layer=resolved.layer,
                    ui_text="",
                )

            window_title = win.Name or win32_title
            uia_hwnd = getattr(win, "NativeWindowHandle", None) or fg_hwnd
            uia_pid = getattr(win, "ProcessId", None) or fg_pid
            app_name = self._resolve_process_name(uia_pid, hwnd=uia_hwnd)
            if app_name == "unknown" and win32_app != "unknown":
                app_name = win32_app

            rect = win.BoundingRectangle
            bounds = (
                (int(rect.left), int(rect.top), int(rect.right), int(rect.bottom))
                if rect is not None
                else None
            )

            app_lower = app_name.strip().lower()
            is_browser = app_lower in _BROWSER_APPS or any(
                kw in window_title.lower()
                for kw in ("google chrome", "microsoft edge", "brave", "firefox", "opera")
            )
            is_ide = app_lower in _IDE_APPS

            raw_uri: str | None = None
            url_layer = "none"
            open_tabs: list[str] = []
            document_bounds: tuple[int, int, int, int] | None = None

            if is_browser:
                raw_uri, url_layer = self._extract_browser_url_layers_1_2(win, auto)
                ui_text, open_tabs, document_bounds = self.extract_browser_uia_parts(
                    win,
                    auto,
                    active_title=window_title,
                    max_chars=5500,
                )
            else:
                doc_texts: list[str] = []
                other_texts: list[str] = []
                visited = 0
                for ctrl, _depth in auto.WalkTree(
                    win,
                    getChildren=lambda c: c.GetChildren(),
                    includeTop=False,
                    maxDepth=8 if is_ide else 6,
                ):
                    visited += 1
                    if visited > (max(self.max_controls, 140) if is_ide else self.max_controls):
                        break
                    ctrl_type = getattr(ctrl, "ControlTypeName", "") or ""
                    if is_ide and ctrl_type == "MenuBarControl":
                        continue
                    if raw_uri is None and self._is_address_bar_control(ctrl):
                        val = self._read_value_pattern(ctrl)
                        norm_val = normalize_browser_url(val)
                        if norm_val:
                            raw_uri = norm_val
                            url_layer = "layer2_omnibox"

                    name = (getattr(ctrl, "Name", "") or "").strip()
                    if name and len(name) > 1:
                        if ctrl_type in {"DocumentControl", "TextControl", "GroupControl", "EditControl"}:
                            doc_texts.append(name)
                        else:
                            other_texts.append(name)

                ui_text = clean_ui_text_lines(
                    doc_texts + other_texts,
                    is_browser=False,
                    is_ide=is_ide,
                    window_title=window_title,
                )

            if raw_uri is None and is_browser:
                fallback_url = extract_url_from_text_fallback(
                    f"{ui_text}\n{window_title}",
                    window_title=window_title,
                )
                if fallback_url:
                    raw_uri = fallback_url
                    url_layer = "layer3_text"

            norm_browser_uri, norm_locator = normalize_source_metadata(
                window_title, raw_uri=raw_uri, ui_text=ui_text
            )
            if norm_browser_uri and url_layer == "none":
                url_layer = "layer3_text"

            resolved = self.source_resolver.resolve(
                app_name=app_name,
                window_title=window_title,
                extracted_text=ui_text,
                hwnd=uia_hwnd,
                pid=uia_pid,
                uia_control=win,
                browser_source_uri=norm_browser_uri,
            )
            final_uri = resolved.source_uri or norm_browser_uri
            final_locator = (
                resolved.source_locator
                or norm_locator
                or extract_source_locator(final_uri, window_title, ui_text)
            )
            resolver_layer = resolved.layer if resolved.layer != "none" else url_layer

            return UIAContext(
                app_name=app_name,
                window_title=window_title,
                source_uri=final_uri,
                source_locator=final_locator,
                url_layer=url_layer,
                resolver_layer=resolver_layer,
                ui_text=ui_text,
                open_tabs=open_tabs,
                window_bounds=bounds,
                document_bounds=document_bounds,
            )
        except Exception:
            resolved = self.source_resolver.resolve(
                app_name=win32_app,
                window_title=win32_title,
                hwnd=fg_hwnd,
                pid=fg_pid,
            )
            source_uri, source_locator = normalize_source_metadata(
                win32_title, raw_uri=resolved.source_uri
            )
            final_uri = resolved.source_uri or source_uri
            return UIAContext(
                app_name=win32_app,
                window_title=win32_title,
                source_uri=final_uri,
                source_locator=resolved.source_locator or source_locator,
                url_layer="layer3_text" if final_uri and win32_app.lower() in _BROWSER_APPS else "none",
                resolver_layer=resolved.layer,
                ui_text="",
            )

    @staticmethod
    def _read_value_pattern(ctrl: object) -> str | None:
        try:
            val = ctrl.GetValuePattern().Value  # type: ignore[attr-defined]
            if isinstance(val, str) and val.strip():
                return val.strip()
        except Exception:
            pass
        try:
            legacy_val = ctrl.GetLegacyIAccessiblePattern().Value  # type: ignore[attr-defined]
            if isinstance(legacy_val, str) and legacy_val.strip():
                return legacy_val.strip()
        except Exception:
            pass
        return None

    @staticmethod
    def _is_address_bar_control(ctrl: object) -> bool:
        ctrl_type = getattr(ctrl, "ControlTypeName", "")
        name_lower = (getattr(ctrl, "Name", "") or "").strip().lower()
        auto_id = (getattr(ctrl, "AutomationId", "") or "").strip()
        if auto_id == "view_1012":
            return True
        if ctrl_type in {"EditControl", "DocumentControl"} and any(
            bar.lower() in name_lower for bar in _ADDRESS_BAR_NAMES
        ):
            return True
        return ctrl_type == "EditControl"

    @classmethod
    def extract_browser_uia_parts(
        cls,
        win: object,
        auto_mod: object,
        *,
        active_title: str = "",
        max_chars: int = 5500,
    ) -> tuple[str, list[str], tuple[int, int, int, int] | None]:
        """Separate browser DocumentControl body text from open TabItemControl titles."""
        doc_ctrl = None
        document_bounds: tuple[int, int, int, int] | None = None
        try:
            candidate = win.DocumentControl(searchDepth=12)  # type: ignore[attr-defined]
            if candidate is not None and candidate.Exists(0.1, 0.02):
                doc_ctrl = candidate
        except Exception:
            doc_ctrl = None

        if doc_ctrl is None:
            try:
                visited = 0
                for ctrl, _depth in auto_mod.WalkTree(  # type: ignore[attr-defined]
                    win,
                    getChildren=lambda c: c.GetChildren(),
                    includeTop=False,
                    maxDepth=12,
                ):
                    visited += 1
                    if visited > 140:
                        break
                    if getattr(ctrl, "ControlTypeName", "") == "DocumentControl":
                        doc_ctrl = ctrl
                        break
            except Exception:
                doc_ctrl = None

        body_lines: list[str] = []
        if doc_ctrl is not None:
            try:
                d_rect = getattr(doc_ctrl, "BoundingRectangle", None)
                if d_rect is not None:
                    document_bounds = (
                        int(d_rect.left),
                        int(d_rect.top),
                        int(d_rect.right),
                        int(d_rect.bottom),
                    )
            except Exception:
                pass

            try:
                visited = 0
                for ctrl, _depth in auto_mod.WalkTree(  # type: ignore[attr-defined]
                    doc_ctrl,
                    getChildren=lambda c: c.GetChildren(),
                    includeTop=False,
                    maxDepth=14,
                ):
                    visited += 1
                    if visited > 320:
                        break
                    ctrl_type = getattr(ctrl, "ControlTypeName", "") or ""
                    if ctrl_type in {
                        "TabControl",
                        "TabItemControl",
                        "ToolBarControl",
                        "TitleBarControl",
                        "MenuBarControl",
                    }:
                        continue
                    name = (getattr(ctrl, "Name", "") or "").strip()
                    if name and not _is_body_noise_line(name):
                        body_lines.append(name)
            except Exception:
                pass

        # Collect secondary open tab titles cleanly from the browser tab strip
        active_clean = _clean_tab_title(active_title).lower()
        open_tabs: list[str] = []
        seen_tabs: set[str] = set()
        try:
            visited = 0
            for ctrl, _depth in auto_mod.WalkTree(  # type: ignore[attr-defined]
                win,
                getChildren=lambda c: c.GetChildren(),
                includeTop=False,
                maxDepth=10,
            ):
                visited += 1
                if visited > 180:
                    break
                if getattr(ctrl, "ControlTypeName", "") == "TabItemControl":
                    tab_clean = _clean_tab_title(getattr(ctrl, "Name", "") or "")
                    if not tab_clean:
                        continue
                    tab_lower = tab_clean.lower()
                    if active_clean and tab_lower == active_clean:
                        continue
                    if tab_lower not in seen_tabs:
                        seen_tabs.add(tab_lower)
                        open_tabs.append(tab_clean)
        except Exception:
            pass

        ui_text = clean_ui_text_lines(
            body_lines,
            is_browser=True,
            window_title=active_title,
            max_chars=max_chars,
        )
        return ui_text, open_tabs, document_bounds

    @classmethod
    def _extract_layer1_document_url(cls, win: object, auto_mod: object | None = None) -> str | None:
        """Layer 1: Check active DocumentControl (up to depth 12) for http(s) URL via ValuePattern."""
        try:
            doc_ctrl = win.DocumentControl(searchDepth=12)  # type: ignore[attr-defined]
            if doc_ctrl is not None and doc_ctrl.Exists(0.1, 0.02):
                val = cls._read_value_pattern(doc_ctrl)
                if val and val.lower().startswith(("http://", "https://")):
                    norm = normalize_browser_url(val)
                    if norm:
                        return norm
        except Exception:
            pass

        if auto_mod is not None:
            try:
                visited = 0
                for ctrl, _depth in auto_mod.WalkTree(  # type: ignore[attr-defined]
                    win,
                    getChildren=lambda c: c.GetChildren(),
                    includeTop=False,
                    maxDepth=12,
                ):
                    visited += 1
                    if visited > 120:
                        break
                    if getattr(ctrl, "ControlTypeName", "") == "DocumentControl":
                        val = cls._read_value_pattern(ctrl)
                        if val and val.lower().startswith(("http://", "https://")):
                            norm = normalize_browser_url(val)
                            if norm:
                                return norm
            except Exception:
                pass
        return None

    @classmethod
    def _extract_layer2_omnibox_url(cls, win: object, auto_mod: object | None = None) -> str | None:
        """Layer 2: Deep UIA Omnibox search up to searchDepth=16 for EditControl address bar."""
        for bar_name in _ADDRESS_BAR_NAMES:
            try:
                edit_ctrl = win.EditControl(searchDepth=16, Name=bar_name)  # type: ignore[attr-defined]
                if edit_ctrl is not None and edit_ctrl.Exists(0.1, 0.02):
                    norm = normalize_browser_url(cls._read_value_pattern(edit_ctrl))
                    if norm:
                        return norm
            except Exception:
                continue

        try:
            edit_ctrl = win.EditControl(searchDepth=16, AutomationId="view_1012")  # type: ignore[attr-defined]
            if edit_ctrl is not None and edit_ctrl.Exists(0.1, 0.02):
                norm = normalize_browser_url(cls._read_value_pattern(edit_ctrl))
                if norm:
                    return norm
        except Exception:
            pass

        if auto_mod is not None:
            try:
                visited = 0
                for ctrl, _depth in auto_mod.WalkTree(  # type: ignore[attr-defined]
                    win,
                    getChildren=lambda c: c.GetChildren(),
                    includeTop=False,
                    maxDepth=16,
                ):
                    visited += 1
                    if visited > 220:
                        break
                    if getattr(ctrl, "ControlTypeName", "") != "EditControl":
                        continue
                    name_lower = (getattr(ctrl, "Name", "") or "").strip().lower()
                    auto_id = (getattr(ctrl, "AutomationId", "") or "").strip()
                    val = cls._read_value_pattern(ctrl)
                    if not val:
                        continue
                    if (
                        any(tok in name_lower for tok in ("address", "search", "url"))
                        or auto_id in {"view_1012", "urlbar-input"}
                        or _looks_like_url_or_domain(val)
                    ):
                        norm = normalize_browser_url(val)
                        if norm:
                            return norm
            except Exception:
                pass
        return None

    @classmethod
    def _extract_browser_url_layers_1_2(
        cls,
        win: object,
        auto_mod: object | None = None,
    ) -> tuple[str | None, str]:
        """Prioritize Omnibox EditControl (updated synchronously on tab switch) before DocumentControl."""
        omni_url = cls._extract_layer2_omnibox_url(win, auto_mod=auto_mod)
        if omni_url:
            return omni_url, "layer2_omnibox"
        doc_url = cls._extract_layer1_document_url(win, auto_mod=auto_mod)
        if doc_url:
            return doc_url, "layer1_document"
        return None, "none"

    @classmethod
    def _extract_browser_address_bar_url(cls, win: object) -> str | None:
        url, _layer = cls._extract_browser_url_layers_1_2(win, auto_mod=None)
        return url

    @staticmethod
    def _get_foreground_hwnd() -> int | None:
        if sys.platform != "win32":
            return None
        try:
            user32 = ctypes.windll.user32  # type: ignore[attr-defined]
            user32.GetForegroundWindow.restype = ctypes.c_void_p
            hwnd = user32.GetForegroundWindow()
            return int(hwnd) if hwnd else None
        except Exception:
            return None

    @staticmethod
    def _get_window_title_win32(hwnd: int | None) -> str:
        if sys.platform != "win32" or not hwnd:
            return ""
        try:
            user32 = ctypes.windll.user32  # type: ignore[attr-defined]
            user32.GetWindowTextLengthW.argtypes = [ctypes.c_void_p]
            user32.GetWindowTextLengthW.restype = ctypes.c_int
            user32.GetWindowTextW.argtypes = [ctypes.c_void_p, ctypes.c_wchar_p, ctypes.c_int]
            user32.GetWindowTextW.restype = ctypes.c_int
            length = user32.GetWindowTextLengthW(hwnd)
            if length <= 0:
                return ""
            buf = ctypes.create_unicode_buffer(length + 1)
            user32.GetWindowTextW(hwnd, buf, length + 1)
            return buf.value.strip()
        except Exception:
            return ""

    @staticmethod
    def _resolve_pid_from_hwnd(hwnd: int | None = None) -> int | None:
        if sys.platform != "win32":
            return None
        try:
            user32 = ctypes.windll.user32  # type: ignore[attr-defined]
            user32.GetForegroundWindow.restype = ctypes.c_void_p
            user32.GetWindowThreadProcessId.argtypes = [
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_ulong),
            ]
            target_hwnd = hwnd or user32.GetForegroundWindow()
            if not target_hwnd:
                return None
            pid = ctypes.c_ulong(0)
            user32.GetWindowThreadProcessId(target_hwnd, ctypes.byref(pid))
            return int(pid.value) if pid.value else None
        except Exception:
            return None

    @staticmethod
    def _query_process_name_win32(pid: int) -> str | None:
        if sys.platform != "win32" or not pid:
            return None
        PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
        try:
            kernel32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
            kernel32.OpenProcess.argtypes = [ctypes.c_ulong, ctypes.c_bool, ctypes.c_ulong]
            kernel32.OpenProcess.restype = ctypes.c_void_p
            kernel32.QueryFullProcessImageNameW.argtypes = [
                ctypes.c_void_p,
                ctypes.c_ulong,
                ctypes.c_wchar_p,
                ctypes.POINTER(ctypes.c_ulong),
            ]
            kernel32.QueryFullProcessImageNameW.restype = ctypes.c_bool
            kernel32.CloseHandle.argtypes = [ctypes.c_void_p]
            kernel32.CloseHandle.restype = ctypes.c_bool

            handle = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, int(pid))
            if not handle:
                return None
            try:
                buf_len = ctypes.c_ulong(512)
                buf = ctypes.create_unicode_buffer(buf_len.value)
                ok = kernel32.QueryFullProcessImageNameW(handle, 0, buf, ctypes.byref(buf_len))
                if ok and buf.value:
                    return Path(buf.value).name.strip().lower()
            finally:
                kernel32.CloseHandle(handle)
        except Exception:
            return None
        return None

    @classmethod
    def _resolve_uwp_child_process_name(cls, hwnd: int, host_pid: int | None) -> str | None:
        if sys.platform != "win32" or not hwnd:
            return None
        try:
            user32 = ctypes.windll.user32  # type: ignore[attr-defined]
            enum_proc_type = ctypes.WINFUNCTYPE(ctypes.c_bool, ctypes.c_void_p, ctypes.c_void_p)
            user32.EnumChildWindows.argtypes = [ctypes.c_void_p, enum_proc_type, ctypes.c_void_p]
            user32.EnumChildWindows.restype = ctypes.c_bool

            found: list[str] = []

            def _cb(child_hwnd: int, _lparam: int) -> bool:
                child_pid = cls._resolve_pid_from_hwnd(child_hwnd)
                if child_pid and child_pid != host_pid:
                    name = cls._query_process_name_win32(child_pid)
                    if not name:
                        try:
                            import psutil

                            name = psutil.Process(child_pid).name().strip().lower()
                        except Exception:
                            name = None
                    if name and name != "applicationframehost.exe":
                        found.append(name)
                        return False
                return True

            user32.EnumChildWindows(hwnd, enum_proc_type(_cb), 0)
            return found[0] if found else None
        except Exception:
            return None

    @classmethod
    def _resolve_process_name(cls, pid: int | None = None, hwnd: int | None = None) -> str:
        target_hwnd = hwnd or cls._get_foreground_hwnd()
        hwnd_pid = cls._resolve_pid_from_hwnd(target_hwnd) if target_hwnd else None
        candidates = [p for p in (hwnd_pid, pid) if p]

        for candidate_pid in dict.fromkeys(candidates):
            win32_name = cls._query_process_name_win32(candidate_pid)
            if win32_name == "applicationframehost.exe" and target_hwnd:
                uwp_name = cls._resolve_uwp_child_process_name(target_hwnd, candidate_pid)
                if uwp_name:
                    return uwp_name
            if win32_name:
                return win32_name

        for candidate_pid in dict.fromkeys(candidates):
            try:
                import psutil

                name = psutil.Process(candidate_pid).name().strip().lower()
                if name:
                    return name
            except Exception:
                pass

        return "unknown"
