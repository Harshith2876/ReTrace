"""One-click source jump resolution and OS launcher execution."""

from __future__ import annotations

import ctypes
import os
import re
import shutil
import subprocess
import sys
import time
import webbrowser
from pathlib import Path
from typing import Callable, Literal
from urllib.parse import parse_qs, parse_qsl, unquote, urlencode, urlparse, urlunparse

from pydantic import BaseModel

JumpKind = Literal["web_url", "local_file", "app_focus", "whatsapp_chat", "none"]

_YOUTUBE_HOST_RE = re.compile(r"(?:^|\.)(?:youtube\.com|youtu\.be)$", re.IGNORECASE)
_TIME_LOCATOR_RE = re.compile(r"\bt=(\d+)s?\b", re.IGNORECASE)
_SLIDE_LOCATOR_RE = re.compile(r"\bslide=(\d+)\b", re.IGNORECASE)
_PAGE_LOCATOR_RE = re.compile(r"\bpage=(\d+)\b", re.IGNORECASE)
_WIN_DRIVE_URI_PATH_RE = re.compile(r"^/([A-Za-z]:/.*)$")
_BARE_DRIVE_ROOT_RE = re.compile(r"^[A-Za-z]:[\\/]?$")

_BROWSER_APPS = frozenset({"chrome.exe", "msedge.exe", "brave.exe", "firefox.exe", "opera.exe"})
_WHATSAPP_APPS = frozenset({"whatsapp.root.exe", "whatsapp.exe"})
_APP_FRIENDLY_LABELS: dict[str, str] = {
    "whatsapp.root.exe": "WhatsApp",
    "whatsapp.exe": "WhatsApp",
    "spotify.exe": "Spotify",
    "antigravity.exe": "Antigravity",
    "snippingtool.exe": "Snipping Tool",
    "screensketch.exe": "Snipping Tool",
    "code.exe": "VS Code",
    "cursor.exe": "Cursor",
    "vscodium.exe": "VSCodium",
    "discord.exe": "Discord",
    "slack.exe": "Slack",
    "chrome.exe": "Chrome",
    "msedge.exe": "Edge",
    "brave.exe": "Brave",
    "firefox.exe": "Firefox",
    "opera.exe": "Opera",
    "windowsterminal.exe": "Terminal",
    "powershell.exe": "PowerShell",
    "pwsh.exe": "PowerShell",
    "cmd.exe": "Command Prompt",
    "explorer.exe": "Explorer",
    "notepad.exe": "Notepad",
    "notepad++.exe": "Notepad++",
    "figma.exe": "Figma",
    "obsidian.exe": "Obsidian",
    "notion.exe": "Notion",
}
_APP_URI_PROTOCOLS: dict[str, str] = {
    "whatsapp.root.exe": "whatsapp:",
    "whatsapp.exe": "whatsapp:",
    "spotify.exe": "spotify:",
    "discord.exe": "discord:",
    "slack.exe": "slack:",
}


class JumpAction(BaseModel):
    """Resolved target and UI hint for jumping back to a memory's origin."""

    kind: JumpKind
    target: str | None = None
    display_hint: str
    locator: str | None = None
    app_name: str | None = None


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


def is_bare_drive_root(uri_or_path: str | None) -> bool:
    """Return True when ``uri_or_path`` resolves to a bare drive root like ``D:\\`` or ``file:///D:/``."""
    if not uri_or_path or not uri_or_path.strip():
        return False
    raw = uri_or_path.strip()
    if raw.lower().startswith("file://"):
        raw = _file_uri_to_os_path(raw)
    norm = os.path.normpath(raw)
    return bool(_BARE_DRIVE_ROOT_RE.match(norm)) or norm == "/"


def app_display_name(app_name: str | None) -> str:
    """Return a clean human-readable display name for an executable like ``spotify.exe``."""
    cleaned = (app_name or "").strip()
    if not cleaned:
        return "App"
    lower = cleaned.lower()
    if lower in _APP_FRIENDLY_LABELS:
        return _APP_FRIENDLY_LABELS[lower]
    stem = cleaned[:-4] if lower.endswith(".exe") else cleaned
    return stem.replace("_", " ").replace("-", " ").title() if stem else "App"


def _desktop_app_jump_action(
    app_name: str,
    *,
    source_locator: str | None = None,
    chat_name: str | None = None,
) -> JumpAction:
    app_lower = app_name.strip().lower()
    if app_lower in _WHATSAPP_APPS:
        clean_chat = (chat_name or "").strip()
        if clean_chat:
            return JumpAction(
                kind="whatsapp_chat",
                target=clean_chat,
                display_hint=f"Open WhatsApp ({clean_chat})",
                locator=source_locator,
                app_name=app_lower,
            )
        return JumpAction(
            kind="whatsapp_chat",
            target="whatsapp.root.exe",
            display_hint="Open WhatsApp",
            locator=source_locator,
            app_name=app_lower,
        )
    friendly = app_display_name(app_lower)
    return JumpAction(
        kind="app_focus",
        target=app_lower,
        display_hint=f"Open {friendly}",
        locator=source_locator,
        app_name=app_lower,
    )


def resolve_jump_target(
    source_uri: str | None,
    source_locator: str | None = None,
    *,
    app_name: str | None = None,
) -> JumpAction:
    """Resolve a stored ``source_uri`` and ``source_locator`` into an actionable ``JumpAction``."""
    app_lower = (app_name or "").strip().lower()
    if not source_uri or not source_uri.strip():
        if app_lower and app_lower not in _BROWSER_APPS and app_lower not in {"explorer.exe", "unknown"}:
            return _desktop_app_jump_action(app_lower, source_locator=source_locator)
        return JumpAction(
            kind="none",
            target=None,
            display_hint="No source URI available",
            locator=source_locator,
            app_name=app_name,
        )

    uri = source_uri.strip()
    locator_label = _format_locator_label(source_locator)

    parsed = urlparse(uri)
    scheme_lower = parsed.scheme.lower()

    if scheme_lower == "whatsapp":
        qs = parse_qs(parsed.query)
        chat_name = unquote((qs.get("name") or [""])[0]).strip()
        return _desktop_app_jump_action(
            app_name or "whatsapp.root.exe",
            source_locator=source_locator,
            chat_name=chat_name or None,
        )

    if scheme_lower == "app":
        exe = (parsed.netloc or parsed.path.lstrip("/") or app_lower).strip().lower()
        return _desktop_app_jump_action(
            exe or app_lower,
            source_locator=source_locator,
        )

    # Local file:// URI or filesystem path (Windows drive path or POSIX absolute path)
    if (
        uri.lower().startswith("file://")
        or re.match(r"^[A-Za-z]:[\\/]", uri)
        or uri.startswith(("\\\\", "/"))
    ):
        os_path = _file_uri_to_os_path(uri)
        if is_bare_drive_root(os_path) and app_lower and app_lower != "explorer.exe":
            return _desktop_app_jump_action(app_lower, source_locator=source_locator)
        hint = f"Open {os_path}"
        if locator_label:
            hint = f"{hint} ({locator_label})"
        return JumpAction(
            kind="local_file",
            target=os_path,
            display_hint=hint,
            locator=source_locator,
            app_name=app_name,
        )

    if scheme_lower in {"http", "https"}:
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
            app_name=app_name,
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
        app_name=app_name,
    )


def _default_file_opener(path: str) -> None:
    if hasattr(os, "startfile"):
        os.startfile(path)  # type: ignore[attr-defined]
    else:
        webbrowser.open(Path(path).resolve().as_uri())


def _find_ide_cli(app_name: str | None) -> str | None:
    app_lower = (app_name or "").strip().lower()
    if app_lower == "cursor.exe":
        candidates = ("cursor", "cursor.cmd")
    elif app_lower == "vscodium.exe":
        candidates = ("codium", "codium.cmd")
    elif app_lower == "code.exe":
        candidates = ("code", "code.cmd")
    else:
        return None
    for cmd in candidates:
        found = shutil.which(cmd)
        if found:
            return found
    return None


def _win32_proc_name_for_pid(pid: int) -> str | None:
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
        if handle:
            try:
                buf_len = ctypes.c_ulong(512)
                buf = ctypes.create_unicode_buffer(buf_len.value)
                if kernel32.QueryFullProcessImageNameW(handle, 0, buf, ctypes.byref(buf_len)) and buf.value:
                    return Path(buf.value).name.strip().lower()
            finally:
                kernel32.CloseHandle(handle)
    except Exception:
        pass
    try:
        import psutil

        return psutil.Process(pid).name().strip().lower()
    except Exception:
        return None


def _win32_matching_window_hwnds(app_name: str) -> list[int]:
    if sys.platform != "win32":
        return []
    app_lower = (app_name or "").strip().lower()
    if not app_lower:
        return []

    target_procs = {app_lower}
    if app_lower in _WHATSAPP_APPS:
        target_procs = set(_WHATSAPP_APPS)
    stem = app_lower[:-4] if app_lower.endswith(".exe") else app_lower
    uwp_cues = ("whatsapp",) if app_lower in _WHATSAPP_APPS else (stem,)

    try:
        user32 = ctypes.windll.user32  # type: ignore[attr-defined]
        enum_proc_type = ctypes.WINFUNCTYPE(ctypes.c_bool, ctypes.c_void_p, ctypes.c_void_p)
        user32.EnumWindows.argtypes = [enum_proc_type, ctypes.c_void_p]
        user32.EnumWindows.restype = ctypes.c_bool
        user32.IsWindowVisible.argtypes = [ctypes.c_void_p]
        user32.IsWindowVisible.restype = ctypes.c_bool
        user32.GetWindowTextLengthW.argtypes = [ctypes.c_void_p]
        user32.GetWindowTextLengthW.restype = ctypes.c_int
        user32.GetWindowTextW.argtypes = [ctypes.c_void_p, ctypes.c_wchar_p, ctypes.c_int]
        user32.GetWindowTextW.restype = ctypes.c_int
        user32.GetWindowThreadProcessId.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_ulong),
        ]

        matches: list[int] = []

        def _enum_cb(hwnd: int, _lparam: int) -> bool:
            if not user32.IsWindowVisible(hwnd):
                return True
            t_len = user32.GetWindowTextLengthW(hwnd)
            if t_len <= 0:
                return True
            buf = ctypes.create_unicode_buffer(t_len + 1)
            user32.GetWindowTextW(hwnd, buf, t_len + 1)
            title_lower = buf.value.strip().lower()
            if not title_lower or title_lower.startswith("ghosttrace"):
                return True

            pid = ctypes.c_ulong(0)
            user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
            proc_name = _win32_proc_name_for_pid(int(pid.value)) if pid.value else None
            if proc_name in target_procs:
                matches.append(int(hwnd))
            elif proc_name == "applicationframehost.exe" and any(c in title_lower for c in uwp_cues if c):
                matches.append(int(hwnd))
            return True

        user32.EnumWindows(enum_proc_type(_enum_cb), 0)
        return matches
    except Exception:
        return []


def _win32_bring_hwnd_to_front(hwnd: int) -> bool:
    if sys.platform != "win32" or not hwnd:
        return False
    try:
        user32 = ctypes.windll.user32  # type: ignore[attr-defined]
        kernel32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
        SW_RESTORE = 9
        VK_MENU = 0x12
        KEYEVENTF_KEYUP = 0x0002

        if user32.IsIconic(hwnd):
            user32.ShowWindow(hwnd, SW_RESTORE)

        if user32.SetForegroundWindow(hwnd):
            return True

        # AttachThreadInput + Alt-key tap fallback to bypass Windows focus-stealing guard
        fg_hwnd = user32.GetForegroundWindow()
        cur_tid = kernel32.GetCurrentThreadId()
        fg_tid = user32.GetWindowThreadProcessId(fg_hwnd, None) if fg_hwnd else 0
        tgt_tid = user32.GetWindowThreadProcessId(hwnd, None)

        attached_fg = False
        attached_tgt = False
        try:
            if fg_tid and fg_tid != cur_tid:
                attached_fg = bool(user32.AttachThreadInput(cur_tid, fg_tid, True))
            if tgt_tid and tgt_tid != cur_tid:
                attached_tgt = bool(user32.AttachThreadInput(cur_tid, tgt_tid, True))

            user32.keybd_event(VK_MENU, 0, 0, 0)
            user32.keybd_event(VK_MENU, 0, KEYEVENTF_KEYUP, 0)
            user32.BringWindowToTop(hwnd)
            user32.ShowWindow(hwnd, SW_RESTORE)
            user32.SetForegroundWindow(hwnd)
        finally:
            if attached_tgt:
                user32.AttachThreadInput(cur_tid, tgt_tid, False)
            if attached_fg:
                user32.AttachThreadInput(cur_tid, fg_tid, False)
        return True
    except Exception:
        return False


def _focus_or_launch_app(app_name: str) -> bool:
    """Bring a running desktop app HWND to the front, or launch it via protocol/executable."""
    app_lower = (app_name or "").strip().lower()
    if not app_lower:
        return False

    if sys.platform == "win32":
        for hwnd in _win32_matching_window_hwnds(app_lower):
            if _win32_bring_hwnd_to_front(hwnd):
                return True

        proto = _APP_URI_PROTOCOLS.get(app_lower)
        if proto:
            try:
                if hasattr(os, "startfile"):
                    os.startfile(proto)  # type: ignore[attr-defined]
                    return True
            except Exception:
                pass

        exe_path = shutil.which(app_lower)
        if exe_path:
            try:
                subprocess.Popen([exe_path])
                return True
            except Exception:
                pass

        if hasattr(os, "startfile"):
            try:
                os.startfile(app_lower)  # type: ignore[attr-defined]
                return True
            except Exception:
                pass
    return False


def _jump_to_whatsapp(chat_name: str | None = None) -> bool:
    """Focus/launch WhatsApp and optionally select the matching chat via UIA or Ctrl+F."""
    if not _focus_or_launch_app("whatsapp.root.exe"):
        return False

    clean_chat = (chat_name or "").strip()
    if not clean_chat or clean_chat.lower() in {"whatsapp.root.exe", "whatsapp.exe", "whatsapp"}:
        return True

    if sys.platform != "win32":
        return True

    try:
        import uiautomation as auto  # type: ignore[import-not-found]

        time.sleep(0.15)
        fg_win = auto.GetForegroundControl()
        if fg_win is not None:
            chat_lower = clean_chat.lower()
            visited = 0
            for ctrl, _depth in auto.WalkTree(
                fg_win,
                getChildren=lambda c: c.GetChildren(),
                includeTop=False,
                maxDepth=10,
            ):
                visited += 1
                if visited > 180:
                    break
                if getattr(ctrl, "ControlTypeName", "") != "ListItemControl":
                    continue
                name = (getattr(ctrl, "Name", "") or "").strip()
                if name and chat_lower in name.lower():
                    try:
                        ctrl.Click(simulateMove=False)
                    except Exception:
                        try:
                            ctrl.GetInvokePattern().Invoke()
                        except Exception:
                            ctrl.SetFocus()
                    return True

        # Fallback: Ctrl+F search and open top match
        escaped = re.sub(r"([{}^+~%()])", r"{\1}", clean_chat)
        auto.SendKeys("{Ctrl}f", waitTime=0.1)
        auto.SendKeys(escaped, waitTime=0.2)
        auto.SendKeys("{Down}{Enter}", waitTime=0.1)
    except Exception:
        pass
    return True


def reveal_in_explorer(
    source_uri: str | None,
    *,
    app_name: str | None = None,
    runner: Callable[[list[str]], object] | None = None,
) -> bool:
    """Reveal a local ``file:///`` file or open a folder in Windows Explorer."""
    if not source_uri or not source_uri.strip():
        return False
    lower = source_uri.strip().lower()
    if lower.startswith(("app://", "whatsapp://")):
        return False
    action = resolve_jump_target(source_uri, app_name=app_name)
    if action.kind != "local_file" or not action.target:
        return False
    if is_bare_drive_root(action.target) and (app_name or "").strip().lower() != "explorer.exe":
        return False

    os_path = action.target
    cmd = ["explorer", os_path] if Path(os_path).is_dir() else ["explorer", f"/select,{os_path}"]
    try:
        if runner is not None:
            runner(cmd)
            return True
        if sys.platform == "win32":
            subprocess.Popen(cmd)
            return True
        _default_file_opener(os_path if Path(os_path).is_dir() else str(Path(os_path).parent))
        return True
    except Exception:
        return False


def execute_jump(
    action: JumpAction,
    *,
    url_opener: Callable[[str], object] | None = None,
    file_opener: Callable[[str], object] | None = None,
    ide_runner: Callable[[list[str]], object] | None = None,
    app_focuser: Callable[[str], bool] | None = None,
    whatsapp_jumper: Callable[[str | None], bool] | None = None,
) -> bool:
    """Execute a resolved ``JumpAction`` using OS/IDE/browser/desktop-app launchers.

    Returns ``False`` cleanly when ``action.kind == "none"`` or launching fails.
    """
    if action.kind == "none" or not action.target:
        return False

    focuser = app_focuser if app_focuser is not None else _focus_or_launch_app
    wa_jumper = whatsapp_jumper if whatsapp_jumper is not None else _jump_to_whatsapp

    try:
        if action.kind == "whatsapp_chat":
            raw_target = (action.target or "").strip()
            chat_name = (
                None
                if raw_target.lower() in {"", "whatsapp.root.exe", "whatsapp.exe"}
                else raw_target
            )
            return bool(wa_jumper(chat_name))

        if action.kind == "app_focus":
            return bool(focuser(action.target or action.app_name or ""))

        if action.kind == "web_url":
            opener = url_opener if url_opener is not None else webbrowser.open
            result = opener(action.target)
            return result is not False

        if action.kind == "local_file":
            app_lower = (action.app_name or "").strip().lower()
            if is_bare_drive_root(action.target) and app_lower and app_lower != "explorer.exe":
                if app_lower in _WHATSAPP_APPS:
                    return bool(wa_jumper(None))
                return bool(focuser(app_lower))

            if file_opener is not None:
                result = file_opener(action.target)
                return result is not False

            ide_cli = _find_ide_cli(action.app_name)
            if ide_cli is not None:
                cmd = [ide_cli, "--reuse-window", action.target]
                if ide_runner is not None:
                    ide_runner(cmd)
                else:
                    subprocess.Popen(cmd)
                return True

            _default_file_opener(action.target)
            return True
    except Exception:
        return False

    return False
