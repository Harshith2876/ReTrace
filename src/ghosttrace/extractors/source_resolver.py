"""Universal 5-layer Windows source URI & local file path resolver (zero disk writes)."""

from __future__ import annotations

import json
import os
import re
import struct
import sys
import time
from collections import deque
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence
from urllib.parse import quote, unquote, urlparse

from pydantic import BaseModel

from ghosttrace.recall.source_jump import is_bare_drive_root

_BROWSER_APPS = frozenset({"chrome.exe", "msedge.exe", "brave.exe", "firefox.exe", "opera.exe"})
_IDE_APPS = frozenset({"code.exe", "cursor.exe", "vscodium.exe"})
_WHATSAPP_APPS = frozenset({"whatsapp.root.exe", "whatsapp.exe"})
_WHATSAPP_GENERIC_TITLES = frozenset(
    {"whatsapp", "whatsapp beta", "chats", "calls", "status", "channels", "new chat"}
)

_APP_TITLE_SUFFIXES: tuple[str, ...] = (
    " - Google Chrome",
    " - Microsoft Edge",
    " - Brave",
    " - Mozilla Firefox",
    " - Opera",
    " - Visual Studio Code",
    " - Cursor",
    " - VSCodium",
    " - Adobe Acrobat Reader (64-bit)",
    " - Adobe Acrobat Reader DC",
    " - Adobe Acrobat Reader",
    " - Adobe Acrobat",
    " - SumatraPDF",
    " - Photos",
    " - Snipping Tool",
    " - Microsoft Word",
    " - Word",
    " - Microsoft PowerPoint",
    " - PowerPoint",
    " - Microsoft Excel",
    " - Excel",
    " - Notepad++",
    " - Notepad",
    " - Paint",
    " - File Explorer",
    " - Saved",
    " - Unsaved",
    " [Administrator]",
)

_IGNORED_PATH_SEGMENTS = (
    "\\windows\\",
    "\\program files\\",
    "\\program files (x86)\\",
    "\\appdata\\local\\packages\\",
    "\\appdata\\local\\microsoft\\",
    "\\appdata\\roaming\\microsoft\\",
    "\\windowsapps\\",
    "\\system32\\",
)

_IGNORED_EXTENSIONS = frozenset(
    {
        ".dll",
        ".exe",
        ".log",
        ".db",
        ".sqlite",
        ".sqlite3",
        ".wal",
        ".shm",
        ".tmp",
        ".lock",
        ".mui",
        ".pak",
        ".dat",
        ".etl",
        ".evtx",
        ".pf",
        ".ini",
        ".sys",
    }
)

_COMMON_DOC_EXTENSIONS = (
    ".png",
    ".jpg",
    ".jpeg",
    ".webp",
    ".bmp",
    ".gif",
    ".pdf",
    ".docx",
    ".pptx",
    ".xlsx",
    ".txt",
    ".md",
    ".py",
)

_SKIP_WORKSPACE_DIRS = frozenset(
    {
        ".git",
        "node_modules",
        ".venv",
        "venv",
        "__pycache__",
        ".mypy_cache",
        ".pytest_cache",
        "dist",
        "build",
    }
)

_YOUTUBE_HOST_RE = re.compile(r"(?:^|\.)(?:youtube\.com|youtu\.be)$", re.IGNORECASE)
_TIME_TOKEN_RE = re.compile(r"^(?:(\d+)h)?(?:(\d+)m)?(\d+)s?$", re.IGNORECASE)
_SLIDE_RE = re.compile(r"\bslide\s+(\d+)(?:\s+of\s+\d+)?\b", re.IGNORECASE)
_PAGE_RE = re.compile(
    r"(?:\bpage\s+(\d+)(?:\s*(?:of|/)\s*\d+)?\b|#page=(\d+)|\b(\d+)\s*/\s*\d+\b)",
    re.IGNORECASE,
)
_ABS_WIN_PATH_RE = re.compile(r"([A-Za-z]:[\\/][^\r\n:*?\"<>|]+)")
_BREADCRUMB_RE = re.compile(
    r"([A-Za-z0-9_.-]+(?:\s*>\s*[A-Za-z0-9_.-]+){1,12}\.[A-Za-z0-9]{1,10})"
)
_FILENAME_EXT_RE = re.compile(
    r"([A-Za-z0-9_.,() -]+\.(?:png|jpe?g|webp|bmp|gif|pdf|docx?|pptx?|xlsx?|txt|md|py|ts|tsx|js|jsx|json|toml|yaml|yml|html|css|rs|go|java|cpp|c|h))",
    re.IGNORECASE,
)


class ResolvedSource(BaseModel):
    """Result of the 5-layer universal source resolver."""

    source_uri: str | None = None
    source_locator: str | None = None
    layer: str = "none"


def to_file_uri(path: str | Path) -> str:
    """Convert a local filesystem path into a canonical ``file:///`` URI."""
    raw = str(path).strip().strip('"').strip("'")
    if raw.lower().startswith("file://"):
        return raw
    try:
        return Path(raw).resolve().as_uri()
    except Exception:
        normalized = raw.replace("\\", "/")
        if re.match(r"^[A-Za-z]:/", normalized):
            return f"file:///{normalized}"
        return f"file://{normalized}"


def file_uri_to_path(uri: str) -> Path | None:
    """Convert a ``file:///`` URI back to a ``Path``."""
    if not uri or not uri.strip().lower().startswith("file://"):
        return None
    parsed = urlparse(uri.strip())
    raw_path = unquote(parsed.path or "")
    if re.match(r"^/[A-Za-z]:/", raw_path):
        raw_path = raw_path[1:]
    if parsed.netloc and parsed.netloc.lower() != "localhost":
        raw_path = f"//{parsed.netloc}{raw_path}"
    return Path(raw_path)


def clean_title_subject(window_title: str) -> str:
    """Strip common app suffixes, page/slide indicators, and unsaved markers from a window title."""
    cleaned = " ".join((window_title or "").split()).strip()
    changed = True
    while changed and cleaned:
        changed = False
        for suffix in _APP_TITLE_SUFFIXES:
            if cleaned.lower().endswith(suffix.lower()):
                cleaned = cleaned[: -len(suffix)].strip()
                changed = True
        page_stripped = re.sub(
            r"\s*[-–—]\s*(?:Page|Slide)\s+\d+(?:\s*(?:of|/)\s*\d+)?\s*$",
            "",
            cleaned,
            flags=re.IGNORECASE,
        ).strip()
        if page_stripped != cleaned:
            cleaned = page_stripped
            changed = True
    cleaned = cleaned.lstrip("●•* ").rstrip("* ").strip()
    return cleaned


def extract_source_locator(
    source_uri: str | None,
    window_title: str = "",
    extracted_text: str = "",
) -> str | None:
    """Extract locator metadata such as YouTube ``t=Ns``, PDF ``page=N``, or PPT ``slide=N``."""
    if source_uri:
        parsed = urlparse(source_uri.strip())
        host = (parsed.hostname or "").lower()
        if _YOUTUBE_HOST_RE.search(host):
            from urllib.parse import parse_qs

            qs = parse_qs(parsed.query)
            for key in ("t", "start", "time_continue"):
                if key in qs and qs[key]:
                    m = _TIME_TOKEN_RE.match(qs[key][0].strip())
                    if m:
                        secs = int(m.group(1) or 0) * 3600 + int(m.group(2) or 0) * 60 + int(m.group(3) or 0)
                        return f"t={secs}s"
            if parsed.fragment:
                frag_qs = parse_qs(parsed.fragment)
                if "t" in frag_qs and frag_qs["t"]:
                    m = _TIME_TOKEN_RE.match(frag_qs["t"][0].strip())
                    if m:
                        secs = int(m.group(1) or 0) * 3600 + int(m.group(2) or 0) * 60 + int(m.group(3) or 0)
                        return f"t={secs}s"

    combined = f"{window_title}\n{extracted_text}"
    slide_m = _SLIDE_RE.search(combined)
    if slide_m:
        return f"slide={slide_m.group(1)}"

    page_target = f"{source_uri or ''}\n{combined}"
    page_m = _PAGE_RE.search(page_target)
    if page_m:
        page_num = page_m.group(1) or page_m.group(2) or page_m.group(3)
        if page_num:
            return f"page={page_num}"
    return None


def _is_ignored_system_path(path_str: str, *, allow_temp_if_matched: bool = False) -> bool:
    norm = path_str.replace("/", "\\").lower()
    if any(seg in norm for seg in _IGNORED_PATH_SEGMENTS):
        return True
    if not allow_temp_if_matched and "\\appdata\\local\\temp\\" in norm:
        return True
    suffix = Path(path_str).suffix.lower()
    return suffix in _IGNORED_EXTENSIONS


def _read_null_terminated_cstr(data: bytes, offset: int) -> str:
    if offset < 0 or offset >= len(data):
        return ""
    end = data.find(b"\x00", offset)
    if end == -1:
        end = len(data)
    return data[offset:end].decode("mbcs" if sys.platform == "win32" else "latin-1", errors="ignore")


def _read_null_terminated_wstr(data: bytes, offset: int) -> str:
    if offset < 0 or offset + 1 >= len(data):
        return ""
    pos = offset
    while pos + 1 < len(data):
        if data[pos : pos + 2] == b"\x00\x00":
            break
        pos += 2
    return data[offset:pos].decode("utf-16-le", errors="ignore")


def parse_lnk_target(lnk_path: str | Path) -> str | None:
    """Parse target path from a Windows ``.lnk`` file without external dependencies."""
    path_obj = Path(lnk_path)
    try:
        data = path_obj.read_bytes()
    except OSError:
        return None

    if len(data) >= 76 and struct.unpack_from("<I", data, 0)[0] == 0x4C:
        flags = struct.unpack_from("<I", data, 20)[0]
        offset = 76
        if flags & 0x01:  # HasLinkTargetIDList
            if offset + 2 <= len(data):
                id_list_size = struct.unpack_from("<H", data, offset)[0]
                offset += 2 + id_list_size
        if flags & 0x02 and offset + 28 <= len(data):  # HasLinkInfo
            link_info_size, header_size, info_flags = struct.unpack_from("<III", data, offset)
            local_base_off, _net_off, suffix_off = struct.unpack_from("<III", data, offset + 16)
            if info_flags & 0x01:
                if header_size >= 0x24 and offset + 36 <= len(data):
                    base_uni_off, suffix_uni_off = struct.unpack_from("<II", data, offset + 28)
                    if base_uni_off:
                        base_u = _read_null_terminated_wstr(data, offset + base_uni_off)
                        suf_u = (
                            _read_null_terminated_wstr(data, offset + suffix_uni_off)
                            if suffix_uni_off
                            else ""
                        )
                        combined_u = f"{base_u}{suf_u}".strip()
                        if re.match(r"^[A-Za-z]:[\\/]", combined_u):
                            return combined_u
                if local_base_off:
                    base_a = _read_null_terminated_cstr(data, offset + local_base_off)
                    suf_a = (
                        _read_null_terminated_cstr(data, offset + suffix_off)
                        if suffix_off
                        else ""
                    )
                    combined_a = f"{base_a}{suf_a}".strip()
                    if re.match(r"^[A-Za-z]:[\\/]", combined_a):
                        return combined_a
            offset += link_info_size

        # Fallback scan inside binary payload for embedded drive-letter path strings
        ascii_matches = re.findall(rb"([A-Za-z]:\\[^\x00\r\n:*?\"<>|]{3,240})", data)
        for raw_m in ascii_matches:
            candidate = raw_m.decode("latin-1", errors="ignore").strip()
            if not candidate.lower().endswith(".lnk"):
                return candidate

        try:
            utf16_text = data.decode("utf-16-le", errors="ignore")
            m_u = re.search(r"([A-Za-z]:\\[^\x00\r\n:*?\"<>|]{3,240})", utf16_text)
            if m_u and not m_u.group(1).lower().endswith(".lnk"):
                return m_u.group(1).strip()
        except Exception:
            pass

    if sys.platform == "win32":
        try:
            import win32com.client  # type: ignore[import-not-found]

            shell = win32com.client.Dispatch("WScript.Shell")
            target = str(shell.CreateShortcut(str(path_obj)).Targetpath or "").strip()
            if target:
                return target
        except Exception:
            pass
    return None


class SourceResolver:
    """Fast (<20ms), zero-disk 5-layer universal source URI & local file path resolver."""

    def __init__(
        self,
        *,
        recent_dirs: Sequence[Path] | None = None,
        user_dirs: Sequence[Path] | None = None,
        vscode_storage_paths: Sequence[Path] | None = None,
        recent_ttl_s: float = 5.0,
        process_inspector: Callable[[int], tuple[list[str], list[str]]] | None = None,
        explorer_com_lookup: Callable[[int], str | None] | None = None,
    ) -> None:
        self.recent_ttl_s = recent_ttl_s
        self._recent_dirs = list(recent_dirs) if recent_dirs is not None else self._default_recent_dirs()
        self._user_dirs = list(user_dirs) if user_dirs is not None else self._default_user_dirs()
        self._vscode_storage_paths = (
            list(vscode_storage_paths)
            if vscode_storage_paths is not None
            else self._default_vscode_storage_paths()
        )
        self._process_inspector = process_inspector
        self._explorer_com_lookup = explorer_com_lookup

        self._last_resolved_dirs: deque[Path] = deque(maxlen=8)
        self._recent_cache: list[tuple[float, Path]] = []
        self._recent_cache_ts: float = -1e9

    @staticmethod
    def _default_recent_dirs() -> list[Path]:
        appdata = os.environ.get("APPDATA")
        base = Path(appdata) if appdata else (Path.home() / "AppData" / "Roaming")
        return [
            base / "Microsoft" / "Windows" / "Recent",
            base / "Microsoft" / "Office" / "Recent",
        ]

    @staticmethod
    def _default_user_dirs() -> list[Path]:
        home = Path.home()
        onedrive = Path(os.environ["OneDrive"]) if os.environ.get("OneDrive") else (home / "OneDrive")
        return [
            home / "Pictures",
            home / "Pictures" / "Screenshots",
            onedrive / "Pictures" / "Screenshots",
            home / "Downloads",
            home / "Desktop",
            home / "Documents",
        ]

    @staticmethod
    def _default_vscode_storage_paths() -> list[Path]:
        appdata = os.environ.get("APPDATA")
        base = Path(appdata) if appdata else (Path.home() / "AppData" / "Roaming")
        return [
            base / "Code" / "User" / "globalStorage" / "storage.json",
            base / "Cursor" / "User" / "globalStorage" / "storage.json",
            base / "VSCodium" / "User" / "globalStorage" / "storage.json",
        ]

    def record_resolved_dir(self, path: Path) -> None:
        """Record parent directory of a resolved file in the 8-slot LRU cache."""
        folder = path if path.is_dir() else path.parent
        try:
            resolved = folder.resolve()
        except Exception:
            resolved = folder
        if resolved in self._last_resolved_dirs:
            self._last_resolved_dirs.remove(resolved)
        self._last_resolved_dirs.appendleft(resolved)

    def resolve(
        self,
        *,
        app_name: str,
        window_title: str,
        extracted_text: str = "",
        hwnd: int | None = None,
        pid: int | None = None,
        uia_control: object | None = None,
        browser_source_uri: str | None = None,
    ) -> ResolvedSource:
        """Run the 5-layer source resolution cascade for the active foreground window."""
        app_lower = (app_name or "").strip().lower()
        title = (window_title or "").strip()

        # Layer 1: Web Browsers & File Explorer
        if app_lower in _BROWSER_APPS and browser_source_uri:
            if not is_bare_drive_root(browser_source_uri):
                loc = extract_source_locator(browser_source_uri, title, extracted_text)
                if browser_source_uri.lower().startswith("file://"):
                    local_p = file_uri_to_path(browser_source_uri)
                    if local_p is not None and local_p.exists():
                        self.record_resolved_dir(local_p)
                return ResolvedSource(source_uri=browser_source_uri, source_locator=loc, layer="uia_browser")

        if app_lower == "explorer.exe" and title.lower() not in {"program manager", "task switching"}:
            exp_uri = self._resolve_explorer_folder(
                title=title,
                hwnd=hwnd,
                uia_control=uia_control,
                extracted_text=extracted_text,
            )
            if exp_uri:
                return ResolvedSource(source_uri=exp_uri, source_locator=None, layer="uia_explorer")

        # WhatsApp active-chat detection & app:// fallback
        if app_lower in _WHATSAPP_APPS or (
            app_lower == "applicationframehost.exe" and "whatsapp" in title.lower()
        ):
            return self._resolve_whatsapp_source(
                title=title,
                extracted_text=extracted_text,
                uia_control=uia_control,
            )

        # Layer 5 (early for IDEs): VS Code / Cursor / VSCodium workspace & file resolution
        if app_lower in _IDE_APPS:
            ide_res = self._resolve_ide_source(
                window_title=title,
                extracted_text=extracted_text,
                uia_control=uia_control,
            )
            if ide_res is not None and not is_bare_drive_root(ide_res.source_uri):
                return ide_res

        # Layer 2: Process command line & open file handles
        if pid:
            proc_res = self._resolve_from_process(pid=pid, window_title=title)
            if proc_res is not None and not is_bare_drive_root(proc_res.source_uri):
                return proc_res

        # Layer 3: Windows & Office Recent shortcuts (.lnk) with 5s TTL cache
        recent_res = self._resolve_from_recent_lnk(window_title=title)
        if recent_res is not None and not is_bare_drive_root(recent_res.source_uri):
            return recent_res

        # Layer 4: Neighbor folder LRU cache & common user directories
        neighbor_res = self._resolve_from_neighbor_or_user_dirs(window_title=title)
        if neighbor_res is not None and not is_bare_drive_root(neighbor_res.source_uri):
            return neighbor_res

        loc_only = extract_source_locator(None, title, extracted_text)
        if app_lower and app_lower not in _BROWSER_APPS and app_lower not in {"explorer.exe", "unknown"}:
            target_app = "spotify.exe" if (app_lower == "applicationframehost.exe" and "spotify" in title.lower()) else app_lower
            return ResolvedSource(
                source_uri=f"app://{target_app}",
                source_locator=loc_only,
                layer="app_uri",
            )
        return ResolvedSource(source_uri=None, source_locator=loc_only, layer="none")

    @staticmethod
    def _resolve_whatsapp_source(
        *,
        title: str,
        extracted_text: str = "",
        uia_control: object | None = None,
    ) -> ResolvedSource:
        chat_name: str | None = None
        m_title = re.match(r"^(.+?)\s*[-–—|]\s*WhatsApp(?:\s+Beta)?$", title, re.IGNORECASE) or re.match(
            r"^WhatsApp(?:\s+Beta)?\s*[-–—|]\s*(.+?)$", title, re.IGNORECASE
        )
        if m_title:
            cand = m_title.group(1).strip()
            if cand and cand.lower() not in _WHATSAPP_GENERIC_TITLES:
                chat_name = cand

        if not chat_name and uia_control is not None:
            try:
                import uiautomation as auto  # type: ignore[import-not-found]

                visited = 0
                for ctrl, _depth in auto.WalkTree(
                    uia_control,
                    getChildren=lambda c: c.GetChildren(),
                    includeTop=False,
                    maxDepth=10,
                ):
                    visited += 1
                    if visited > 140:
                        break
                    if getattr(ctrl, "ControlTypeName", "") != "ListItemControl":
                        continue
                    try:
                        sel_pat = ctrl.GetSelectionItemPattern()
                        if sel_pat is None or not getattr(sel_pat, "CurrentIsSelected", False):
                            continue
                    except Exception:
                        continue
                    raw_name = str(getattr(ctrl, "Name", "") or "").splitlines()[0].strip()
                    if raw_name and raw_name.lower() not in _WHATSAPP_GENERIC_TITLES:
                        chat_name = raw_name
                        break
            except Exception:
                pass

        if chat_name:
            return ResolvedSource(
                source_uri=f"whatsapp://chat?name={quote(chat_name)}",
                source_locator=None,
                layer="uia_whatsapp",
            )
        return ResolvedSource(
            source_uri="app://whatsapp.root.exe",
            source_locator=None,
            layer="app_uri",
        )

    def _resolve_explorer_folder(
        self,
        *,
        title: str,
        hwnd: int | None,
        uia_control: object | None,
        extracted_text: str,
    ) -> str | None:
        shell_map = self._known_shell_folders()
        candidates: list[str] = []

        # 1. UIA Address toolbar / EditControl
        if uia_control is not None:
            for kwargs in (
                {"searchDepth": 8, "Name": "Address"},
                {"searchDepth": 8, "AutomationId": "1001"},
                {"searchDepth": 8, "AutomationId": "41477"},
            ):
                try:
                    ctrl = uia_control.EditControl(**kwargs)  # type: ignore[attr-defined]
                    if ctrl is not None and ctrl.Exists(0.05, 0.01):
                        val = str(ctrl.GetValuePattern().Value or "").strip()
                        if val:
                            candidates.append(val)
                except Exception:
                    pass
            try:
                tb = uia_control.ToolBarControl(searchDepth=8, AutomationId="1001")  # type: ignore[attr-defined]
                if tb is not None and tb.Exists(0.05, 0.01):
                    tb_name = str(getattr(tb, "Name", "") or "").strip()
                    if tb_name.lower().startswith("address:"):
                        candidates.append(tb_name[8:].strip())
            except Exception:
                pass

        # 2. Shell.Application COM matching HWND
        if hwnd:
            com_path = self._lookup_explorer_hwnd_com(hwnd)
            if com_path:
                candidates.append(com_path)

        # 3. Title & extracted address lines
        cleaned_title = clean_title_subject(title)
        if cleaned_title:
            candidates.append(cleaned_title)
        for line in (extracted_text or "").splitlines():
            stripped = line.strip()
            if stripped.lower().startswith("address:"):
                candidates.append(stripped[8:].strip())
            elif re.match(r"^[A-Za-z]:[\\/]", stripped):
                candidates.append(stripped)

        for cand in candidates:
            key = cand.strip().lower()
            if key in shell_map and shell_map[key].exists():
                self.record_resolved_dir(shell_map[key])
                return to_file_uri(shell_map[key])
            if re.match(r"^[A-Za-z]:[\\/]", cand):
                p = Path(cand)
                if p.exists():
                    self.record_resolved_dir(p)
                    return to_file_uri(p)
        return None

    def _lookup_explorer_hwnd_com(self, hwnd: int) -> str | None:
        if self._explorer_com_lookup is not None:
            return self._explorer_com_lookup(hwnd)
        if sys.platform != "win32":
            return None
        try:
            import win32com.client  # type: ignore[import-not-found]

            shell = win32com.client.Dispatch("Shell.Application")
            for win in shell.Windows():
                try:
                    if int(getattr(win, "HWND", 0)) == int(hwnd):
                        path = str(win.Document.Folder.Self.Path or "").strip()
                        if path:
                            return path
                except Exception:
                    continue
        except Exception:
            return None
        return None

    def _known_shell_folders(self) -> dict[str, Path]:
        home = Path.home()
        onedrive = Path(os.environ["OneDrive"]) if os.environ.get("OneDrive") else (home / "OneDrive")
        mapping: dict[str, Path] = {
            "desktop": home / "Desktop",
            "downloads": home / "Downloads",
            "documents": home / "Documents",
            "pictures": home / "Pictures",
            "screenshots": home / "Pictures" / "Screenshots",
            "music": home / "Music",
            "videos": home / "Videos",
        }
        for name, candidate in list(mapping.items()):
            if not candidate.exists():
                od_cand = onedrive / candidate.name
                if name == "screenshots":
                    od_cand = onedrive / "Pictures" / "Screenshots"
                if od_cand.exists():
                    mapping[name] = od_cand
        return mapping

    def _inspect_process(self, pid: int) -> tuple[list[str], list[str]]:
        if self._process_inspector is not None:
            return self._process_inspector(pid)
        cmdline: list[str] = []
        open_files: list[str] = []
        try:
            import psutil

            proc = psutil.Process(pid)
            try:
                cmdline = list(proc.cmdline()[1:])
            except (psutil.AccessDenied, psutil.NoSuchProcess, OSError):
                cmdline = []
            try:
                open_files = [f.path for f in proc.open_files() if getattr(f, "path", None)]
            except (psutil.AccessDenied, psutil.NoSuchProcess, OSError):
                open_files = []
        except Exception:
            return [], []
        return cmdline, open_files

    @staticmethod
    def _score_candidate_path(candidate: Path, title_subject: str) -> int:
        subject_lower = title_subject.lower()
        name_lower = candidate.name.lower()
        stem_lower = candidate.stem.lower()
        if not subject_lower:
            return 1
        if name_lower == subject_lower:
            return 100
        if name_lower in subject_lower:
            return 80
        if stem_lower and (stem_lower == subject_lower or stem_lower in subject_lower):
            return 60
        return 0

    def _resolve_from_process(self, *, pid: int, window_title: str) -> ResolvedSource | None:
        cmdline, open_files = self._inspect_process(pid)
        subject = clean_title_subject(window_title)

        for layer_name, raw_list in (
            ("process_cmdline", cmdline),
            ("process_open_files", open_files),
        ):
            scored: list[tuple[int, Path]] = []
            for raw in raw_list:
                cleaned = raw.strip().strip('"').strip("'")
                if not cleaned or cleaned.startswith("-"):
                    continue
                if not re.match(r"^[A-Za-z]:[\\/]|^/", cleaned):
                    continue
                if _is_ignored_system_path(cleaned, allow_temp_if_matched=True):
                    continue
                p = Path(cleaned)
                if not p.is_file():
                    continue
                score = self._score_candidate_path(p, subject)
                if "\\appdata\\local\\temp\\" in cleaned.replace("/", "\\").lower() and score == 0:
                    continue
                # For cmdline with explicit file argument, keep even if title omits filename
                if score > 0 or (layer_name == "process_cmdline" and len(raw_list) <= 3):
                    scored.append((score, p))

            if scored:
                scored.sort(key=lambda item: item[0], reverse=True)
                best_path = scored[0][1]
                self.record_resolved_dir(best_path)
                uri = to_file_uri(best_path)
                return ResolvedSource(
                    source_uri=uri,
                    source_locator=extract_source_locator(uri, window_title),
                    layer=layer_name,
                )
        return None

    def _load_recent_targets(self) -> list[tuple[float, Path]]:
        now = time.monotonic()
        if self._recent_cache and (now - self._recent_cache_ts) < self.recent_ttl_s:
            return self._recent_cache

        entries: list[tuple[float, Path]] = []
        seen: set[str] = set()
        for recent_dir in self._recent_dirs:
            if not recent_dir.exists():
                continue
            try:
                lnk_files = sorted(
                    recent_dir.glob("*.lnk"),
                    key=lambda p: p.stat().st_mtime,
                    reverse=True,
                )[:120]
            except OSError:
                continue

            for lnk in lnk_files:
                target_str = parse_lnk_target(lnk)
                if not target_str or _is_ignored_system_path(target_str, allow_temp_if_matched=True):
                    continue
                target_path = Path(target_str)
                key = str(target_path).lower()
                if key in seen or not target_path.exists():
                    continue
                seen.add(key)
                try:
                    mtime = lnk.stat().st_mtime
                except OSError:
                    mtime = 0.0
                entries.append((mtime, target_path))

        self._recent_cache = entries
        self._recent_cache_ts = now
        return entries

    def _resolve_from_recent_lnk(self, *, window_title: str) -> ResolvedSource | None:
        subject = clean_title_subject(window_title)
        if not subject:
            return None

        matches: list[tuple[int, float, Path]] = []
        for mtime, target_path in self._load_recent_targets():
            score = self._score_candidate_path(target_path, subject)
            if score > 0:
                matches.append((score, mtime, target_path))

        if not matches:
            return None
        matches.sort(key=lambda item: (item[0], item[1]), reverse=True)
        best_path = matches[0][2]
        self.record_resolved_dir(best_path)
        uri = to_file_uri(best_path)
        return ResolvedSource(
            source_uri=uri,
            source_locator=extract_source_locator(uri, window_title),
            layer="recent_lnk",
        )

    @staticmethod
    def _extract_filename_candidates(window_title: str) -> list[str]:
        subject = clean_title_subject(window_title)
        if not subject:
            return []
        candidates: list[str] = []
        m = _FILENAME_EXT_RE.search(subject)
        if m:
            candidates.append(m.group(1).strip())
        if subject not in candidates:
            candidates.append(subject)
        return candidates

    def _resolve_from_neighbor_or_user_dirs(self, *, window_title: str) -> ResolvedSource | None:
        filenames = self._extract_filename_candidates(window_title)
        if not filenames:
            return None

        def _probe_dir(folder: Path) -> Path | None:
            if not folder.is_dir():
                return None
            for fname in filenames:
                cand = folder / fname
                if cand.is_file():
                    return cand
                if "." not in fname:
                    for ext in _COMMON_DOC_EXTENSIONS:
                        cand_ext = folder / f"{fname}{ext}"
                        if cand_ext.is_file():
                            return cand_ext
            return None

        for folder in list(self._last_resolved_dirs):
            hit = _probe_dir(folder)
            if hit is not None:
                self.record_resolved_dir(hit)
                uri = to_file_uri(hit)
                return ResolvedSource(
                    source_uri=uri,
                    source_locator=extract_source_locator(uri, window_title),
                    layer="neighbor_dir",
                )

        for folder in self._user_dirs:
            hit = _probe_dir(folder)
            if hit is not None:
                self.record_resolved_dir(hit)
                uri = to_file_uri(hit)
                return ResolvedSource(
                    source_uri=uri,
                    source_locator=extract_source_locator(uri, window_title),
                    layer="user_dirs",
                )
        return None

    def _resolve_ide_source(
        self,
        *,
        window_title: str,
        extracted_text: str,
        uia_control: object | None,
    ) -> ResolvedSource | None:
        # 1. Check active editor UIA tab HelpText / FullDescription / Name for absolute path
        if uia_control is not None:
            try:
                tab_ctrl = uia_control.TabItemControl(searchDepth=10)  # type: ignore[attr-defined]
                if tab_ctrl is not None and tab_ctrl.Exists(0.05, 0.01):
                    for attr in ("HelpText", "FullDescription", "Name"):
                        val = str(getattr(tab_ctrl, attr, "") or "").strip()
                        m = _ABS_WIN_PATH_RE.search(val)
                        if m:
                            p = Path(m.group(1).strip())
                            if p.is_file():
                                self.record_resolved_dir(p)
                                return ResolvedSource(source_uri=to_file_uri(p), layer="vscode_uia")
            except Exception:
                pass

        # 2. Parse "<filename> - <workspace> - Visual Studio Code"
        subject = clean_title_subject(window_title)
        parts = [p.strip().lstrip("●•* ").rstrip("* ").strip() for p in subject.split(" - ") if p.strip()]
        filename_part: str | None = None
        workspace_name: str | None = None
        if len(parts) >= 2:
            filename_part = parts[0]
            workspace_name = parts[-1]
        elif len(parts) == 1:
            workspace_name = parts[0]

        workspace_root = self._find_vscode_workspace_root(workspace_name)
        if workspace_root is None and filename_part and Path(filename_part).is_file():
            p = Path(filename_part)
            self.record_resolved_dir(p)
            return ResolvedSource(source_uri=to_file_uri(p), layer="vscode_uia")

        if workspace_root is not None:
            # 3a. Join breadcrumb path found in extracted text (e.g. "src > ghosttrace > capture > media_filter.py")
            for m in _BREADCRUMB_RE.finditer(extracted_text or ""):
                rel = Path(*[seg.strip() for seg in m.group(1).split(">") if seg.strip()])
                cand = workspace_root / rel
                if cand.is_file():
                    self.record_resolved_dir(cand)
                    return ResolvedSource(source_uri=to_file_uri(cand), layer="vscode_workspace")

            # 3b. Bounded search inside workspace_root for filename_part
            if filename_part and filename_part.lower() not in {"settings", "welcome", "release notes"}:
                direct = workspace_root / filename_part
                if direct.is_file():
                    self.record_resolved_dir(direct)
                    return ResolvedSource(source_uri=to_file_uri(direct), layer="vscode_workspace")
                found = self._bounded_find_file(workspace_root, filename_part, max_entries=2000)
                if found is not None:
                    self.record_resolved_dir(found)
                    return ResolvedSource(source_uri=to_file_uri(found), layer="vscode_workspace")

            # 4. Fall back to workspace folder URI
            self.record_resolved_dir(workspace_root)
            return ResolvedSource(source_uri=to_file_uri(workspace_root), layer="vscode_folder")

        return None

    def _find_vscode_workspace_root(self, workspace_name: str | None) -> Path | None:
        candidates: list[Path] = []
        for storage_path in self._vscode_storage_paths:
            if not storage_path.is_file():
                continue
            try:
                data = json.loads(storage_path.read_text(encoding="utf-8", errors="ignore"))
            except Exception:
                continue

            uris: list[str] = []
            win_state = data.get("windowsState") or {}
            last_win = win_state.get("lastActiveWindow") or {}
            if isinstance(last_win, dict) and last_win.get("folder"):
                uris.append(str(last_win["folder"]))
            for win_item in win_state.get("openedWindows") or []:
                if isinstance(win_item, dict) and win_item.get("folder"):
                    uris.append(str(win_item["folder"]))
            opened_list = data.get("openedPathsList") or {}
            for entry in opened_list.get("entries") or []:
                if isinstance(entry, dict):
                    for key in ("folderUri", "fileUri"):
                        if entry.get(key):
                            uris.append(str(entry[key]))
            prof_assoc = data.get("profileAssociations") or {}
            for ws_uri in (prof_assoc.get("workspaces") or {}).keys():
                uris.append(str(ws_uri))
            menubar = data.get("lastKnownMenubarData") or {}
            for m_str in re.findall(r"file:///[^\s\"']+", json.dumps(menubar)):
                uris.append(m_str)

            for uri in uris:
                p = file_uri_to_path(uri)
                if p is not None and p.is_dir() and not is_bare_drive_root(str(p)):
                    candidates.append(p)

        try:
            cwd = Path.cwd()
            if cwd.is_dir() and not is_bare_drive_root(str(cwd)):
                candidates.append(cwd)
        except Exception:
            pass

        if workspace_name:
            target_lower = workspace_name.strip().lower()
            for cand in candidates:
                if cand.name.lower() == target_lower:
                    return cand
        return candidates[0] if (candidates and not workspace_name) else None

    @staticmethod
    def _bounded_find_file(root: Path, filename: str, *, max_entries: int = 2000) -> Path | None:
        target_lower = filename.strip().lower()
        if not target_lower:
            return None
        visited = 0
        queue: deque[Path] = deque([root])
        while queue and visited < max_entries:
            current = queue.popleft()
            try:
                entries = list(os.scandir(current))
            except OSError:
                continue
            for entry in entries:
                visited += 1
                if visited > max_entries:
                    break
                if entry.is_dir(follow_symlinks=False):
                    if entry.name.lower() not in _SKIP_WORKSPACE_DIRS:
                        queue.append(Path(entry.path))
                elif entry.is_file(follow_symlinks=False) and entry.name.lower() == target_lower:
                    return Path(entry.path)
        return None
