"""Dark-themed Spotlight popup bar with live Hybrid RAG search and global Alt+Space hotkey."""

from __future__ import annotations

import ctypes
import sys
import threading
from datetime import datetime
from typing import Any, Callable

from pydantic import BaseModel

from ghosttrace.config import RecallConfig, load_config
from ghosttrace.recall.hybrid_search import HybridSearcher, SearchHit
from ghosttrace.recall.source_jump import JumpAction, execute_jump, resolve_jump_target

# Win32 RegisterHotKey constants
MOD_ALT = 0x0001
MOD_CONTROL = 0x0002
MOD_SHIFT = 0x0004
MOD_WIN = 0x0008
MOD_NOREPEAT = 0x4000
WM_HOTKEY = 0x0312
PM_REMOVE = 0x0001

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


class SpotlightEntry(BaseModel):
    """Renderable search result item for the Spotlight popup list."""

    capture_id: str
    timestamp_str: str
    app_name: str
    window_title: str
    session_topic_snap: str | None = None
    snippet: str
    jump_action: JumpAction
    neighbor_hint: str | None = None
    rrf_score: float = 0.0

    def format_lines(self) -> tuple[str, str]:
        """Return a concise two-line representation for UI display."""
        topic_part = f" | {self.session_topic_snap}" if self.session_topic_snap else ""
        header = f"[{self.timestamp_str}] {self.app_name} — {self.window_title}{topic_part}"
        snippet_short = " ".join(self.snippet.split())
        if len(snippet_short) > 100:
            snippet_short = snippet_short[:97] + "..."
        detail = f"  {snippet_short}  ->  {self.jump_action.display_hint}"
        return header, detail


def format_hit_to_entry(hit: SearchHit) -> SpotlightEntry:
    """Convert a ``SearchHit`` into a ``SpotlightEntry`` with resolved ``JumpAction``."""
    cap = hit.capture
    snippet = hit.matched_chunks[0].content_text if hit.matched_chunks else cap.window_title
    jump = resolve_jump_target(cap.source_uri, cap.source_locator)

    neighbor_parts: list[str] = []
    if hit.prev_capture is not None:
        neighbor_parts.append(f"prev: {hit.prev_capture.window_title}")
    if hit.next_capture is not None:
        neighbor_parts.append(f"next: {hit.next_capture.window_title}")
    neighbor_hint = " | ".join(neighbor_parts) if neighbor_parts else None

    return SpotlightEntry(
        capture_id=cap.capture_id,
        timestamp_str=format_timestamp_ms(cap.captured_at_ms),
        app_name=cap.app_name,
        window_title=cap.window_title,
        session_topic_snap=cap.session_topic_snap,
        snippet=snippet,
        jump_action=jump,
        neighbor_hint=neighbor_hint,
        rrf_score=hit.rrf_score,
    )


class SpotlightController:
    """Headless controller backing the Spotlight popup search and jump behavior."""

    def __init__(
        self,
        searcher: HybridSearcher,
        *,
        config: RecallConfig | None = None,
        jump_executor: Callable[[JumpAction], bool] | None = None,
    ) -> None:
        self.searcher = searcher
        self.config = config if config is not None else load_config().recall
        self.jump_executor = jump_executor if jump_executor is not None else execute_jump

    def search(self, query: str) -> list[SpotlightEntry]:
        """Run Hybrid RAG search for ``query`` and format entries for the UI."""
        cleaned = query.strip()
        if not cleaned:
            return []
        hits = self.searcher.search(
            cleaned,
            limit=self.config.top_k,
            expand_neighbors=self.config.expand_neighbors,
        )
        return [format_hit_to_entry(hit) for hit in hits]

    def activate(self, entry: SpotlightEntry) -> bool:
        """Execute the one-click source jump for ``entry``."""
        return self.jump_executor(entry.jump_action)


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


class SpotlightPopupApp:
    """Centered dark-themed tkinter Spotlight recall popup."""

    def __init__(
        self,
        controller: SpotlightController,
        *,
        hotkey: str | None = None,
        enable_global_hotkey: bool = True,
        on_close: Callable[[], None] | None = None,
    ) -> None:
        import tkinter as tk

        self.tk = tk
        self.controller = controller
        self.on_close = on_close
        self.entries: list[SpotlightEntry] = []
        self._visible = False

        self.root = tk.Tk()
        self.root.title("GhostTrace Recall")
        self.root.overrideredirect(True)
        self.root.attributes("-topmost", True)
        self.root.configure(bg="#111318")

        width, height = 760, 440
        screen_w = self.root.winfo_screenwidth()
        screen_h = self.root.winfo_screenheight()
        pos_x = max(0, (screen_w - width) // 2)
        pos_y = max(0, int((screen_h - height) * 0.30))
        self.root.geometry(f"{width}x{height}+{pos_x}+{pos_y}")

        container = tk.Frame(self.root, bg="#111318", highlightbackground="#2F81F7", highlightthickness=1)
        container.pack(fill="both", expand=True, padx=1, pady=1)

        header_lbl = tk.Label(
            container,
            text="GhostTrace Spotlight  •  Enter: Jump to Source  •  Esc: Hide",
            bg="#111318",
            fg="#8B949E",
            font=("Segoe UI", 9),
            anchor="w",
        )
        header_lbl.pack(fill="x", padx=14, pady=(10, 4))

        self.query_var = tk.StringVar()
        self.search_entry = tk.Entry(
            container,
            textvariable=self.query_var,
            bg="#1B1F27",
            fg="#E6EDF3",
            insertbackground="#58A6FF",
            relief="flat",
            font=("Segoe UI", 14),
        )
        self.search_entry.pack(fill="x", padx=14, pady=(0, 10), ipady=8)

        self.results_list = tk.Listbox(
            container,
            bg="#161920",
            fg="#E6EDF3",
            selectbackground="#1F6FEB",
            selectforeground="#FFFFFF",
            activestyle="none",
            relief="flat",
            borderwidth=0,
            font=("Consolas", 10),
        )
        self.results_list.pack(fill="both", expand=True, padx=14, pady=(0, 8))

        self.status_lbl = tk.Label(
            container,
            text="Type to search local memory...",
            bg="#111318",
            fg="#8B949E",
            font=("Segoe UI", 9),
            anchor="w",
        )
        self.status_lbl.pack(fill="x", padx=14, pady=(0, 10))

        self.search_entry.bind("<KeyRelease>", self._on_query_change)
        self.search_entry.bind("<Down>", self._on_move_down)
        self.search_entry.bind("<Up>", self._on_move_up)
        self.search_entry.bind("<Return>", self._on_activate)
        self.results_list.bind("<Return>", self._on_activate)
        self.results_list.bind("<Double-Button-1>", self._on_activate)
        self.root.bind("<Escape>", lambda _e: self.hide())

        self.root.withdraw()

        self.hotkey_listener: WindowsHotkeyListener | None = None
        if enable_global_hotkey:
            hk = hotkey or controller.config.hotkey
            self.hotkey_listener = WindowsHotkeyListener(
                hk,
                on_trigger=lambda: self.root.after(0, self.toggle),
            )
            self.hotkey_listener.start()

    def show(self) -> None:
        self.root.deiconify()
        self.root.lift()
        self.root.focus_force()
        self.search_entry.focus_set()
        self.search_entry.select_range(0, "end")
        self._visible = True

    def hide(self) -> None:
        self.root.withdraw()
        self._visible = False

    def toggle(self) -> None:
        if self._visible:
            self.hide()
        else:
            self.show()

    def _on_query_change(self, event: Any = None) -> None:
        if event is not None and event.keysym in {"Up", "Down", "Return", "Escape"}:
            return
        query = self.query_var.get()
        self.entries = self.controller.search(query)
        self.results_list.delete(0, "end")
        for entry in self.entries:
            header, detail = entry.format_lines()
            self.results_list.insert("end", header)
            self.results_list.insert("end", detail)
        if self.entries:
            self.results_list.selection_clear(0, "end")
            self.results_list.selection_set(0)
            self.results_list.activate(0)
            self.status_lbl.configure(
                text=f"{len(self.entries)} memory hit(s)  •  {self.entries[0].jump_action.display_hint}"
            )
        else:
            self.status_lbl.configure(
                text="No matches found." if query.strip() else "Type to search local memory..."
            )

    def _selected_entry_index(self) -> int | None:
        sel = self.results_list.curselection()
        if not sel:
            return 0 if self.entries else None
        return min(len(self.entries) - 1, sel[0] // 2)

    def _on_move_down(self, _event: Any = None) -> str:
        if not self.entries:
            return "break"
        idx = self._selected_entry_index()
        next_idx = 0 if idx is None else min(len(self.entries) - 1, idx + 1)
        row = next_idx * 2
        self.results_list.selection_clear(0, "end")
        self.results_list.selection_set(row)
        self.results_list.see(row + 1)
        self.status_lbl.configure(text=self.entries[next_idx].jump_action.display_hint)
        return "break"

    def _on_move_up(self, _event: Any = None) -> str:
        if not self.entries:
            return "break"
        idx = self._selected_entry_index()
        prev_idx = 0 if idx is None else max(0, idx - 1)
        row = prev_idx * 2
        self.results_list.selection_clear(0, "end")
        self.results_list.selection_set(row)
        self.results_list.see(row)
        self.status_lbl.configure(text=self.entries[prev_idx].jump_action.display_hint)
        return "break"

    def _on_activate(self, _event: Any = None) -> str:
        idx = self._selected_entry_index()
        if idx is not None and 0 <= idx < len(self.entries):
            self.controller.activate(self.entries[idx])
            self.hide()
        return "break"

    def run(self) -> None:
        try:
            self.root.mainloop()
        finally:
            self.shutdown()

    def shutdown(self) -> None:
        if self.hotkey_listener is not None:
            self.hotkey_listener.stop()
        if self.on_close is not None:
            self.on_close()
        try:
            self.root.destroy()
        except Exception:
            pass
