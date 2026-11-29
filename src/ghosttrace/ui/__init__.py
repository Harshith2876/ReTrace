"""Spotlight-style recall UI and global hotkey listener for GhostTrace."""

from ghosttrace.ui.hotkey_bar import (
    SpotlightController,
    SpotlightEntry,
    SpotlightPopupApp,
    WindowsHotkeyListener,
    parse_hotkey_spec,
)

__all__ = [
    "SpotlightController",
    "SpotlightEntry",
    "SpotlightPopupApp",
    "WindowsHotkeyListener",
    "parse_hotkey_spec",
]
