"""Shared pytest fixtures keeping tests strictly offline and fast."""

from __future__ import annotations

import sys
from types import SimpleNamespace

import pytest


@pytest.fixture(autouse=True)
def _prevent_unmocked_fastembed_downloads(monkeypatch: pytest.MonkeyPatch) -> None:
    """Block accidental real fastembed/ollama imports and stabilize battery state in tests."""
    monkeypatch.setitem(sys.modules, "fastembed", None)
    monkeypatch.setitem(sys.modules, "ollama", None)
    try:
        import psutil

        monkeypatch.setattr(
            psutil,
            "sensors_battery",
            lambda: SimpleNamespace(percent=100, power_plugged=True),
        )
    except Exception:
        pass
