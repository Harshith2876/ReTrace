"""Shared pytest fixtures keeping tests strictly offline and fast."""

from __future__ import annotations

import sys

import pytest


@pytest.fixture(autouse=True)
def _prevent_unmocked_fastembed_downloads(monkeypatch: pytest.MonkeyPatch) -> None:
    """Block accidental real fastembed imports/downloads unless explicitly mocked."""
    monkeypatch.setitem(sys.modules, "fastembed", None)
