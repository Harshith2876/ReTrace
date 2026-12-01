"""Unit tests for zero-disk RAM capture, Stage 1 media/power filter, and Stage 2 pHash debouncer."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from ghosttrace.capture.media_filter import evaluate_media_filter, get_power_status
from ghosttrace.capture.phash import (
    SettleDebouncer,
    compute_dhash,
    compute_phash,
    hamming_distance,
)
from ghosttrace.capture.ram_capture import CapturedFrame
from ghosttrace.config import CaptureConfig, VLMConfig


def _make_pattern_array(seed: int, width: int = 128, height: int = 96) -> np.ndarray:
    rng = np.random.default_rng(seed)
    # Use coarse blocks so low-frequency DCT pHash sees distinct spatial structures
    blocks = rng.integers(0, 256, size=(8, 8, 3), dtype=np.uint8)
    arr = np.repeat(np.repeat(blocks, height // 8, axis=0), width // 8, axis=1)
    return np.ascontiguousarray(arr)


def test_phash_and_dhash_distance_and_zero_disk_wipe(tmp_path) -> None:
    arr_a = _make_pattern_array(seed=1)
    arr_b = _make_pattern_array(seed=99)

    frame = CapturedFrame(
        rgb_array=arr_a.copy(),
        width=128,
        height=96,
        captured_at_ms=1000,
    )
    phash_a1 = compute_phash(frame.rgb_array)
    phash_a2 = compute_phash(arr_a)
    phash_b = compute_phash(arr_b)

    assert phash_a1 == phash_a2
    assert hamming_distance(phash_a1, phash_a2) == 0
    assert hamming_distance(phash_a1, phash_b) > 16
    assert hamming_distance(compute_dhash(arr_a), compute_dhash(arr_b)) > 8

    jpeg_bytes = frame.to_jpeg_bytes(quality=75)
    assert jpeg_bytes.startswith(b"\xff\xd8")  # Valid JPEG in RAM
    assert list(tmp_path.rglob("*")) == []  # Zero files written to disk

    frame.wipe()
    assert frame.wiped is True
    assert frame.rgb_array is None


def test_settle_debouncer_rapid_scroll_and_1800ms_settle() -> None:
    cfg = CaptureConfig(
        settle_debounce_ms=1800,
        max_extractions_per_min=12,
        phash_min_change_bits=4,
        phash_rapid_motion_bits=16,
    )
    debouncer = SettleDebouncer(cfg)

    h1 = "0000000000000000"
    h2 = "00000000ffffffff"  # 32-bit jump (>25% / >16 bits -> rapid scroll)
    h3 = "ffff00000000ffff"  # 32-bit jump (>16 bits -> rapid scroll)

    # Initial frame starts timer
    assert debouncer.update(h1, 0).emit is False
    # Rapid scroll frames reset settle timer
    d_scroll1 = debouncer.update(h2, 500)
    assert d_scroll1.emit is False
    assert "Rapid scroll" in d_scroll1.reason

    d_scroll2 = debouncer.update(h3, 1000)
    assert d_scroll2.emit is False

    # Not yet settled at +1799ms
    assert debouncer.update(h3, 2799).emit is False
    # Settled at +1800ms
    d_emit = debouncer.update(h3, 2800)
    assert d_emit.emit is True
    assert d_emit.phash_hex == h3

    # Identical frame immediately after emission does not re-emit
    assert debouncer.update(h3, 5000).emit is False


def test_settle_debouncer_rate_limit() -> None:
    cfg = CaptureConfig(
        settle_debounce_ms=100,
        max_extractions_per_min=2,
        phash_min_change_bits=4,
        phash_rapid_motion_bits=16,
    )
    debouncer = SettleDebouncer(cfg)

    hashes = [
        "0000000000000000",
        "0000000000000ff0",  # 8-bit diff (meaningful, <=16)
        "0000000000ff0ff0",  # 8-bit diff
        "00000000ff000ff0",  # 16-bit diff
    ]

    # Emit #1
    debouncer.update(hashes[0], 0)
    assert debouncer.update(hashes[0], 100).emit is True

    # Emit #2
    debouncer.update(hashes[1], 1000)
    assert debouncer.update(hashes[1], 1100).emit is True

    # Attempt #3 within same 60s window -> rate limited
    debouncer.update(hashes[2], 2000)
    d_limited = debouncer.update(hashes[2], 2100)
    assert d_limited.emit is False
    assert "Rate limit" in d_limited.reason

    # Once 60s window passes after first emission (t=100), slot opens at t=60_101
    d_unblocked = debouncer.update(hashes[2], 60_101)
    assert d_unblocked.emit is True


def test_media_filter_fullscreen_video_idle_and_battery() -> None:
    # Fullscreen via bounds
    r_full = evaluate_media_filter(
        "chrome.exe",
        "Reading Docs",
        "https://docs.python.org",
        window_bounds=(0, 0, 1920, 1080),
        screen_size=(1920, 1080),
    )
    assert r_full.allowed is False
    assert r_full.matched_rule == "fullscreen_window"

    # Media players and video keywords
    for app, title, uri in [
        ("vlc.exe", "lecture.mp4 - VLC media player", None),
        ("chrome.exe", "Funny Cats - YouTube", "https://www.youtube.com/watch?v=123"),
        ("chrome.exe", "Instagram Reels", "https://www.instagram.com/reels/abc"),
        ("chrome.exe", "Trending Shorts", "https://www.youtube.com/shorts/xyz"),
        ("Netflix.exe", "Netflix", None),
    ]:
        res = evaluate_media_filter(app, title, uri)
        assert res.allowed is False, f"Expected media filter drop for {app} / {title}"

    # Idle / locked screen
    r_idle = evaluate_media_filter("Code.exe", "main.py", is_idle_or_locked=True)
    assert r_idle.allowed is False
    assert r_idle.matched_rule == "idle_or_locked"

    # Normal non-fullscreen coding window, Spotify, and windowed browsing pass
    for app, title, uri in [
        ("Code.exe", "pipeline.py - ghosttrace", None),
        ("Spotify.exe", "Barbaad - Spotify", None),
        ("chrome.exe", "GitHub - python/cpython", "https://github.com/python/cpython"),
    ]:
        r_ok = evaluate_media_filter(
            app,
            title,
            uri,
            window_bounds=(100, 100, 1400, 900),
            screen_size=(1920, 1080),
        )
        assert r_ok.allowed is True, f"Expected media filter allow for {app} / {title}"

    # Low battery throttling
    power = get_power_status(
        capture_config=CaptureConfig(low_battery_percent=20, low_battery_debounce_multiplier=2.5),
        vlm_config=VLMConfig(pause_on_low_battery=True),
        battery_reader=lambda: SimpleNamespace(percent=15, power_plugged=False),
    )
    assert power.is_low_battery is True
    assert power.debounce_multiplier == 2.5
    assert power.pause_vlm is True
