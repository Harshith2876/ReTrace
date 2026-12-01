"""Unit and pipeline tests for media filtering and YouTube pHash motion gating."""

from __future__ import annotations

import numpy as np

from ghosttrace.capture.media_filter import evaluate_media_filter
from ghosttrace.capture.phash import SettleDebouncer
from ghosttrace.capture.ram_capture import CapturedFrame
from ghosttrace.config import load_config
from ghosttrace.extractors.uia_windows import UIAContext
from ghosttrace.pipeline import IngestionPipeline
from ghosttrace.storage.db import init_db


def _make_frame_from_seed(seed: int, timestamp_ms: int) -> CapturedFrame:
    rng = np.random.default_rng(seed)
    rgb = rng.integers(0, 255, size=(120, 160, 3), dtype=np.uint8)
    return CapturedFrame(
        captured_at_ms=timestamp_ms,
        width=160,
        height=120,
        rgb_array=rgb,
    )


def test_youtube_home_search_and_watch_allowed_windowed_and_fullscreen() -> None:
    cfg = load_config().capture
    assert "youtube.com" not in cfg.fullscreen_media_domains
    assert "youtu.be" not in cfg.fullscreen_media_domains

    youtube_cases = [
        ("YouTube", "https://www.youtube.com/"),
        ("python fts5 - YouTube", "https://www.youtube.com/results?search_query=python+fts5"),
        ("SQLite FTS5 Tutorial - YouTube", "https://www.youtube.com/watch?v=dQw4w9WgXcQ"),
        ("Short Link Video - YouTube", "https://youtu.be/dQw4w9WgXcQ"),
    ]
    for title, uri in youtube_cases:
        windowed = evaluate_media_filter(
            "chrome.exe",
            title,
            uri,
            is_fullscreen=False,
            window_bounds=(80, 60, 1480, 960),
            screen_size=(1920, 1080),
            config=cfg,
        )
        assert windowed.allowed is True, f"Windowed YouTube unexpectedly blocked: {uri} ({windowed.reason})"

        fullscreen = evaluate_media_filter(
            "chrome.exe",
            title,
            uri,
            is_fullscreen=True,
            window_bounds=(0, 0, 1920, 1080),
            screen_size=(1920, 1080),
            config=cfg,
        )
        assert fullscreen.allowed is True, f"Fullscreen YouTube unexpectedly blocked: {uri} ({fullscreen.reason})"


def test_dedicated_players_and_fullscreen_media_domains_blocked() -> None:
    cfg = load_config().capture

    for app, title in [
        ("vlc.exe", "lecture.mp4 - VLC media player"),
        ("mpv.exe", "movie.mkv - mpv"),
        ("wmplayer.exe", "Windows Media Player"),
    ]:
        res = evaluate_media_filter(app, title, None, config=cfg)
        assert res.allowed is False
        assert res.matched_rule is not None
        assert res.matched_rule.startswith("media_blocked_app:")

    for title, uri in [
        ("Watch Stranger Things | Netflix", "https://www.netflix.com/watch/80057281"),
        ("Prime Video", "https://www.primevideo.com/detail/0ABC"),
        ("Hotstar", "https://www.hotstar.com/in/movies/demo"),
        ("Twitch Stream", "https://www.twitch.tv/somechannel"),
    ]:
        res = evaluate_media_filter(
            "chrome.exe",
            title,
            uri,
            is_fullscreen=True,
            window_bounds=(0, 0, 1920, 1080),
            screen_size=(1920, 1080),
            config=cfg,
        )
        assert res.allowed is False
        assert res.matched_rule is not None
        assert res.matched_rule.startswith("fullscreen_media_domain:")


def test_youtube_playback_motion_blocked_until_paused_and_fadeout_ignored(tmp_path) -> None:
    db_path = tmp_path / "yt_motion.sqlite3"
    conn = init_db(db_path)
    try:
        cfg = load_config(db_path_override=db_path)
        cfg.capture.settle_debounce_ms = 1800

        frames = {
            1000: _make_frame_from_seed(1, 1000),
            2000: _make_frame_from_seed(2, 2000),
            3000: _make_frame_from_seed(3, 3000),
            4000: _make_frame_from_seed(4, 4000),
            # Video paused at t=5000, remains stable through t=6900
            5000: _make_frame_from_seed(99, 5000),
            6000: _make_frame_from_seed(99, 6000),
            6900: _make_frame_from_seed(99, 6900),
        }

        class _FrameStub:
            def capture_frame(self, timestamp_ms: int | None = None) -> CapturedFrame:
                assert timestamp_ms is not None
                return frames[timestamp_ms]

        class _UIAStub:
            def inspect_foreground(self) -> UIAContext:
                return UIAContext(
                    app_name="chrome.exe",
                    window_title="SQLite FTS5 Deep Dive - YouTube",
                    source_uri="https://www.youtube.com/watch?v=dQw4w9WgXcQ&t=2m05s",
                    source_locator="t=125s",
                    ui_text="SQLite FTS5 virtual tables and triggers walkthrough",
                    is_fullscreen=True,
                    window_bounds=(0, 0, 1920, 1080),
                    screen_size=(1920, 1080),
                )

        pipeline = IngestionPipeline(
            conn,
            config=cfg,
            frame_provider=_FrameStub(),
            uia_provider=_UIAStub(),
        )

        # Active playback: consecutive changing frames never settle -> zero DB writes
        for ts in (1000, 2000, 3000, 4000):
            res = pipeline.tick(timestamp_ms=ts)
            assert res.status == "debounced"

        count_during_play = conn.execute("SELECT COUNT(*) FROM captures").fetchone()[0]
        assert count_during_play == 0

        # Paused at t=5000 -> settles by t=6900 -> indexed with YouTube URL and timestamp locator
        assert pipeline.tick(timestamp_ms=5000).status == "debounced"
        assert pipeline.tick(timestamp_ms=6000).status == "debounced"
        settled = pipeline.tick(timestamp_ms=6900)
        assert settled.status == "indexed"

        row = conn.execute("SELECT source_uri, source_locator FROM captures").fetchone()
        assert row is not None
        assert row[0] == "https://www.youtube.com/watch?v=dQw4w9WgXcQ&t=2m05s"
        assert row[1] == "t=125s"
    finally:
        conn.close()


def test_minor_player_bar_fadeout_does_not_retrigger_capture() -> None:
    cfg = load_config().capture
    cfg.settle_debounce_ms = 1800
    debouncer = SettleDebouncer(config=cfg)

    paused_hash = "0000000000000000"
    assert debouncer.update(paused_hash, 1000).emit is False
    assert debouncer.update(paused_hash, 2900).emit is True

    # Minor player-bar fade-out changes only 2 bits (hamming <= 2 < phash_min_change_bits=4)
    fadeout_hash = "0000000000000003"
    d1 = debouncer.update(fadeout_hash, 4000)
    d2 = debouncer.update(fadeout_hash, 6500)
    assert d1.emit is False
    assert d2.emit is False
