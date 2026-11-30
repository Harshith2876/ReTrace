"""Continuous application session tracking and rolling topic maintenance."""

from __future__ import annotations

import re
import sqlite3
import uuid
from urllib.parse import urlparse

from ghosttrace.config import SessionConfig, load_config
from ghosttrace.schemas import Session
from ghosttrace.storage.db import create_session, get_session, update_session

_BROWSER_APPS = frozenset({"chrome.exe", "msedge.exe", "brave.exe", "firefox.exe", "opera.exe"})
_BROWSER_TITLE_SUFFIX_RE = re.compile(
    r"\s*[-–—]\s*(?:Google Chrome|Microsoft Edge|Brave|Mozilla Firefox|Opera)\s*$",
    re.IGNORECASE,
)


def _normalize_text(value: str | None) -> str:
    if not value:
        return ""
    return " ".join(value.split()).strip()


def clean_topic_hint(value: str | None) -> str:
    """Strip trailing browser suffixes and collapse repeated whitespace."""
    normalized = _normalize_text(value)
    if not normalized:
        return ""
    return _BROWSER_TITLE_SUFFIX_RE.sub("", normalized).strip()


def extract_site_domain(source_uri: str | None) -> str | None:
    """Extract normalized site domain (e.g. ``'github.com'``) from a capture URI."""
    if not source_uri:
        return None
    cleaned = source_uri.strip()
    if not cleaned:
        return None
    lower = cleaned.lower()
    if lower.startswith("file://"):
        return f"file:{lower}"
    parsed = urlparse(cleaned if "://" in cleaned else f"https://{cleaned}")
    host = (parsed.hostname or "").lower().rstrip(".")
    if host.startswith("www."):
        host = host[4:]
    return host or None


def merge_rolling_topic(
    existing_topic: str | None,
    new_hint: str | None,
    max_length: int = 240,
) -> str | None:
    """Merge a new topic hint into a rolling session topic summary.

    Preserves ``existing_topic`` when ``new_hint`` is empty so subsequent captures
    inherit context even when a screen does not repeat the main topic.
    """
    existing = clean_topic_hint(existing_topic)
    hint = clean_topic_hint(new_hint)

    if not hint:
        return existing or None
    if not existing:
        return hint[:max_length]
    if hint.lower() in existing.lower():
        return existing

    raw_segments = [clean_topic_hint(seg) for seg in existing.split(" | ")]
    segments: list[str] = []
    seen: set[str] = set()
    for seg in raw_segments:
        if seg and seg.lower() not in seen:
            seen.add(seg.lower())
            segments.append(seg)

    if hint.lower() not in seen:
        segments.append(hint)

    combined = " | ".join(segments)
    while len(combined) > max_length and len(segments) > 2:
        # Preserve the initial anchor topic (index 0) and the newest hints.
        segments.pop(1)
        combined = " | ".join(segments)

    if len(combined) > max_length:
        combined = combined[:max_length].rstrip(" |")
    return combined


class SessionTracker:
    """Tracks continuous app/window/site sessions and maintains rolling session topics."""

    def __init__(
        self,
        conn: sqlite3.Connection,
        config: SessionConfig | None = None,
    ) -> None:
        self.conn = conn
        self.config = config if config is not None else load_config().session
        self._session_domains: dict[str, str | None] = {}

    def _get_session_latest_domain(self, session_id: str) -> str | None:
        if session_id in self._session_domains:
            return self._session_domains[session_id]
        row = self.conn.execute(
            """
            SELECT source_uri FROM captures
            WHERE session_id = ? AND is_deleted = 0
            ORDER BY captured_at_ms DESC, rowid DESC
            LIMIT 1
            """,
            (session_id,),
        ).fetchone()
        domain = extract_site_domain(row["source_uri"]) if row is not None else None
        self._session_domains[session_id] = domain
        return domain

    def get_active_session(self) -> Session | None:
        """Return the most recently updated open session, if any."""
        row = self.conn.execute(
            """
            SELECT * FROM sessions
            WHERE ended_at_ms IS NULL
            ORDER BY updated_at_ms DESC
            LIMIT 1
            """
        ).fetchone()
        return Session(**dict(row)) if row is not None else None

    def close_session(self, session_id: str, ended_at_ms: int) -> bool:
        """Mark an open session as ended."""
        return update_session(
            self.conn,
            session_id,
            ended_at_ms=ended_at_ms,
            updated_at_ms=ended_at_ms,
        )

    def get_or_create_session(
        self,
        app_name: str,
        window_title: str,
        timestamp_ms: int,
        topic_hint: str | None = None,
        source_uri: str | None = None,
    ) -> Session:
        """Reuse the active session if app, browser site/domain, and timeout match; else roll over."""
        active = self.get_active_session()
        is_browser = app_name.strip().lower() in _BROWSER_APPS
        new_domain = extract_site_domain(source_uri) if is_browser else None
        clean_title = clean_topic_hint(window_title) or _normalize_text(window_title)

        if active is not None:
            gap_ms = timestamp_ms - active.updated_at_ms
            same_app = active.app_name.lower() == app_name.lower()
            within_timeout = 0 <= gap_ms <= self.config.inactivity_timeout_ms

            same_site = True
            if is_browser and same_app:
                active_domain = self._get_session_latest_domain(active.session_id)
                if active_domain is not None and new_domain is not None:
                    same_site = active_domain == new_domain
                elif active_domain != new_domain:
                    active_title_clean = clean_topic_hint(active.window_title_start).lower()
                    same_site = bool(clean_title) and active_title_clean == clean_title.lower()

            if same_app and within_timeout and same_site:
                if is_browser and new_domain is not None:
                    self._session_domains[active.session_id] = new_domain
                merged_topic = merge_rolling_topic(
                    active.session_topic,
                    topic_hint,
                    max_length=self.config.max_topic_length,
                )
                update_session(
                    self.conn,
                    active.session_id,
                    session_topic=merged_topic,
                    updated_at_ms=timestamp_ms,
                )
                refreshed = get_session(self.conn, active.session_id)
                assert refreshed is not None
                return refreshed

            self.close_session(active.session_id, ended_at_ms=active.updated_at_ms)

        initial_topic = merge_rolling_topic(
            None,
            topic_hint or clean_title,
            max_length=self.config.max_topic_length,
        )
        new_session = Session(
            session_id=f"sess_{uuid.uuid4().hex[:16]}",
            app_name=app_name,
            window_title_start=clean_title or window_title,
            started_at_ms=timestamp_ms,
            ended_at_ms=None,
            session_topic=initial_topic,
            updated_at_ms=timestamp_ms,
        )
        create_session(self.conn, new_session)
        if is_browser:
            self._session_domains[new_session.session_id] = new_domain
        return new_session

    def update_topic(
        self,
        session_id: str,
        new_hint: str,
        timestamp_ms: int | None = None,
    ) -> Session | None:
        """Merge a new topic hint into an existing session's rolling topic."""
        existing = get_session(self.conn, session_id)
        if existing is None:
            return None

        merged = merge_rolling_topic(
            existing.session_topic,
            new_hint,
            max_length=self.config.max_topic_length,
        )
        update_session(
            self.conn,
            session_id,
            session_topic=merged,
            updated_at_ms=timestamp_ms if timestamp_ms is not None else existing.updated_at_ms,
        )
        return get_session(self.conn, session_id)
