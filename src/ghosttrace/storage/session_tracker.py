"""Continuous application session tracking and rolling topic maintenance."""

from __future__ import annotations

import sqlite3
import uuid

from ghosttrace.config import SessionConfig, load_config
from ghosttrace.schemas import Session
from ghosttrace.storage.db import create_session, get_session, update_session


def _normalize_text(value: str | None) -> str:
    if not value:
        return ""
    return " ".join(value.split()).strip()


def merge_rolling_topic(
    existing_topic: str | None,
    new_hint: str | None,
    max_length: int = 240,
) -> str | None:
    """Merge a new topic hint into a rolling session topic summary.

    Preserves ``existing_topic`` when ``new_hint`` is empty so subsequent captures
    inherit context even when a screen does not repeat the main topic.
    """
    existing = _normalize_text(existing_topic)
    hint = _normalize_text(new_hint)

    if not hint:
        return existing or None
    if not existing:
        return hint[:max_length]
    if hint.lower() in existing.lower():
        return existing

    segments = [seg.strip() for seg in existing.split(" | ") if seg.strip()]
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
    """Tracks continuous app/window sessions and maintains rolling session topics."""

    def __init__(
        self,
        conn: sqlite3.Connection,
        config: SessionConfig | None = None,
    ) -> None:
        self.conn = conn
        self.config = config if config is not None else load_config().session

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
    ) -> Session:
        """Reuse the active session if app and timeout match; otherwise roll over."""
        active = self.get_active_session()

        if active is not None:
            gap_ms = timestamp_ms - active.updated_at_ms
            same_app = active.app_name.lower() == app_name.lower()
            within_timeout = 0 <= gap_ms <= self.config.inactivity_timeout_ms

            if same_app and within_timeout:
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
            topic_hint or window_title,
            max_length=self.config.max_topic_length,
        )
        new_session = Session(
            session_id=f"sess_{uuid.uuid4().hex[:16]}",
            app_name=app_name,
            window_title_start=window_title,
            started_at_ms=timestamp_ms,
            ended_at_ms=None,
            session_topic=initial_topic,
            updated_at_ms=timestamp_ms,
        )
        create_session(self.conn, new_session)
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
