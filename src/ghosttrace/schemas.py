"""Core domain models for GhostTrace."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel

ChunkType = Literal["visual_summary", "entities", "ui_text", "ocr_text", "topic", "open_tabs"]
PrivacyRisk = Literal["none", "low", "medium", "high"]


class Session(BaseModel):
    """Represents a continuous user activity session within an application."""

    session_id: str
    app_name: str
    window_title_start: str
    started_at_ms: int
    ended_at_ms: int | None = None
    session_topic: str | None = None
    updated_at_ms: int


class CaptureRecord(BaseModel):
    """Represents a single captured UI state (zero-disk-screenshot metadata)."""

    capture_id: str
    session_id: str
    prev_capture_id: str | None = None
    next_capture_id: str | None = None
    captured_at_ms: int
    phash_hex: str | None = None
    app_name: str
    window_title: str
    source_uri: str | None = None
    source_locator: str | None = None
    extraction_route: str
    structured_json: str | None = None
    session_topic_snap: str | None = None
    is_deleted: bool = False


class ChunkRecord(BaseModel):
    """Represents a searchable text/embedding chunk derived from a capture."""

    chunk_id: str
    capture_id: str
    session_id: str
    chunk_type: ChunkType
    chunk_index: int = 0
    content_text: str
    embedding: bytes | None = None
    embedding_dim: int | None = None
    created_at_ms: int


class PrivacyDecision(BaseModel):
    """Outcome of evaluating a frame against the privacy gate."""

    allowed: bool
    reason: str
    matched_rule: str | None = None
