"""SQLite storage and FTS5 indexing for GhostTrace."""

from ghosttrace.storage.db import (
    connect_db,
    create_session,
    get_session,
    init_db,
    insert_capture_with_chunks,
    search_chunks_fts,
    update_session,
    upsert_session,
)

from ghosttrace.storage.indexer import (
    CaptureIndexer,
    HashProjectionEmbedder,
    IndexResult,
    TextEmbedder,
)
from ghosttrace.storage.session_tracker import SessionTracker

__all__ = [
    "CaptureIndexer",
    "HashProjectionEmbedder",
    "IndexResult",
    "SessionTracker",
    "TextEmbedder",
    "connect_db",
    "create_session",
    "get_session",
    "init_db",
    "insert_capture_with_chunks",
    "search_chunks_fts",
    "update_session",
    "upsert_session",
]
