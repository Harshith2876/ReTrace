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
    FastEmbedTextEmbedder,
    HashProjectionEmbedder,
    IndexResult,
    TextEmbedder,
    create_embedder,
    describe_embedder,
)
from ghosttrace.storage.session_tracker import SessionTracker

__all__ = [
    "CaptureIndexer",
    "FastEmbedTextEmbedder",
    "HashProjectionEmbedder",
    "IndexResult",
    "SessionTracker",
    "TextEmbedder",
    "connect_db",
    "create_embedder",
    "create_session",
    "describe_embedder",
    "get_session",
    "init_db",
    "insert_capture_with_chunks",
    "search_chunks_fts",
    "update_session",
    "upsert_session",
]
