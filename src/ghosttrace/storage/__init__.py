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
    attach_visual_summary,
    create_embedder,
    describe_embedder,
    extract_shopping_product_meta,
    format_product_meta_line,
    get_capture_on_demand_summary,
    get_latest_product_meta_for_uri,
    is_shopping_domain,
    save_capture_on_demand_summary,
)
from ghosttrace.storage.session_tracker import SessionTracker

__all__ = [
    "CaptureIndexer",
    "FastEmbedTextEmbedder",
    "HashProjectionEmbedder",
    "IndexResult",
    "SessionTracker",
    "TextEmbedder",
    "attach_visual_summary",
    "connect_db",
    "create_embedder",
    "create_session",
    "describe_embedder",
    "extract_shopping_product_meta",
    "format_product_meta_line",
    "get_capture_on_demand_summary",
    "get_latest_product_meta_for_uri",
    "get_session",
    "init_db",
    "insert_capture_with_chunks",
    "is_shopping_domain",
    "save_capture_on_demand_summary",
    "search_chunks_fts",
    "update_session",
    "upsert_session",
]
