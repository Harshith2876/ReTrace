"""Unit tests for hybrid BM25 + vector search, RRF fusion, hydration, and temporal expansion."""

from __future__ import annotations

import pytest

from ghosttrace.config import IndexingConfig, RecallConfig
from ghosttrace.recall.hybrid_search import HybridSearcher
from ghosttrace.schemas import CaptureRecord
from ghosttrace.storage.db import init_db
from ghosttrace.storage.indexer import CaptureIndexer
from ghosttrace.storage.session_tracker import SessionTracker


class _SynonymTestEmbedder:
    """Deterministic stub embedder mapping synonyms to identical vectors."""

    @property
    def dim(self) -> int:
        return 3

    def embed(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for text in texts:
            lower = text.lower()
            if "automobile" in lower or "car" in lower or "vehicle" in lower:
                vectors.append([1.0, 0.0, 0.0])
            elif "database" in lower or "sqlite" in lower:
                vectors.append([0.0, 1.0, 0.0])
            else:
                vectors.append([0.0, 0.0, 1.0])
        return vectors


def test_exact_keyword_recall_and_parent_hydration(tmp_path) -> None:
    conn = init_db(tmp_path / "bm25_recall.sqlite3")
    try:
        tracker = SessionTracker(conn)
        indexer = CaptureIndexer(conn, config=IndexingConfig(embedding_dim=64))
        t0 = 1_700_000_000_000
        sess = tracker.get_or_create_session(
            "WindowsTerminal.exe", "PowerShell", t0, topic_hint="Debugging SQLite locks"
        )

        cap = CaptureRecord(
            capture_id="cap_err",
            session_id=sess.session_id,
            captured_at_ms=t0,
            app_name="WindowsTerminal.exe",
            window_title="PowerShell",
            source_uri="file:///d:/traceback/logs/run.log",
            source_locator="line:42",
            extraction_route="uia",
            session_topic_snap=sess.session_topic,
        )
        indexer.index_capture(
            cap,
            ocr_text="Encountered ERR_SQLITE_BUSY_SNAPSHOT during concurrent write",
        )

        searcher = HybridSearcher(conn, embedder=indexer.embedder)
        hits = searcher.search("ERR_SQLITE_BUSY_SNAPSHOT")
        assert len(hits) == 1
        hit = hits[0]
        assert hit.capture.capture_id == "cap_err"
        assert hit.capture.source_uri == "file:///d:/traceback/logs/run.log"
        assert hit.capture.source_locator == "line:42"
        assert hit.capture.session_topic_snap == "Debugging SQLite locks"
        assert hit.matched_chunks[0].bm25_rank == 1
    finally:
        conn.close()


def test_semantic_synonym_recall_without_keyword_overlap(tmp_path) -> None:
    conn = init_db(tmp_path / "semantic_recall.sqlite3")
    try:
        embedder = _SynonymTestEmbedder()
        tracker = SessionTracker(conn)
        indexer = CaptureIndexer(conn, embedder=embedder)
        t0 = 1_700_000_000_000
        sess = tracker.get_or_create_session("chrome.exe", "Browser", t0)

        indexer.index_capture(
            CaptureRecord(
                capture_id="cap_car",
                session_id=sess.session_id,
                captured_at_ms=t0,
                app_name="chrome.exe",
                window_title="Maintenance",
                source_uri="https://example.com/car-guide",
                extraction_route="vlm",
            ),
            visual_summary="Inspecting car maintenance schedule",
            skip_duplicates=False,
        )
        indexer.index_capture(
            CaptureRecord(
                capture_id="cap_db",
                session_id=sess.session_id,
                captured_at_ms=t0 + 1_000,
                app_name="chrome.exe",
                window_title="SQLite",
                source_uri="https://sqlite.org",
                extraction_route="vlm",
            ),
            visual_summary="Reading sqlite schema documentation",
            skip_duplicates=False,
        )

        searcher = HybridSearcher(conn, embedder=embedder)
        # Query uses "automobile", which has zero BM25 overlap with "car"
        hits = searcher.search("automobile")
        assert len(hits) == 1
        assert hits[0].capture.capture_id == "cap_car"
        assert hits[0].matched_chunks[0].bm25_rank is None
        assert hits[0].matched_chunks[0].vector_rank == 1
    finally:
        conn.close()


def test_rrf_fusion_boosts_dual_match_and_temporal_expansion(tmp_path) -> None:
    conn = init_db(tmp_path / "rrf_neighbors.sqlite3")
    try:
        embedder = _SynonymTestEmbedder()
        tracker = SessionTracker(conn)
        indexer = CaptureIndexer(conn, embedder=embedder)
        t0 = 1_700_000_000_000
        sess = tracker.get_or_create_session("Code.exe", "Editor", t0, topic_hint="Backend work")

        # 3-step temporal chain: cap_prev -> cap_mid -> cap_next
        indexer.index_capture(
            CaptureRecord(
                capture_id="cap_prev",
                session_id=sess.session_id,
                captured_at_ms=t0,
                app_name="Code.exe",
                window_title="step1.py",
                extraction_route="uia",
            ),
            visual_summary="Opening project workspace",
            skip_duplicates=False,
        )
        indexer.index_capture(
            CaptureRecord(
                capture_id="cap_mid",
                session_id=sess.session_id,
                captured_at_ms=t0 + 1_000,
                app_name="Code.exe",
                window_title="step2.py",
                extraction_route="uia",
            ),
            visual_summary="Configuring sqlite database connection pool",
            skip_duplicates=False,
        )
        indexer.index_capture(
            CaptureRecord(
                capture_id="cap_next",
                session_id=sess.session_id,
                captured_at_ms=t0 + 2_000,
                app_name="Code.exe",
                window_title="step3.py",
                extraction_route="uia",
            ),
            visual_summary="Running migration tests",
            skip_duplicates=False,
        )

        searcher = HybridSearcher(
            conn,
            embedder=embedder,
            config=RecallConfig(rrf_k=60, bm25_top_k=10, vector_top_k=10, default_limit=5),
        )

        hits_expanded = searcher.search("sqlite", expand_neighbors=True)
        assert len(hits_expanded) == 1
        hit = hits_expanded[0]
        assert hit.capture.capture_id == "cap_mid"
        assert hit.matched_chunks[0].bm25_rank == 1
        assert hit.matched_chunks[0].vector_rank == 1
        assert hit.rrf_score == pytest.approx(2.35 / 61.0)
        assert hit.prev_capture is not None
        assert hit.prev_capture.capture_id == "cap_prev"
        assert hit.next_capture is not None
        assert hit.next_capture.capture_id == "cap_next"

        hits_unexpanded = searcher.search("sqlite", expand_neighbors=False)
        assert len(hits_unexpanded) == 1
        assert hits_unexpanded[0].prev_capture is None
        assert hits_unexpanded[0].next_capture is None
    finally:
        conn.close()


def test_deduplication_and_weak_match_filtering(tmp_path) -> None:
    conn = init_db(tmp_path / "dedup_recall.sqlite3")
    try:
        tracker = SessionTracker(conn)
        indexer = CaptureIndexer(conn, config=IndexingConfig(embedding_dim=64))
        t0 = 1_700_000_000_000
        sess = tracker.get_or_create_session("chrome.exe", "Myntra Shirt", t0)

        # Two captures of the exact same (window_title, source_uri)
        for i in range(2):
            indexer.index_capture(
                CaptureRecord(
                    capture_id=f"cap_dup_{i}",
                    session_id=sess.session_id,
                    captured_at_ms=t0 + i * 2_000,
                    app_name="chrome.exe",
                    window_title="Roadster Casual Shirt - Myntra",
                    source_uri="https://www.myntra.com/shirts/roadster/123",
                    extraction_route="uia",
                ),
                ui_text=f"Roadster Men Navy Blue Checked Casual Shirt variant {i}",
                skip_duplicates=False,
            )

        # One distinct page
        indexer.index_capture(
            CaptureRecord(
                capture_id="cap_other",
                session_id=sess.session_id,
                captured_at_ms=t0 + 5_000,
                app_name="chrome.exe",
                window_title="Roadster Jeans - Myntra",
                source_uri="https://www.myntra.com/jeans/roadster/456",
                extraction_route="uia",
            ),
            ui_text="Roadster Men Blue Denim Jeans",
            skip_duplicates=False,
        )

        searcher = HybridSearcher(
            conn,
            embedder=indexer.embedder,
            config=RecallConfig(min_semantic_score=0.28),
        )
        hits = searcher.search("Roadster")
        # Duplicate (window_title, source_uri) collapses to 1 hit, plus 1 distinct page = 2 hits
        assert len(hits) == 2
        assert hits[0].match_quality == "exact"

        # Query with zero keyword overlap and low cosine similarity returns empty instead of weak noise
        assert searcher.search("zzzzunlikelyunrelatedtoken999") == []
    finally:
        conn.close()
