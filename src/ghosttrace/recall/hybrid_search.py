"""Hybrid RAG search combining SQLite FTS5 BM25, cosine vector similarity, RRF, and temporal expansion."""

from __future__ import annotations

import re
import sqlite3
import threading
from collections import defaultdict
from dataclasses import dataclass
from typing import Literal

import numpy as np
from pydantic import BaseModel, Field

from ghosttrace.config import IndexingConfig, RecallConfig, load_config
from ghosttrace.recall.query_parser import QueryPlan, parse_query_plan
from ghosttrace.recall.temporal_search import (
    ParsedTemporalQuery,
    TemporalAnchorInfo,
    TemporalOccurrence,
    TemporalReferenceInfo,
    TemporalRelation,
    clean_timeline_title,
    cluster_reference_occurrences,
    compute_app_cue_boost,
    extract_time_filter,
    format_reference_label,
    format_relative_delta,
    format_short_clock,
    format_short_reference_label,
    format_unsigned_delta,
    friendly_app_label,
    list_around_cursor_page,
    next_temporal_window_minutes,
    parse_temporal_query,
)
from ghosttrace.schemas import CaptureRecord, ChunkType
from ghosttrace.storage.db import get_known_sources, list_timeline_cursor, search_chunks_fts
from ghosttrace.storage.indexer import (
    TextEmbedder,
    create_embedder,
)

RetrievalMode = Literal["hybrid", "bm25", "dense"]
_HYBRID_DENSE_WEIGHT = 1.35


def _sanitize_fts_query(query: str) -> str:
    """Convert a natural-language query into a safe FTS5 prefix OR query."""
    tokens = re.findall(r"[A-Za-z0-9_]+", query)
    if not tokens:
        return ""
    return " OR ".join(f'"{tok}"*' if len(tok) >= 3 else f'"{tok}"' for tok in tokens)


_LEGACY_NOISE_SQL = (
    "AND LOWER(TRIM(cap.window_title)) NOT IN ('program manager', 'task switching') "
    "AND NOT (LOWER(TRIM(cap.app_name)) = 'explorer.exe' AND TRIM(cap.window_title) = '')"
)
_BROWSER_APPS = frozenset({"chrome.exe", "msedge.exe", "brave.exe", "firefox.exe", "opera.exe"})


def _is_legacy_shell_capture(capture: CaptureRecord) -> bool:
    title_lower = (capture.window_title or "").strip().lower()
    app_lower = (capture.app_name or "").strip().lower()
    if title_lower in {"program manager", "task switching"}:
        return True
    if app_lower == "explorer.exe" and not title_lower:
        return True
    return False


def clean_snippet(text: str, max_chars: int = 220) -> str:
    """Collapse repeated whitespace/newlines and trim cleanly at word boundaries."""
    collapsed = " ".join((text or "").split()).strip()
    if len(collapsed) <= max_chars:
        return collapsed
    cutoff = collapsed.rfind(" ", 0, max_chars - 3)
    if cutoff <= 0:
        cutoff = max_chars - 3
    return collapsed[:cutoff].rstrip(" ,;:-") + "..."


class MatchedChunk(BaseModel):
    """Lightweight representation of a matched child chunk."""

    chunk_id: str
    chunk_type: ChunkType
    content_text: str
    bm25_rank: int | None = None
    vector_rank: int | None = None
    vector_score: float | None = None
    rrf_score: float


class SearchHit(BaseModel):
    """Hydrated parent capture result with RRF score and optional temporal neighbors."""

    capture: CaptureRecord
    rrf_score: float
    match_quality: Literal["exact", "semantic", "weak"] = "weak"
    snippet: str = ""
    matched_chunks: list[MatchedChunk] = Field(default_factory=list)
    prev_capture: CaptureRecord | None = None
    next_capture: CaptureRecord | None = None
    temporal_anchor: TemporalReferenceInfo | None = None

    @property
    def temporal_reference(self) -> TemporalReferenceInfo | None:
        return self.temporal_anchor


class SearchResult(BaseModel):
    """Structured search response carrying ranked hits plus temporal window metadata."""

    hits: list[SearchHit] = Field(default_factory=list)
    temporal_reference: TemporalReferenceInfo | None = None
    occurrences: list[TemporalOccurrence] = Field(default_factory=list)
    active_occurrence_id: str | None = None
    window_minutes: int | None = None
    next_window_minutes: int | None = None
    is_temporal: bool = False
    is_targeted_temporal: bool = False
    query_plan: QueryPlan | None = None


@dataclass
class _VectorIndexCache:
    """In-memory L2-normalized embedding matrix and parallel metadata arrays."""

    dim: int
    db_total_chunks: int
    db_max_rowid: int
    db_active_captures: int
    matrix: np.ndarray
    chunk_ids: np.ndarray
    capture_ids: np.ndarray
    chunk_types: np.ndarray
    content_texts: list[str]
    captured_at_ms: np.ndarray
    app_names: np.ndarray
    source_uris: np.ndarray
    is_deleted: np.ndarray


class HybridSearcher:
    """Executes BM25 + vector similarity search fused via Reciprocal Rank Fusion."""

    def __init__(
        self,
        conn: sqlite3.Connection,
        embedder: TextEmbedder | None = None,
        config: RecallConfig | None = None,
        indexing_config: IndexingConfig | None = None,
    ) -> None:
        self.conn = conn
        full_cfg = load_config() if (config is None or (embedder is None and indexing_config is None)) else None
        self.config = config if config is not None else full_cfg.recall  # type: ignore[union-attr]
        if embedder is not None:
            self.embedder: TextEmbedder = embedder
        else:
            idx_cfg = indexing_config if indexing_config is not None else full_cfg.indexing  # type: ignore[union-attr]
            self.embedder = create_embedder(idx_cfg)
        self.last_temporal_anchor: TemporalReferenceInfo | None = None
        self.last_temporal_reference: TemporalReferenceInfo | None = None
        self.last_window_minutes: int | None = None
        self.last_next_window_minutes: int | None = None
        self._vector_cache: _VectorIndexCache | None = None
        self._vector_cache_lock = threading.Lock()

    def _get_or_build_vector_cache(self, expected_dim: int) -> _VectorIndexCache:
        """Build or reuse the contiguous L2-normalized NumPy vector matrix cache."""
        row_stats = self.conn.execute(
            "SELECT COUNT(*) AS cnt, COALESCE(MAX(rowid), 0) AS max_rid FROM chunks"
        ).fetchone()
        cap_stats = self.conn.execute(
            "SELECT COUNT(*) AS cnt FROM captures WHERE is_deleted = 0"
        ).fetchone()
        total_chunks = int(row_stats["cnt"]) if row_stats is not None else 0
        max_rowid = int(row_stats["max_rid"]) if row_stats is not None else 0
        active_captures = int(cap_stats["cnt"]) if cap_stats is not None else 0

        with self._vector_cache_lock:
            cached = self._vector_cache
            if (
                cached is not None
                and cached.dim == expected_dim
                and cached.db_total_chunks == total_chunks
                and cached.db_max_rowid == max_rowid
                and cached.db_active_captures == active_captures
            ):
                return cached

            rows = self.conn.execute(
                f"""
                SELECT
                    c.chunk_id,
                    c.capture_id,
                    c.chunk_type,
                    c.content_text,
                    c.embedding,
                    c.embedding_dim,
                    cap.captured_at_ms,
                    LOWER(cap.app_name) AS app_name,
                    LOWER(COALESCE(cap.source_uri, '')) AS source_uri,
                    cap.is_deleted
                FROM chunks AS c
                JOIN captures AS cap ON cap.capture_id = c.capture_id
                WHERE c.embedding IS NOT NULL
                {_LEGACY_NOISE_SQL}
                """
            ).fetchall()

            expected_bytes = expected_dim * 4
            blobs: list[bytes] = []
            c_ids: list[str] = []
            cap_ids: list[str] = []
            c_types: list[ChunkType] = []
            c_texts: list[str] = []
            ts_list: list[int] = []
            apps: list[str] = []
            uris: list[str] = []
            deleted_list: list[bool] = []

            for row in rows:
                stored_dim = row["embedding_dim"]
                if stored_dim is not None and stored_dim != expected_dim:
                    continue
                blob = row["embedding"]
                if not blob or len(blob) != expected_bytes:
                    continue
                blobs.append(blob)
                c_ids.append(str(row["chunk_id"]))
                cap_ids.append(str(row["capture_id"]))
                c_types.append(row["chunk_type"])
                c_texts.append(str(row["content_text"] or ""))
                ts_list.append(int(row["captured_at_ms"]))
                apps.append(str(row["app_name"] or ""))
                uris.append(str(row["source_uri"] or ""))
                deleted_list.append(bool(row["is_deleted"]))

            if blobs:
                raw_bytes = b"".join(blobs)
                matrix = np.array(
                    np.frombuffer(raw_bytes, dtype="<f4").reshape(len(blobs), expected_dim),
                    dtype=np.float32,
                    copy=True,
                )
                norms = np.linalg.norm(matrix, axis=1, keepdims=True)
                norms[norms == 0.0] = 1.0
                matrix /= norms
            else:
                matrix = np.empty((0, expected_dim), dtype=np.float32)

            new_cache = _VectorIndexCache(
                dim=expected_dim,
                db_total_chunks=total_chunks,
                db_max_rowid=max_rowid,
                db_active_captures=active_captures,
                matrix=matrix,
                chunk_ids=np.array(c_ids, dtype=object),
                capture_ids=np.array(cap_ids, dtype=object),
                chunk_types=np.array(c_types, dtype=object),
                content_texts=c_texts,
                captured_at_ms=np.array(ts_list, dtype=np.int64),
                app_names=np.array(apps, dtype=object),
                source_uris=np.array(uris, dtype=object),
                is_deleted=np.array(deleted_list, dtype=bool),
            )
            self._vector_cache = new_cache
            return new_cache

    def _vector_search(
        self,
        query: str,
        *,
        limit: int,
        include_deleted: bool = False,
        capture_ids: set[str] | None = None,
        min_ts_ms: int | None = None,
        max_ts_ms: int | None = None,
        exclude_capture_id: str | None = None,
        app_name: str | None = None,
        domain_filter: str | None = None,
    ) -> list[tuple[str, str, ChunkType, str, float]]:
        """Return [(chunk_id, capture_id, chunk_type, content_text, cosine_score)] sorted desc."""
        if limit <= 0:
            return []
        if capture_ids is not None and not capture_ids:
            return []

        query_vecs = self.embedder.embed([query])
        if not query_vecs or not query_vecs[0]:
            return []
        q_arr = np.asarray(query_vecs[0], dtype=np.float32)
        q_norm = float(np.linalg.norm(q_arr))
        if q_norm == 0.0:
            return []
        q_arr = q_arr / q_norm
        expected_dim = int(q_arr.shape[0])

        cache = self._get_or_build_vector_cache(expected_dim)
        total_rows = int(cache.matrix.shape[0])
        if total_rows == 0:
            return []

        mask = np.ones(total_rows, dtype=bool)
        needs_filter = False
        if not include_deleted and bool(np.any(cache.is_deleted)):
            mask &= ~cache.is_deleted
            needs_filter = True
        if capture_ids is not None:
            mask &= np.isin(cache.capture_ids, list(capture_ids))
            needs_filter = True
        if min_ts_ms is not None:
            mask &= cache.captured_at_ms >= min_ts_ms
            needs_filter = True
        if max_ts_ms is not None:
            mask &= cache.captured_at_ms <= max_ts_ms
            needs_filter = True
        if exclude_capture_id is not None:
            mask &= cache.capture_ids != exclude_capture_id
            needs_filter = True
        if app_name and app_name.strip():
            mask &= cache.app_names == app_name.strip().lower()
            needs_filter = True
        if domain_filter and domain_filter.strip():
            dom = domain_filter.strip().lower()
            mask &= np.fromiter(
                (dom in u for u in cache.source_uris),
                dtype=bool,
                count=total_rows,
            )
            needs_filter = True

        if needs_filter:
            filtered_indices = np.flatnonzero(mask)
            if filtered_indices.size == 0:
                return []
            scores = cache.matrix[filtered_indices] @ q_arr
        else:
            filtered_indices = None
            scores = cache.matrix @ q_arr

        n_cand = int(scores.shape[0])
        if n_cand == 0:
            return []
        k = min(limit, n_cand)
        if k < n_cand:
            top_local = np.argpartition(scores, -k)[-k:]
        else:
            top_local = np.arange(n_cand)

        top_local = top_local[scores[top_local] > 0.0]
        if top_local.size == 0:
            return []
        order = top_local[np.argsort(scores[top_local])[::-1]]

        win_global = (
            filtered_indices[order] if filtered_indices is not None else order
        )
        results: list[tuple[str, str, ChunkType, str, float]] = []
        for local_pos, g_idx_val in enumerate(win_global):
            g_idx = int(g_idx_val)
            results.append(
                (
                    str(cache.chunk_ids[g_idx]),
                    str(cache.capture_ids[g_idx]),
                    cache.chunk_types[g_idx],
                    cache.content_texts[g_idx],
                    float(scores[int(order[local_pos])]),
                )
            )
        return results

    def _like_search(
        self,
        query: str,
        *,
        limit: int,
        include_deleted: bool = False,
        capture_ids: set[str] | None = None,
        min_ts_ms: int | None = None,
        max_ts_ms: int | None = None,
        exclude_capture_id: str | None = None,
        app_name: str | None = None,
        domain_filter: str | None = None,
    ) -> list[tuple[str, str, ChunkType, str]]:
        """Substring fallback across app_name, window_title, and chunk content_text."""
        tokens = [tok.lower() for tok in re.findall(r"[A-Za-z0-9_]+", query) if tok]
        if not tokens:
            return []

        deleted_filter = "" if include_deleted else "AND cap.is_deleted = 0"
        clauses: list[str] = []
        params: list[object] = []
        for tok in tokens:
            pat = f"%{tok}%"
            clauses.append(
                "(LOWER(cap.app_name) LIKE ? OR LOWER(cap.window_title) LIKE ? OR LOWER(c.content_text) LIKE ?)"
            )
            params.extend([pat, pat, pat])

        extra_clauses: list[str] = []
        if capture_ids is not None:
            if not capture_ids:
                return []
            placeholders = ",".join("?" for _ in capture_ids)
            extra_clauses.append(f"AND c.capture_id IN ({placeholders})")
            params.extend(capture_ids)
        if min_ts_ms is not None:
            extra_clauses.append("AND cap.captured_at_ms >= ?")
            params.append(min_ts_ms)
        if max_ts_ms is not None:
            extra_clauses.append("AND cap.captured_at_ms <= ?")
            params.append(max_ts_ms)
        if exclude_capture_id is not None:
            extra_clauses.append("AND cap.capture_id != ?")
            params.append(exclude_capture_id)
        if app_name and app_name.strip():
            extra_clauses.append("AND LOWER(cap.app_name) = ?")
            params.append(app_name.strip().lower())
        if domain_filter and domain_filter.strip():
            extra_clauses.append("AND LOWER(COALESCE(cap.source_uri, '')) LIKE ?")
            params.append(f"%{domain_filter.strip().lower()}%")

        where_tokens = " OR ".join(clauses)
        extra_sql = " ".join(extra_clauses)
        rows = self.conn.execute(
            f"""
            SELECT
                c.chunk_id,
                c.capture_id,
                c.chunk_type,
                c.content_text
            FROM chunks AS c
            JOIN captures AS cap ON cap.capture_id = c.capture_id
            WHERE ({where_tokens})
            {deleted_filter}
            {_LEGACY_NOISE_SQL}
            {extra_sql}
            ORDER BY cap.captured_at_ms DESC, c.chunk_index ASC
            LIMIT ?
            """,
            (*params, limit),
        ).fetchall()
        return [
            (row["chunk_id"], row["capture_id"], row["chunk_type"], row["content_text"])
            for row in rows
        ]

    def _fetch_capture(
        self,
        capture_id: str | None,
        *,
        include_deleted: bool = False,
    ) -> CaptureRecord | None:
        if not capture_id:
            return None
        deleted_filter = "" if include_deleted else "AND is_deleted = 0"
        row = self.conn.execute(
            f"SELECT * FROM captures WHERE capture_id = ? {deleted_filter}",
            (capture_id,),
        ).fetchone()
        if row is None:
            return None
        data = dict(row)
        data["is_deleted"] = bool(data["is_deleted"])
        return CaptureRecord(**data)

    def search(
        self,
        query: str,
        *,
        limit: int | None = None,
        max_results: int = 30,
        window_minutes: int = 30,
        app_name: str | None = None,
        domain_filter: str | None = None,
        expand_neighbors: bool = True,
        include_deleted: bool = False,
        enable_temporal: bool = True,
        now_ms: int | None = None,
        min_ts_ms: int | None = None,
        max_ts_ms: int | None = None,
        dismissed_filters: set[str] | None = None,
        selected_occurrence_id: str | None = None,
        retrieval_mode: RetrievalMode = "hybrid",
    ) -> list[SearchHit]:
        """Run relational temporal search (when applicable) or hybrid BM25 + vector search."""
        return self.search_with_metadata(
            query,
            limit=limit,
            max_results=max_results,
            window_minutes=window_minutes,
            app_name=app_name,
            domain_filter=domain_filter,
            expand_neighbors=expand_neighbors,
            include_deleted=include_deleted,
            enable_temporal=enable_temporal,
            now_ms=now_ms,
            min_ts_ms=min_ts_ms,
            max_ts_ms=max_ts_ms,
            dismissed_filters=dismissed_filters,
            selected_occurrence_id=selected_occurrence_id,
            retrieval_mode=retrieval_mode,
        ).hits

    def _pure_filter_fast_path(
        self,
        *,
        limit: int,
        app_name: str | None,
        domain_filter: str | None,
        min_ts_ms: int | None,
        max_ts_ms: int | None,
        expand_neighbors: bool,
        include_deleted: bool,
    ) -> list[SearchHit]:
        """Execute O(log N) keyset timeline query when no keyword/vector terms exist."""
        page = list_timeline_cursor(
            self.conn,
            app_name=app_name,
            domain_filter=domain_filter,
            min_captured_at_ms=min_ts_ms,
            max_captured_at_ms=max_ts_ms,
            limit=limit,
            collapse_consecutive=True,
        )
        hits: list[SearchHit] = []
        for idx, cap in enumerate(page.items):
            chunks = self._fetch_primary_chunks_for_capture(cap.capture_id)
            prev_cap = (
                self._fetch_capture(cap.prev_capture_id, include_deleted=include_deleted)
                if expand_neighbors
                else None
            )
            next_cap = (
                self._fetch_capture(cap.next_capture_id, include_deleted=include_deleted)
                if expand_neighbors
                else None
            )
            snippet_text = (
                clean_snippet(chunks[0].content_text)
                if chunks
                else clean_snippet(cap.window_title)
            )
            hits.append(
                SearchHit(
                    capture=cap,
                    rrf_score=1.0 / (1.0 + idx),
                    match_quality="exact",
                    snippet=snippet_text,
                    matched_chunks=chunks,
                    prev_capture=prev_cap,
                    next_capture=next_cap,
                )
            )
        return hits

    def search_with_metadata(
        self,
        query: str,
        *,
        limit: int | None = None,
        max_results: int = 30,
        window_minutes: int = 30,
        app_name: str | None = None,
        domain_filter: str | None = None,
        expand_neighbors: bool = True,
        include_deleted: bool = False,
        enable_temporal: bool = True,
        now_ms: int | None = None,
        min_ts_ms: int | None = None,
        max_ts_ms: int | None = None,
        dismissed_filters: set[str] | None = None,
        selected_occurrence_id: str | None = None,
        retrieval_mode: RetrievalMode = "hybrid",
    ) -> SearchResult:
        """Run relational temporal, pure-filter chronological, or SQL-prefiltered hybrid search."""
        if retrieval_mode not in {"hybrid", "bm25", "dense"}:
            raise ValueError(f"Unsupported retrieval_mode: {retrieval_mode!r}")

        cleaned = query.strip()
        self.last_temporal_anchor = None
        self.last_temporal_reference = None
        self.last_window_minutes = None
        self.last_next_window_minutes = None
        if not cleaned:
            return SearchResult()

        top_limit = limit if limit is not None else max_results
        known_apps, known_domains = get_known_sources(self.conn)
        plan = parse_query_plan(
            cleaned,
            now_ms=now_ms,
            dismissed_filters=dismissed_filters,
            known_apps=known_apps,
            known_domains=known_domains,
        )
        effective_app = app_name if (app_name and app_name.strip()) else plan.app_filter
        effective_domain = domain_filter if (domain_filter and domain_filter.strip()) else plan.domain_filter
        effective_min_ts = min_ts_ms if min_ts_ms is not None else plan.min_captured_at_ms
        effective_max_ts = max_ts_ms if max_ts_ms is not None else plan.max_captured_at_ms

        if enable_temporal and plan.temporal_relation is not None:
            temporal_result = self._temporal_relational_search(
                plan.temporal_relation,
                limit=top_limit,
                window_minutes=window_minutes,
                app_name=effective_app,
                domain_filter=effective_domain,
                min_ts_ms=effective_min_ts,
                max_ts_ms=effective_max_ts,
                expand_neighbors=expand_neighbors,
                include_deleted=include_deleted,
                selected_occurrence_id=selected_occurrence_id,
                retrieval_mode=retrieval_mode,
            )
            if temporal_result is not None:
                self.last_temporal_reference = temporal_result.temporal_reference
                self.last_temporal_anchor = temporal_result.temporal_reference
                self.last_window_minutes = temporal_result.window_minutes
                self.last_next_window_minutes = temporal_result.next_window_minutes
                return temporal_result.model_copy(update={"query_plan": plan})

        has_any_filter = (
            effective_min_ts is not None
            or effective_max_ts is not None
            or (effective_app is not None and bool(effective_app.strip()))
            or (effective_domain is not None and bool(effective_domain.strip()))
        )

        # Pure-filter chronological fast path (zero BM25 / zero FastEmbed)
        if not plan.fts_query and not plan.vector_query:
            if not has_any_filter:
                return SearchResult(hits=[], query_plan=plan)
            hits = self._pure_filter_fast_path(
                limit=top_limit,
                app_name=effective_app,
                domain_filter=effective_domain,
                min_ts_ms=effective_min_ts,
                max_ts_ms=effective_max_ts,
                expand_neighbors=expand_neighbors,
                include_deleted=include_deleted,
            )
            return SearchResult(hits=hits, query_plan=plan)

        hits = self._standard_search(
            plan.fts_query,
            vector_query=plan.vector_query or plan.fts_query,
            limit=top_limit,
            app_name=effective_app,
            domain_filter=effective_domain,
            expand_neighbors=expand_neighbors,
            include_deleted=include_deleted,
            min_ts_ms=effective_min_ts,
            max_ts_ms=effective_max_ts,
            browser_hint=plan.browser_hint,
            sort_by=plan.sort_by,
            retrieval_mode=retrieval_mode,
        )
        return SearchResult(hits=hits, query_plan=plan)

    def _standard_search(
        self,
        cleaned: str,
        *,
        limit: int,
        vector_query: str | None = None,
        app_name: str | None = None,
        domain_filter: str | None = None,
        expand_neighbors: bool = True,
        include_deleted: bool = False,
        app_cue_query: str | None = None,
        min_ts_ms: int | None = None,
        max_ts_ms: int | None = None,
        browser_hint: bool = False,
        sort_by: Literal["relevance", "recency"] = "relevance",
        dedup_pages: bool = True,
        retrieval_mode: RetrievalMode = "hybrid",
    ) -> list[SearchHit]:
        top_limit = limit
        k = self.config.rrf_k
        bm25_pool = max(self.config.bm25_top_k, top_limit * 3)
        vector_pool = max(self.config.vector_top_k, top_limit * 3)
        use_bm25 = retrieval_mode in {"hybrid", "bm25"}
        use_dense = retrieval_mode in {"hybrid", "dense"}
        use_like = retrieval_mode == "hybrid"

        vec_text = (vector_query if vector_query is not None else cleaned).strip()
        fts_query = _sanitize_fts_query(cleaned)
        bm25_rows = (
            search_chunks_fts(
                self.conn,
                fts_query,
                limit=bm25_pool,
                include_deleted=include_deleted,
                min_ts_ms=min_ts_ms,
                max_ts_ms=max_ts_ms,
                app_name=app_name,
                domain_filter=domain_filter,
            )
            if (use_bm25 and fts_query)
            else []
        )
        vec_rows = (
            self._vector_search(
                vec_text,
                limit=vector_pool,
                include_deleted=include_deleted,
                min_ts_ms=min_ts_ms,
                max_ts_ms=max_ts_ms,
                app_name=app_name,
                domain_filter=domain_filter,
            )
            if (use_dense and vec_text)
            else []
        )
        has_qualifying_vec = any(
            row[4] >= self.config.min_semantic_score for row in vec_rows
        )
        like_rows = (
            self._like_search(
                cleaned,
                limit=bm25_pool,
                include_deleted=include_deleted,
                min_ts_ms=min_ts_ms,
                max_ts_ms=max_ts_ms,
                app_name=app_name,
                domain_filter=domain_filter,
            )
            if (use_like and cleaned and not bm25_rows and not has_qualifying_vec)
            else []
        )

        chunk_meta: dict[str, dict] = {}
        bm25_ranks: dict[str, int] = {}
        vec_ranks: dict[str, int] = {}
        like_ranks: dict[str, int] = {}
        vec_scores: dict[str, float] = {}

        for rank, row in enumerate(bm25_rows, start=1):
            cid = row["chunk_id"]
            bm25_ranks[cid] = rank
            chunk_meta[cid] = {
                "capture_id": row["capture_id"],
                "chunk_type": row["chunk_type"],
                "content_text": row["content_text"],
            }

        for rank, (cid, cap_id, chunk_type, content_text, sim) in enumerate(vec_rows, start=1):
            vec_ranks[cid] = rank
            vec_scores[cid] = sim
            chunk_meta.setdefault(
                cid,
                {
                    "capture_id": cap_id,
                    "chunk_type": chunk_type,
                    "content_text": content_text,
                },
            )

        for rank, (cid, cap_id, chunk_type, content_text) in enumerate(like_rows, start=1):
            like_ranks[cid] = rank
            chunk_meta.setdefault(
                cid,
                {
                    "capture_id": cap_id,
                    "chunk_type": chunk_type,
                    "content_text": content_text,
                },
            )

        if not chunk_meta:
            return []

        capture_chunks: dict[str, list[MatchedChunk]] = defaultdict(list)
        capture_best_score: dict[str, float] = {}
        capture_has_keyword: dict[str, bool] = defaultdict(bool)
        capture_max_vec: dict[str, float] = defaultdict(float)

        dense_weight = _HYBRID_DENSE_WEIGHT if retrieval_mode == "hybrid" else 1.0
        for cid, meta in chunk_meta.items():
            r_bm25 = bm25_ranks.get(cid)
            r_vec = vec_ranks.get(cid)
            r_like = like_ranks.get(cid)
            v_score = vec_scores.get(cid)
            rrf_score = (1.0 / (k + r_bm25) if r_bm25 is not None else 0.0) + (
                dense_weight / (k + r_vec) if r_vec is not None else 0.0
            )
            if r_bm25 is None and r_vec is None and r_like is not None:
                rrf_score = 1.0 / (k + r_like)
            if meta["chunk_type"] == "open_tabs":
                rrf_score *= 0.45
            cap_id = meta["capture_id"]
            if r_bm25 is not None or r_like is not None:
                capture_has_keyword[cap_id] = True
            if v_score is not None and v_score > capture_max_vec[cap_id]:
                capture_max_vec[cap_id] = v_score
            capture_chunks[cap_id].append(
                MatchedChunk(
                    chunk_id=cid,
                    chunk_type=meta["chunk_type"],
                    content_text=meta["content_text"],
                    bm25_rank=r_bm25,
                    vector_rank=r_vec,
                    vector_score=v_score,
                    rrf_score=rrf_score,
                )
            )
            if cap_id not in capture_best_score or rrf_score > capture_best_score[cap_id]:
                capture_best_score[cap_id] = rrf_score

        hydrated_caps: dict[str, CaptureRecord] = {}
        if retrieval_mode == "hybrid" and (app_cue_query or (browser_hint and not app_name)):
            for cap_id in list(capture_best_score.keys()):
                cap = self._fetch_capture(cap_id, include_deleted=include_deleted)
                if cap is not None and not _is_legacy_shell_capture(cap):
                    hydrated_caps[cap_id] = cap
                    if app_cue_query:
                        capture_best_score[cap_id] += compute_app_cue_boost(
                            app_cue_query, cap.app_name, cap.window_title
                        )
                    if browser_hint and not app_name and cap.app_name.strip().lower() in _BROWSER_APPS:
                        capture_best_score[cap_id] += 0.015

        ranked_capture_ids = sorted(
            capture_best_score.keys(),
            key=lambda cid: capture_best_score[cid],
            reverse=True,
        )

        hits: list[SearchHit] = []
        seen_pages: set[tuple[str, str]] = set()
        candidate_limit = len(ranked_capture_ids) if sort_by == "recency" else top_limit
        for cap_id in ranked_capture_ids:
            if len(hits) >= candidate_limit:
                break

            has_kw = capture_has_keyword[cap_id]
            max_vec = capture_max_vec[cap_id]
            if has_kw:
                quality: Literal["exact", "semantic", "weak"] = "exact"
            elif max_vec >= self.config.min_semantic_score:
                quality = "semantic"
            else:
                continue

            capture = hydrated_caps.get(cap_id) or self._fetch_capture(
                cap_id, include_deleted=include_deleted
            )
            if capture is None or _is_legacy_shell_capture(capture):
                continue
            if min_ts_ms is not None and capture.captured_at_ms < min_ts_ms:
                continue
            if max_ts_ms is not None and capture.captured_at_ms > max_ts_ms:
                continue
            if domain_filter and domain_filter.strip():
                if domain_filter.strip().lower() not in (capture.source_uri or "").lower():
                    continue

            title_key = (capture.window_title or "").strip().lower()
            uri_key = (capture.source_uri or "").strip().lower()
            dedup_key = (title_key, uri_key) if (title_key or uri_key) else (capture.capture_id, "")
            if dedup_pages and dedup_key in seen_pages:
                continue
            seen_pages.add(dedup_key)

            chunks_sorted = sorted(
                capture_chunks[cap_id],
                key=lambda mc: (mc.chunk_type not in ("open_tabs", "topic"), mc.rrf_score),
                reverse=True,
            )

            prev_cap = (
                self._fetch_capture(capture.prev_capture_id, include_deleted=include_deleted)
                if expand_neighbors
                else None
            )
            next_cap = (
                self._fetch_capture(capture.next_capture_id, include_deleted=include_deleted)
                if expand_neighbors
                else None
            )

            snippet_text = (
                clean_snippet(chunks_sorted[0].content_text)
                if chunks_sorted
                else clean_snippet(capture.window_title)
            )
            hits.append(
                SearchHit(
                    capture=capture,
                    rrf_score=capture_best_score[cap_id],
                    match_quality=quality,
                    snippet=snippet_text,
                    matched_chunks=chunks_sorted,
                    prev_capture=prev_cap,
                    next_capture=next_cap,
                )
            )

        if sort_by == "recency" and hits:
            hits.sort(key=lambda h: (h.capture.captured_at_ms, h.rrf_score), reverse=True)
            hits = hits[:top_limit]

        return hits

    def _temporal_window_bounds(
        self,
        ref_ms: int,
        *,
        relation: TemporalRelation,
        window_minutes: int,
    ) -> tuple[int, int]:
        window_ms = max(1, int(window_minutes)) * 60_000
        if relation == "after":
            return ref_ms + 1, ref_ms + window_ms
        if relation == "before":
            return ref_ms - window_ms, ref_ms - 1
        half_ms = window_ms // 2
        return ref_ms - half_ms, ref_ms + half_ms

    def _fetch_temporal_window_captures(
        self,
        ref_ms: int,
        *,
        relation: TemporalRelation,
        ref_capture_id: str,
        window_minutes: int = 30,
        app_name: str | None = None,
        include_deleted: bool = False,
        limit: int = 300,
    ) -> list[CaptureRecord]:
        deleted_filter = "" if include_deleted else "AND is_deleted = 0"
        non_shell = (
            "AND LOWER(TRIM(window_title)) NOT IN ('program manager', 'task switching') "
            "AND NOT (LOWER(TRIM(app_name)) = 'explorer.exe' AND TRIM(window_title) = '')"
        )
        app_clause = ""
        params: list[object] = []
        min_ts_ms, max_ts_ms = self._temporal_window_bounds(
            ref_ms, relation=relation, window_minutes=window_minutes
        )

        if relation == "after":
            order_sql = "ORDER BY captured_at_ms ASC, capture_id ASC"
        elif relation == "before":
            order_sql = "ORDER BY captured_at_ms DESC, capture_id DESC"
        else:
            order_sql = "ORDER BY ABS(captured_at_ms - ?) ASC, capture_id DESC"

        app_params: list[object] = []
        if app_name and app_name.strip():
            app_clause = "AND LOWER(app_name) = ?"
            app_params.append(app_name.strip().lower())

        params.extend([min_ts_ms, max_ts_ms, ref_capture_id])
        params.extend(app_params)
        if relation == "around":
            params.append(ref_ms)
        params.append(limit)

        rows = self.conn.execute(
            f"""
            SELECT * FROM captures
            WHERE captured_at_ms >= ? AND captured_at_ms <= ?
            AND capture_id != ?
            {deleted_filter} {non_shell} {app_clause}
            {order_sql}
            LIMIT ?
            """,
            params,
        ).fetchall()

        results: list[CaptureRecord] = []
        for row in rows:
            data = dict(row)
            data["is_deleted"] = bool(data["is_deleted"])
            results.append(CaptureRecord(**data))
        return results

    def _fetch_primary_chunks_for_capture(self, capture_id: str) -> list[MatchedChunk]:
        rows = self.conn.execute(
            """
            SELECT chunk_id, chunk_type, content_text
            FROM chunks
            WHERE capture_id = ? AND chunk_type NOT IN ('topic', 'open_tabs')
            ORDER BY chunk_index ASC
            LIMIT 3
            """,
            (capture_id,),
        ).fetchall()
        return [
            MatchedChunk(
                chunk_id=r["chunk_id"],
                chunk_type=r["chunk_type"],
                content_text=r["content_text"],
                rrf_score=0.0,
            )
            for r in rows
        ]

    def _build_temporal_ref_info(
        self,
        ref_cap: CaptureRecord,
        *,
        parsed: ParsedTemporalQuery,
        target_ms: int,
        window_minutes: int | None,
        is_targeted: bool,
        occurrence: TemporalOccurrence | None = None,
    ) -> TemporalReferenceInfo:
        ref_ms = occurrence.anchor_ms if occurrence is not None else ref_cap.captured_at_ms
        ref_title = clean_timeline_title(ref_cap.window_title, ref_cap.app_name)
        ref_friendly = friendly_app_label(ref_cap.app_name)
        ref_clock = format_short_clock(ref_ms)
        ref_label = parsed.reference_label or format_reference_label(
            parsed.reference_query,
            fallback_title=ref_cap.window_title,
            fallback_app=ref_cap.app_name,
        )
        short_label = format_short_reference_label(ref_label)
        delta_ms = target_ms - ref_ms
        return TemporalReferenceInfo(
            reference_capture_id=ref_cap.capture_id,
            reference_label=ref_label,
            short_label=short_label,
            reference_title=ref_title,
            reference_app=ref_cap.app_name,
            reference_friendly_app=ref_friendly,
            reference_captured_at_ms=ref_ms,
            reference_time_label=ref_clock,
            relation=parsed.relation,
            relative_delta=format_relative_delta(delta_ms),
            unsigned_delta=format_unsigned_delta(delta_ms),
            window_minutes=window_minutes,
            is_targeted=is_targeted,
            occurrence_id=occurrence.occurrence_id if occurrence is not None else ref_cap.capture_id,
            occurrence_label=occurrence.time_label if occurrence is not None else None,
        )

    def _hydrate_chronological_hits(
        self,
        captures: list[CaptureRecord],
        *,
        ref_cap: CaptureRecord,
        parsed: ParsedTemporalQuery,
        expand_neighbors: bool,
        include_deleted: bool,
        occurrence: TemporalOccurrence | None = None,
        window_minutes: int | None = None,
    ) -> list[SearchHit]:
        ref_ms = occurrence.anchor_ms if occurrence is not None else ref_cap.captured_at_ms
        hits: list[SearchHit] = []
        for cap in captures:
            chunks = self._fetch_primary_chunks_for_capture(cap.capture_id)
            dist_ms = abs(cap.captured_at_ms - ref_ms)
            score = 1.0 / (1.0 + dist_ms / 60_000.0)
            prev_cap = (
                self._fetch_capture(cap.prev_capture_id, include_deleted=include_deleted)
                if expand_neighbors
                else None
            )
            next_cap = (
                self._fetch_capture(cap.next_capture_id, include_deleted=include_deleted)
                if expand_neighbors
                else None
            )
            snippet_text = (
                clean_snippet(chunks[0].content_text)
                if chunks
                else clean_snippet(cap.window_title)
            )
            hits.append(
                SearchHit(
                    capture=cap,
                    rrf_score=score,
                    match_quality="exact",
                    snippet=snippet_text,
                    matched_chunks=chunks,
                    prev_capture=prev_cap,
                    next_capture=next_cap,
                    temporal_anchor=self._build_temporal_ref_info(
                        ref_cap,
                        parsed=parsed,
                        target_ms=cap.captured_at_ms,
                        window_minutes=window_minutes,
                        is_targeted=False,
                        occurrence=occurrence,
                    ),
                )
            )
        return hits

    def _resolve_temporal_occurrences(
        self,
        parsed: ParsedTemporalQuery,
        *,
        min_ts_ms: int | None = None,
        max_ts_ms: int | None = None,
        domain_filter: str | None = None,
        include_deleted: bool = False,
        retrieval_mode: RetrievalMode = "hybrid",
    ) -> tuple[list[TemporalOccurrence], dict[str, CaptureRecord]]:
        """Resolve all distinct episodes for a reference event, sorted newest-first."""
        pool_limit = max(30, self.config.max_occurrences * 8)
        ref_hits = self._standard_search(
            parsed.reference_query,
            limit=pool_limit,
            domain_filter=domain_filter,
            min_ts_ms=min_ts_ms,
            max_ts_ms=max_ts_ms,
            expand_neighbors=False,
            include_deleted=include_deleted,
            app_cue_query=parsed.reference_query,
            dedup_pages=False,
            retrieval_mode=retrieval_mode,
        )
        if not ref_hits:
            return [], {}

        generic_ref_tokens = {"song", "music", "track", "video", "app", "page", "tab", "file", "message"}
        ref_tokens = [
            tok.lower()
            for tok in re.findall(r"[A-Za-z0-9_]+", parsed.reference_query)
            if len(tok) >= 2
        ]
        core_tokens = [tok for tok in ref_tokens if tok not in generic_ref_tokens]
        match_tokens = core_tokens or ref_tokens

        keyword_hits: list[SearchHit] = []
        if match_tokens:
            for hit in ref_hits:
                haystack = " ".join(
                    [
                        hit.capture.app_name,
                        hit.capture.window_title,
                        hit.capture.source_uri or "",
                        " ".join(mc.content_text for mc in hit.matched_chunks),
                    ]
                ).lower()
                if any(tok in haystack for tok in match_tokens):
                    keyword_hits.append(hit)

        filtered_hits = keyword_hits if keyword_hits else ref_hits

        occurrences = cluster_reference_occurrences(
            [(h.capture, h.rrf_score) for h in filtered_hits],
            relation=parsed.relation,
            episode_gap_minutes=self.config.episode_gap_minutes,
            max_occurrences=self.config.max_occurrences,
        )
        cap_map = {h.capture.capture_id: h.capture for h in filtered_hits}
        return occurrences, cap_map

    def _targeted_search_for_occurrence(
        self,
        occ: TemporalOccurrence,
        ref_cap: CaptureRecord,
        parsed: ParsedTemporalQuery,
        *,
        min_ts_ms: int,
        max_ts_ms: int,
        limit: int,
        window_minutes: int,
        app_name: str | None,
        expand_neighbors: bool,
        include_deleted: bool,
        seen_capture_ids: set[str] | None = None,
        retrieval_mode: RetrievalMode = "hybrid",
    ) -> list[SearchHit]:
        if min_ts_ms > max_ts_ms:
            return []

        k = self.config.rrf_k
        bm25_pool = max(self.config.bm25_top_k * 3, limit * 3, 60)
        vector_pool = max(self.config.vector_top_k, limit * 3, 30)
        use_bm25 = retrieval_mode in {"hybrid", "bm25"}
        use_dense = retrieval_mode in {"hybrid", "dense"}
        use_like = retrieval_mode == "hybrid"

        fts_query = _sanitize_fts_query(parsed.target_query)
        bm25_rows = (
            search_chunks_fts(
                self.conn,
                fts_query,
                limit=bm25_pool,
                include_deleted=include_deleted,
                min_ts_ms=min_ts_ms,
                max_ts_ms=max_ts_ms,
                exclude_capture_id=ref_cap.capture_id,
                app_name=app_name,
            )
            if (use_bm25 and fts_query)
            else []
        )
        vec_rows = (
            self._vector_search(
                parsed.target_query,
                limit=vector_pool,
                include_deleted=include_deleted,
                min_ts_ms=min_ts_ms,
                max_ts_ms=max_ts_ms,
                exclude_capture_id=ref_cap.capture_id,
                app_name=app_name,
            )
            if (use_dense and parsed.target_query.strip())
            else []
        )
        has_qualifying_vec = any(
            row[4] >= self.config.min_semantic_score for row in vec_rows
        )
        like_rows = (
            self._like_search(
                parsed.target_query,
                limit=bm25_pool,
                include_deleted=include_deleted,
                min_ts_ms=min_ts_ms,
                max_ts_ms=max_ts_ms,
                exclude_capture_id=ref_cap.capture_id,
                app_name=app_name,
            )
            if (use_like and parsed.target_query.strip() and not bm25_rows and not has_qualifying_vec)
            else []
        )

        window_caps = self._fetch_temporal_window_captures(
            occ.anchor_ms,
            relation=parsed.relation,
            ref_capture_id=ref_cap.capture_id,
            window_minutes=window_minutes,
            app_name=app_name,
            include_deleted=include_deleted,
            limit=300,
        )
        window_map: dict[str, CaptureRecord] = {
            cap.capture_id: cap
            for cap in window_caps
            if min_ts_ms <= cap.captured_at_ms <= max_ts_ms
        }

        chunk_meta: dict[str, dict] = {}
        bm25_ranks: dict[str, int] = {}
        vec_ranks: dict[str, int] = {}
        like_ranks: dict[str, int] = {}
        vec_scores: dict[str, float] = {}

        for rank, row in enumerate(bm25_rows, start=1):
            cid = row["chunk_id"]
            bm25_ranks[cid] = rank
            chunk_meta[cid] = {
                "capture_id": row["capture_id"],
                "chunk_type": row["chunk_type"],
                "content_text": row["content_text"],
            }
        for rank, (cid, cap_id, chunk_type, content_text, sim) in enumerate(vec_rows, start=1):
            vec_ranks[cid] = rank
            vec_scores[cid] = sim
            chunk_meta.setdefault(
                cid,
                {
                    "capture_id": cap_id,
                    "chunk_type": chunk_type,
                    "content_text": content_text,
                },
            )
        for rank, (cid, cap_id, chunk_type, content_text) in enumerate(like_rows, start=1):
            like_ranks[cid] = rank
            chunk_meta.setdefault(
                cid,
                {
                    "capture_id": cap_id,
                    "chunk_type": chunk_type,
                    "content_text": content_text,
                },
            )

        capture_chunks: dict[str, list[MatchedChunk]] = defaultdict(list)
        capture_best_score: dict[str, float] = {}
        capture_has_keyword: dict[str, bool] = defaultdict(bool)
        capture_max_vec: dict[str, float] = defaultdict(float)

        dense_weight = _HYBRID_DENSE_WEIGHT if retrieval_mode == "hybrid" else 1.0
        for cid, meta in chunk_meta.items():
            r_bm25 = bm25_ranks.get(cid)
            r_vec = vec_ranks.get(cid)
            r_like = like_ranks.get(cid)
            v_score = vec_scores.get(cid)
            rrf_score = (1.0 / (k + r_bm25) if r_bm25 is not None else 0.0) + (
                dense_weight / (k + r_vec) if r_vec is not None else 0.0
            )
            if r_bm25 is None and r_vec is None and r_like is not None:
                rrf_score = 1.0 / (k + r_like)
            if meta["chunk_type"] == "open_tabs":
                rrf_score *= 0.45
            cap_id = meta["capture_id"]
            if r_bm25 is not None or r_like is not None:
                capture_has_keyword[cap_id] = True
            if v_score is not None and v_score > capture_max_vec[cap_id]:
                capture_max_vec[cap_id] = v_score
            capture_chunks[cap_id].append(
                MatchedChunk(
                    chunk_id=cid,
                    chunk_type=meta["chunk_type"],
                    content_text=meta["content_text"],
                    bm25_rank=r_bm25,
                    vector_rank=r_vec,
                    vector_score=v_score,
                    rrf_score=rrf_score,
                )
            )
            if cap_id not in capture_best_score or rrf_score > capture_best_score[cap_id]:
                capture_best_score[cap_id] = rrf_score

        for cap_id in list(capture_best_score.keys()):
            if cap_id not in window_map:
                fetched = self._fetch_capture(cap_id, include_deleted=include_deleted)
                if (
                    fetched is not None
                    and not _is_legacy_shell_capture(fetched)
                    and min_ts_ms <= fetched.captured_at_ms <= max_ts_ms
                ):
                    window_map[cap_id] = fetched

        if retrieval_mode == "hybrid":
            for cap_id, cap in window_map.items():
                cue_boost = compute_app_cue_boost(parsed.target_query, cap.app_name, cap.window_title)
                prox_boost = 0.015 / (1.0 + abs(cap.captured_at_ms - occ.anchor_ms) / 120_000.0)
                if cap_id in capture_best_score:
                    capture_best_score[cap_id] += cue_boost + prox_boost
                elif cue_boost > 0.0:
                    capture_best_score[cap_id] = cue_boost + prox_boost
                    capture_chunks[cap_id] = self._fetch_primary_chunks_for_capture(cap_id)
                    capture_has_keyword[cap_id] = True

        ranked_ids = sorted(
            capture_best_score.keys(),
            key=lambda cid: capture_best_score[cid],
            reverse=True,
        )

        hits: list[SearchHit] = []
        seen_pages: set[tuple[str, str]] = set()
        for cap_id in ranked_ids:
            if len(hits) >= limit:
                break
            if seen_capture_ids is not None and cap_id in seen_capture_ids:
                continue
            has_kw = capture_has_keyword[cap_id]
            max_vec = capture_max_vec[cap_id]
            if has_kw:
                quality: Literal["exact", "semantic", "weak"] = "exact"
            elif max_vec >= self.config.min_semantic_score:
                quality = "semantic"
            else:
                continue

            cap = window_map.get(cap_id)
            if cap is None:
                continue
            if parsed.relation in {"before", "after"} and occ.start_ms <= cap.captured_at_ms <= occ.end_ms:
                continue

            dedup_key = (
                (cap.window_title or "").strip().lower(),
                (cap.source_uri or "").strip().lower(),
            )
            if not (dedup_key[0] or dedup_key[1]):
                dedup_key = (cap.capture_id, "")
            if dedup_key in seen_pages:
                continue
            seen_pages.add(dedup_key)
            if seen_capture_ids is not None:
                seen_capture_ids.add(cap_id)

            chunks_sorted = sorted(
                capture_chunks[cap_id],
                key=lambda mc: (mc.chunk_type not in ("open_tabs", "topic"), mc.rrf_score),
                reverse=True,
            )
            prev_cap = (
                self._fetch_capture(cap.prev_capture_id, include_deleted=include_deleted)
                if expand_neighbors
                else None
            )
            next_cap = (
                self._fetch_capture(cap.next_capture_id, include_deleted=include_deleted)
                if expand_neighbors
                else None
            )
            snippet_text = (
                clean_snippet(chunks_sorted[0].content_text)
                if chunks_sorted
                else clean_snippet(cap.window_title)
            )
            hits.append(
                SearchHit(
                    capture=cap,
                    rrf_score=capture_best_score[cap_id],
                    match_quality=quality,
                    snippet=snippet_text,
                    matched_chunks=chunks_sorted,
                    prev_capture=prev_cap,
                    next_capture=next_cap,
                    temporal_anchor=self._build_temporal_ref_info(
                        ref_cap,
                        parsed=parsed,
                        target_ms=cap.captured_at_ms,
                        window_minutes=window_minutes,
                        is_targeted=True,
                        occurrence=occ,
                    ),
                )
            )
        return hits

    def _temporal_relational_search(
        self,
        parsed: ParsedTemporalQuery,
        *,
        limit: int,
        window_minutes: int = 30,
        app_name: str | None = None,
        domain_filter: str | None = None,
        min_ts_ms: int | None = None,
        max_ts_ms: int | None = None,
        expand_neighbors: bool = True,
        include_deleted: bool = False,
        selected_occurrence_id: str | None = None,
        per_occurrence_limit: int = 6,
        retrieval_mode: RetrievalMode = "hybrid",
    ) -> SearchResult | None:
        occurrences, cap_map = self._resolve_temporal_occurrences(
            parsed,
            min_ts_ms=min_ts_ms,
            max_ts_ms=max_ts_ms,
            domain_filter=domain_filter,
            include_deleted=include_deleted,
            retrieval_mode=retrieval_mode,
        )
        if not occurrences:
            return None

        is_targeted = bool(parsed.target_query)
        next_win = next_temporal_window_minutes(window_minutes)
        selected_occ: TemporalOccurrence | None = None
        if selected_occurrence_id is not None:
            selected_occ = next(
                (o for o in occurrences if o.occurrence_id == selected_occurrence_id),
                None,
            )

        # Single-Occurrence Mode: selected occurrence OR only 1 distinct episode
        if selected_occ is not None or len(occurrences) == 1:
            occ = selected_occ if selected_occ is not None else occurrences[0]
            ref_cap = cap_map[occ.capture_id]
            fallback_ref_info = self._build_temporal_ref_info(
                ref_cap,
                parsed=parsed,
                target_ms=occ.anchor_ms,
                window_minutes=window_minutes if is_targeted else None,
                is_targeted=is_targeted,
                occurrence=occ,
            )

            if not is_targeted:
                if parsed.relation in {"before", "after"}:
                    page = list_timeline_cursor(
                        self.conn,
                        app_name=app_name,
                        cursor_ms=occ.anchor_ms,
                        cursor_id=occ.capture_id,
                        direction=parsed.relation,
                        limit=limit,
                        collapse_consecutive=True,
                    )
                    items = page.items
                else:
                    around_page = list_around_cursor_page(
                        self.conn,
                        ref_ms=occ.anchor_ms,
                        ref_id=occ.capture_id,
                        app_name=app_name,
                        limit=limit,
                        collapse_consecutive=True,
                    )
                    items = around_page.items

                hits = self._hydrate_chronological_hits(
                    items,
                    ref_cap=ref_cap,
                    parsed=parsed,
                    expand_neighbors=expand_neighbors,
                    include_deleted=include_deleted,
                    occurrence=occ,
                    window_minutes=None,
                )
                return SearchResult(
                    hits=hits,
                    temporal_reference=hits[0].temporal_anchor if hits else fallback_ref_info,
                    occurrences=occurrences,
                    active_occurrence_id=occ.occurrence_id,
                    window_minutes=None,
                    next_window_minutes=None,
                    is_temporal=True,
                    is_targeted_temporal=False,
                )

            w_min, w_max = self._temporal_window_bounds(
                occ.anchor_ms, relation=parsed.relation, window_minutes=window_minutes
            )
            hits = self._targeted_search_for_occurrence(
                occ,
                ref_cap,
                parsed,
                min_ts_ms=w_min,
                max_ts_ms=w_max,
                limit=limit,
                window_minutes=window_minutes,
                app_name=app_name,
                expand_neighbors=expand_neighbors,
                include_deleted=include_deleted,
                retrieval_mode=retrieval_mode,
            )
            return SearchResult(
                hits=hits,
                temporal_reference=hits[0].temporal_anchor if hits else fallback_ref_info,
                occurrences=occurrences,
                active_occurrence_id=occ.occurrence_id,
                window_minutes=window_minutes,
                next_window_minutes=next_win,
                is_temporal=True,
                is_targeted_temporal=True,
            )

        # Multi-Occurrence "All" Mode (2+ distinct episodes, ordered descending)
        first_ref_cap = cap_map[occurrences[0].capture_id]
        fallback_ref_info = self._build_temporal_ref_info(
            first_ref_cap,
            parsed=parsed,
            target_ms=occurrences[0].anchor_ms,
            window_minutes=window_minutes,
            is_targeted=is_targeted,
            occurrence=occurrences[0],
        )

        all_hits: list[SearchHit] = []
        seen_capture_ids: set[str] = {c_id for c_id in cap_map.keys()}
        window_ms = max(1, int(window_minutes)) * 60_000

        for idx, occ in enumerate(occurrences):
            ref_cap = cap_map[occ.capture_id]
            w_min, w_max = self._temporal_window_bounds(
                occ.anchor_ms, relation=parsed.relation, window_minutes=window_minutes
            )
            # Clip strictly to prevent cross-episode overlap
            if parsed.relation == "before" and idx + 1 < len(occurrences):
                w_min = max(w_min, occurrences[idx + 1].end_ms + 1)
            elif parsed.relation == "after" and idx > 0:
                w_max = min(w_max, occurrences[idx - 1].start_ms - 1)
            elif parsed.relation == "around":
                if idx + 1 < len(occurrences):
                    w_min = max(w_min, (occ.anchor_ms + occurrences[idx + 1].anchor_ms) // 2 + 1)
                if idx > 0:
                    w_max = min(w_max, (occ.anchor_ms + occurrences[idx - 1].anchor_ms) // 2 - 1)

            if w_min > w_max:
                continue

            if not is_targeted:
                if parsed.relation in {"before", "after"}:
                    page = list_timeline_cursor(
                        self.conn,
                        app_name=app_name,
                        min_captured_at_ms=w_min,
                        max_captured_at_ms=w_max,
                        cursor_ms=occ.anchor_ms,
                        cursor_id=occ.capture_id,
                        direction=parsed.relation,
                        limit=per_occurrence_limit,
                        collapse_consecutive=True,
                    )
                    items = page.items
                else:
                    around_page = list_around_cursor_page(
                        self.conn,
                        ref_ms=occ.anchor_ms,
                        ref_id=occ.capture_id,
                        app_name=app_name,
                        limit=per_occurrence_limit,
                        collapse_consecutive=True,
                    )
                    items = [
                        it
                        for it in around_page.items
                        if w_min <= it.captured_at_ms <= w_max and abs(it.captured_at_ms - occ.anchor_ms) <= window_ms // 2
                    ]

                filtered_items = [it for it in items if it.capture_id not in seen_capture_ids]
                for it in filtered_items:
                    seen_capture_ids.add(it.capture_id)

                occ_hits = self._hydrate_chronological_hits(
                    filtered_items,
                    ref_cap=ref_cap,
                    parsed=parsed,
                    expand_neighbors=expand_neighbors,
                    include_deleted=include_deleted,
                    occurrence=occ,
                    window_minutes=window_minutes,
                )
                all_hits.extend(occ_hits)
            else:
                occ_hits = self._targeted_search_for_occurrence(
                    occ,
                    ref_cap,
                    parsed,
                    min_ts_ms=w_min,
                    max_ts_ms=w_max,
                    limit=max(per_occurrence_limit, limit),
                    window_minutes=window_minutes,
                    app_name=app_name,
                    expand_neighbors=expand_neighbors,
                    include_deleted=include_deleted,
                    seen_capture_ids=seen_capture_ids,
                    retrieval_mode=retrieval_mode,
                )
                all_hits.extend(occ_hits)

        if limit > 0:
            all_hits = all_hits[: max(limit, per_occurrence_limit * len(occurrences))]

        return SearchResult(
            hits=all_hits,
            temporal_reference=all_hits[0].temporal_anchor if all_hits else fallback_ref_info,
            occurrences=occurrences,
            active_occurrence_id=None,
            window_minutes=window_minutes,
            next_window_minutes=next_win,
            is_temporal=True,
            is_targeted_temporal=is_targeted,
            per_occurrence_limit=per_occurrence_limit,
        )
