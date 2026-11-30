"""Hybrid RAG search combining SQLite FTS5 BM25, cosine vector similarity, RRF, and temporal expansion."""

from __future__ import annotations

import re
import sqlite3
from collections import defaultdict
from typing import Literal

from pydantic import BaseModel, Field

from ghosttrace.config import IndexingConfig, RecallConfig, load_config
from ghosttrace.recall.temporal_search import (
    ParsedTemporalQuery,
    TemporalAnchorInfo,
    TemporalRelation,
    clean_timeline_title,
    compute_app_cue_boost,
    format_relative_delta,
    format_short_clock,
    friendly_app_label,
    parse_temporal_query,
)
from ghosttrace.schemas import CaptureRecord, ChunkType
from ghosttrace.storage.db import search_chunks_fts
from ghosttrace.storage.indexer import (
    TextEmbedder,
    cosine_similarity,
    create_embedder,
    unpack_embedding,
)


def _sanitize_fts_query(query: str) -> str:
    """Convert a natural-language query into a safe FTS5 prefix OR query."""
    tokens = re.findall(r"[A-Za-z0-9_]+", query)
    if not tokens:
        return ""
    return " OR ".join(f'"{tok}"*' for tok in tokens)


_LEGACY_NOISE_SQL = (
    "AND LOWER(TRIM(cap.window_title)) NOT IN ('program manager', 'task switching') "
    "AND NOT (LOWER(TRIM(cap.app_name)) = 'explorer.exe' AND TRIM(cap.window_title) = '')"
)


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
    temporal_anchor: TemporalAnchorInfo | None = None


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
        self.last_temporal_anchor: TemporalAnchorInfo | None = None

    def _vector_search(
        self,
        query: str,
        *,
        limit: int,
        include_deleted: bool = False,
        capture_ids: set[str] | None = None,
    ) -> list[tuple[str, str, ChunkType, str, float]]:
        """Return [(chunk_id, capture_id, chunk_type, content_text, cosine_score)] sorted desc."""
        query_vecs = self.embedder.embed([query])
        if not query_vecs or not query_vecs[0]:
            return []
        q_vec = query_vecs[0]
        expected_dim = len(q_vec)

        deleted_filter = "" if include_deleted else "AND cap.is_deleted = 0"
        cid_clause = ""
        params: list[str] = []
        if capture_ids is not None:
            if not capture_ids:
                return []
            placeholders = ",".join("?" for _ in capture_ids)
            cid_clause = f"AND c.capture_id IN ({placeholders})"
            params.extend(capture_ids)

        rows = self.conn.execute(
            f"""
            SELECT
                c.chunk_id,
                c.capture_id,
                c.chunk_type,
                c.content_text,
                c.embedding,
                c.embedding_dim
            FROM chunks AS c
            JOIN captures AS cap ON cap.capture_id = c.capture_id
            WHERE c.embedding IS NOT NULL
            {deleted_filter}
            {_LEGACY_NOISE_SQL}
            {cid_clause}
            """,
            params,
        ).fetchall()

        scored: list[tuple[str, str, ChunkType, str, float]] = []
        for row in rows:
            stored_dim = row["embedding_dim"]
            if stored_dim is not None and stored_dim != expected_dim:
                continue
            vec = unpack_embedding(row["embedding"])
            if len(vec) != expected_dim:
                continue
            sim = cosine_similarity(q_vec, vec)
            if sim > 0.0:
                scored.append(
                    (
                        row["chunk_id"],
                        row["capture_id"],
                        row["chunk_type"],
                        row["content_text"],
                        sim,
                    )
                )

        scored.sort(key=lambda item: item[4], reverse=True)
        return scored[:limit]

    def _like_search(
        self,
        query: str,
        *,
        limit: int,
        include_deleted: bool = False,
        capture_ids: set[str] | None = None,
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

        cid_clause = ""
        if capture_ids is not None:
            if not capture_ids:
                return []
            placeholders = ",".join("?" for _ in capture_ids)
            cid_clause = f"AND c.capture_id IN ({placeholders})"
            params.extend(capture_ids)

        where_tokens = " OR ".join(clauses)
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
            {cid_clause}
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
        expand_neighbors: bool = True,
        include_deleted: bool = False,
        enable_temporal: bool = True,
    ) -> list[SearchHit]:
        """Run relational temporal search (when applicable) or hybrid BM25 + vector search."""
        cleaned = query.strip()
        self.last_temporal_anchor = None
        if not cleaned:
            return []

        top_limit = limit if limit is not None else self.config.default_limit
        if enable_temporal:
            parsed = parse_temporal_query(cleaned)
            if parsed is not None:
                temporal_hits = self._temporal_relational_search(
                    parsed,
                    limit=top_limit,
                    expand_neighbors=expand_neighbors,
                    include_deleted=include_deleted,
                )
                if temporal_hits is not None:
                    return temporal_hits

        return self._standard_search(
            cleaned,
            limit=top_limit,
            expand_neighbors=expand_neighbors,
            include_deleted=include_deleted,
        )

    def _standard_search(
        self,
        cleaned: str,
        *,
        limit: int,
        expand_neighbors: bool = True,
        include_deleted: bool = False,
        app_cue_query: str | None = None,
    ) -> list[SearchHit]:
        top_limit = limit
        k = self.config.rrf_k

        fts_query = _sanitize_fts_query(cleaned)
        bm25_rows = (
            search_chunks_fts(
                self.conn,
                fts_query,
                limit=self.config.bm25_top_k,
                include_deleted=include_deleted,
            )
            if fts_query
            else []
        )
        vec_rows = self._vector_search(
            cleaned,
            limit=self.config.vector_top_k,
            include_deleted=include_deleted,
        )
        like_rows = self._like_search(
            cleaned,
            limit=self.config.bm25_top_k,
            include_deleted=include_deleted,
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

        for cid, meta in chunk_meta.items():
            r_bm25 = bm25_ranks.get(cid)
            r_vec = vec_ranks.get(cid)
            r_like = like_ranks.get(cid)
            v_score = vec_scores.get(cid)
            rrf_score = (1.0 / (k + r_bm25) if r_bm25 is not None else 0.0) + (
                1.0 / (k + r_vec) if r_vec is not None else 0.0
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
        if app_cue_query:
            for cap_id in list(capture_best_score.keys()):
                cap = self._fetch_capture(cap_id, include_deleted=include_deleted)
                if cap is not None and not _is_legacy_shell_capture(cap):
                    hydrated_caps[cap_id] = cap
                    capture_best_score[cap_id] += compute_app_cue_boost(
                        app_cue_query, cap.app_name, cap.window_title
                    )

        ranked_capture_ids = sorted(
            capture_best_score.keys(),
            key=lambda cid: capture_best_score[cid],
            reverse=True,
        )

        hits: list[SearchHit] = []
        seen_pages: set[tuple[str, str]] = set()
        for cap_id in ranked_capture_ids:
            if len(hits) >= top_limit:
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

            title_key = (capture.window_title or "").strip().lower()
            uri_key = (capture.source_uri or "").strip().lower()
            dedup_key = (title_key, uri_key) if (title_key or uri_key) else (capture.capture_id, "")
            if dedup_key in seen_pages:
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

        return hits

    def _fetch_temporal_window_captures(
        self,
        anchor_ms: int,
        *,
        relation: TemporalRelation,
        anchor_capture_id: str,
        include_deleted: bool = False,
    ) -> list[CaptureRecord]:
        deleted_filter = "" if include_deleted else "AND is_deleted = 0"
        non_shell = (
            "AND LOWER(TRIM(window_title)) NOT IN ('program manager', 'task switching') "
            "AND NOT (LOWER(TRIM(app_name)) = 'explorer.exe' AND TRIM(window_title) = '')"
        )
        window_ms = 1_800_000 if relation in {"after", "before"} else 900_000

        if relation == "after":
            rows = self.conn.execute(
                f"""
                SELECT * FROM captures
                WHERE captured_at_ms > ? AND captured_at_ms <= ?
                {deleted_filter} {non_shell}
                ORDER BY captured_at_ms ASC, rowid ASC
                LIMIT 100
                """,
                (anchor_ms, anchor_ms + window_ms),
            ).fetchall()
            if not rows:
                rows = self.conn.execute(
                    f"""
                    SELECT * FROM captures
                    WHERE captured_at_ms > ?
                    {deleted_filter} {non_shell}
                    ORDER BY captured_at_ms ASC, rowid ASC
                    LIMIT 15
                    """,
                    (anchor_ms,),
                ).fetchall()
        elif relation == "before":
            rows = self.conn.execute(
                f"""
                SELECT * FROM captures
                WHERE captured_at_ms < ? AND captured_at_ms >= ?
                {deleted_filter} {non_shell}
                ORDER BY captured_at_ms DESC, rowid DESC
                LIMIT 100
                """,
                (anchor_ms, anchor_ms - window_ms),
            ).fetchall()
            if not rows:
                rows = self.conn.execute(
                    f"""
                    SELECT * FROM captures
                    WHERE captured_at_ms < ?
                    {deleted_filter} {non_shell}
                    ORDER BY captured_at_ms DESC, rowid DESC
                    LIMIT 15
                    """,
                    (anchor_ms,),
                ).fetchall()
        else:
            rows = self.conn.execute(
                f"""
                SELECT * FROM captures
                WHERE captured_at_ms BETWEEN ? AND ?
                AND capture_id != ?
                {deleted_filter} {non_shell}
                ORDER BY ABS(captured_at_ms - ?) ASC, rowid DESC
                LIMIT 100
                """,
                (anchor_ms - window_ms, anchor_ms + window_ms, anchor_capture_id, anchor_ms),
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

    def _temporal_relational_search(
        self,
        parsed: ParsedTemporalQuery,
        *,
        limit: int,
        expand_neighbors: bool,
        include_deleted: bool,
    ) -> list[SearchHit] | None:
        anchor_hits = self._standard_search(
            parsed.anchor_query,
            limit=3,
            expand_neighbors=False,
            include_deleted=include_deleted,
            app_cue_query=parsed.anchor_query,
        )
        if not anchor_hits:
            return None

        k = self.config.rrf_k
        for anchor_hit in anchor_hits:
            anchor_cap = anchor_hit.capture
            anchor_ms = anchor_cap.captured_at_ms
            anchor_title = clean_timeline_title(anchor_cap.window_title, anchor_cap.app_name)
            anchor_friendly = friendly_app_label(anchor_cap.app_name)
            anchor_clock = format_short_clock(anchor_ms)

            window_caps = self._fetch_temporal_window_captures(
                anchor_ms,
                relation=parsed.relation,
                anchor_capture_id=anchor_cap.capture_id,
                include_deleted=include_deleted,
            )
            if not window_caps:
                continue

            window_map = {cap.capture_id: cap for cap in window_caps}

            def _make_anchor_info(target_ms: int) -> TemporalAnchorInfo:
                return TemporalAnchorInfo(
                    anchor_capture_id=anchor_cap.capture_id,
                    anchor_title=anchor_title,
                    anchor_app=anchor_cap.app_name,
                    anchor_friendly_app=anchor_friendly,
                    anchor_captured_at_ms=anchor_ms,
                    anchor_time_label=anchor_clock,
                    relation=parsed.relation,
                    relative_delta=format_relative_delta(target_ms - anchor_ms),
                )

            if not parsed.target_query:
                ordered = sorted(
                    window_caps,
                    key=lambda c: abs(c.captured_at_ms - anchor_ms),
                )
                hits: list[SearchHit] = []
                seen_pages: set[tuple[str, str]] = set()
                for cap in ordered:
                    if len(hits) >= limit:
                        break
                    dedup_key = (
                        (cap.window_title or "").strip().lower(),
                        (cap.source_uri or "").strip().lower(),
                    )
                    if not (dedup_key[0] or dedup_key[1]):
                        dedup_key = (cap.capture_id, "")
                    if dedup_key in seen_pages:
                        continue
                    seen_pages.add(dedup_key)

                    chunks = self._fetch_primary_chunks_for_capture(cap.capture_id)
                    dist_ms = abs(cap.captured_at_ms - anchor_ms)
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
                            temporal_anchor=_make_anchor_info(cap.captured_at_ms),
                        )
                    )
                if hits:
                    self.last_temporal_anchor = hits[0].temporal_anchor
                    return hits
                continue

            # Stage 2 with target_query: rank windowed candidates via BM25 + vector + LIKE + app/proximity boosts
            window_ids = set(window_map.keys())
            fts_query = _sanitize_fts_query(parsed.target_query)
            bm25_raw = (
                search_chunks_fts(
                    self.conn,
                    fts_query,
                    limit=max(self.config.bm25_top_k * 3, 60),
                    include_deleted=include_deleted,
                )
                if fts_query
                else []
            )
            bm25_rows = [r for r in bm25_raw if r["capture_id"] in window_ids]
            vec_rows = self._vector_search(
                parsed.target_query,
                limit=self.config.vector_top_k,
                include_deleted=include_deleted,
                capture_ids=window_ids,
            )
            like_rows = self._like_search(
                parsed.target_query,
                limit=self.config.bm25_top_k,
                include_deleted=include_deleted,
                capture_ids=window_ids,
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

            capture_chunks: dict[str, list[MatchedChunk]] = defaultdict(list)
            capture_best_score: dict[str, float] = {}
            capture_has_keyword: dict[str, bool] = defaultdict(bool)
            capture_max_vec: dict[str, float] = defaultdict(float)

            for cid, meta in chunk_meta.items():
                r_bm25 = bm25_ranks.get(cid)
                r_vec = vec_ranks.get(cid)
                r_like = like_ranks.get(cid)
                v_score = vec_scores.get(cid)
                rrf_score = (1.0 / (k + r_bm25) if r_bm25 is not None else 0.0) + (
                    1.0 / (k + r_vec) if r_vec is not None else 0.0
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

            # Apply app-cue + temporal-proximity boosts (and surface app-cue-matched captures)
            for cap_id, cap in window_map.items():
                cue_boost = compute_app_cue_boost(
                    parsed.target_query, cap.app_name, cap.window_title
                )
                prox_boost = 0.015 / (1.0 + abs(cap.captured_at_ms - anchor_ms) / 120_000.0)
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

            hits = []
            seen_pages = set()
            for cap_id in ranked_ids:
                if len(hits) >= limit:
                    break
                has_kw = capture_has_keyword[cap_id]
                max_vec = capture_max_vec[cap_id]
                if has_kw:
                    quality = "exact"
                elif max_vec >= self.config.min_semantic_score:
                    quality = "semantic"
                else:
                    continue

                cap = window_map[cap_id]
                dedup_key = (
                    (cap.window_title or "").strip().lower(),
                    (cap.source_uri or "").strip().lower(),
                )
                if not (dedup_key[0] or dedup_key[1]):
                    dedup_key = (cap.capture_id, "")
                if dedup_key in seen_pages:
                    continue
                seen_pages.add(dedup_key)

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
                        temporal_anchor=_make_anchor_info(cap.captured_at_ms),
                    )
                )

            if hits:
                self.last_temporal_anchor = hits[0].temporal_anchor
                return hits

        return None
