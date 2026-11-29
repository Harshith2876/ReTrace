"""Hybrid RAG search combining SQLite FTS5 BM25, cosine vector similarity, RRF, and temporal expansion."""

from __future__ import annotations

import re
import sqlite3
from collections import defaultdict

from pydantic import BaseModel, Field

from ghosttrace.config import IndexingConfig, RecallConfig, load_config
from ghosttrace.schemas import CaptureRecord, ChunkType
from ghosttrace.storage.db import search_chunks_fts
from ghosttrace.storage.indexer import (
    TextEmbedder,
    cosine_similarity,
    create_embedder,
    unpack_embedding,
)


def _sanitize_fts_query(query: str) -> str:
    """Convert a natural-language query into a safe FTS5 OR query."""
    tokens = re.findall(r"[A-Za-z0-9_]+", query)
    if not tokens:
        return ""
    return " OR ".join(f'"{tok}"' for tok in tokens)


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
    matched_chunks: list[MatchedChunk] = Field(default_factory=list)
    prev_capture: CaptureRecord | None = None
    next_capture: CaptureRecord | None = None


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

    def _vector_search(
        self,
        query: str,
        *,
        limit: int,
        include_deleted: bool = False,
    ) -> list[tuple[str, str, ChunkType, str, float]]:
        """Return [(chunk_id, capture_id, chunk_type, content_text, cosine_score)] sorted desc."""
        query_vecs = self.embedder.embed([query])
        if not query_vecs or not query_vecs[0]:
            return []
        q_vec = query_vecs[0]
        expected_dim = len(q_vec)

        deleted_filter = "" if include_deleted else "AND cap.is_deleted = 0"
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
            """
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
    ) -> list[SearchHit]:
        """Run hybrid BM25 + vector search, fuse with RRF, hydrate parents, and expand neighbors."""
        cleaned = query.strip()
        if not cleaned:
            return []

        top_limit = limit if limit is not None else self.config.default_limit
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

        chunk_meta: dict[str, dict] = {}
        bm25_ranks: dict[str, int] = {}
        vec_ranks: dict[str, int] = {}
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

        if not chunk_meta:
            return []

        capture_chunks: dict[str, list[MatchedChunk]] = defaultdict(list)
        capture_best_score: dict[str, float] = {}

        for cid, meta in chunk_meta.items():
            r_bm25 = bm25_ranks.get(cid)
            r_vec = vec_ranks.get(cid)
            rrf_score = (1.0 / (k + r_bm25) if r_bm25 is not None else 0.0) + (
                1.0 / (k + r_vec) if r_vec is not None else 0.0
            )
            cap_id = meta["capture_id"]
            capture_chunks[cap_id].append(
                MatchedChunk(
                    chunk_id=cid,
                    chunk_type=meta["chunk_type"],
                    content_text=meta["content_text"],
                    bm25_rank=r_bm25,
                    vector_rank=r_vec,
                    vector_score=vec_scores.get(cid),
                    rrf_score=rrf_score,
                )
            )
            if cap_id not in capture_best_score or rrf_score > capture_best_score[cap_id]:
                capture_best_score[cap_id] = rrf_score

        ranked_capture_ids = sorted(
            capture_best_score.keys(),
            key=lambda cid: capture_best_score[cid],
            reverse=True,
        )[:top_limit]

        hits: list[SearchHit] = []
        for cap_id in ranked_capture_ids:
            capture = self._fetch_capture(cap_id, include_deleted=include_deleted)
            if capture is None:
                continue

            chunks_sorted = sorted(
                capture_chunks[cap_id],
                key=lambda mc: mc.rrf_score,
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

            hits.append(
                SearchHit(
                    capture=capture,
                    rrf_score=capture_best_score[cap_id],
                    matched_chunks=chunks_sorted,
                    prev_capture=prev_cap,
                    next_capture=next_cap,
                )
            )

        return hits
