"""Parent-child capture chunking, offline embeddings, and duplicate suppression."""

from __future__ import annotations

import hashlib
import math
import re
import sqlite3
import struct
import uuid
from typing import Any, Protocol, Sequence

from pydantic import BaseModel

from ghosttrace.config import GhostTraceConfig, IndexingConfig, load_config
from ghosttrace.schemas import CaptureRecord, ChunkRecord, ChunkType
from ghosttrace.storage.db import insert_capture_with_chunks


class TextEmbedder(Protocol):
    """Swappable text embedding interface."""

    @property
    def dim(self) -> int: ...

    def embed(self, texts: list[str]) -> list[list[float]]: ...


class HashProjectionEmbedder:
    """Deterministic, zero-dependency offline embedder using feature hashing.

    Hashes word unigrams, word bigrams, and character 3-grams into a fixed-size
    float vector and applies L2 normalization. Suitable for fast offline unit
    tests and lightweight local similarity without model downloads.
    """

    def __init__(self, dim: int = 128) -> None:
        if dim <= 0:
            raise ValueError("Embedding dimension must be positive.")
        self._dim = dim

    @property
    def dim(self) -> int:
        return self._dim

    def _embed_one(self, text: str) -> list[float]:
        vec = [0.0] * self._dim
        tokens = re.findall(r"[a-z0-9]+", text.lower())
        if not tokens:
            return vec

        features: list[tuple[str, float]] = []
        for i, tok in enumerate(tokens):
            features.append((f"w:{tok}", 1.5))
            if i + 1 < len(tokens):
                features.append((f"b:{tok}_{tokens[i + 1]}", 1.2))
            if len(tok) >= 3:
                for j in range(len(tok) - 2):
                    features.append((f"c:{tok[j : j + 3]}", 0.5))

        for feat, weight in features:
            digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
            raw_int = int.from_bytes(digest, "little")
            idx = raw_int % self._dim
            sign = 1.0 if (raw_int >> 63) == 0 else -1.0
            vec[idx] += sign * weight

        norm = math.sqrt(sum(v * v for v in vec))
        if norm > 0.0:
            vec = [v / norm for v in vec]
        return vec

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [self._embed_one(t) for t in texts]


class FastEmbedTextEmbedder:
    """Local semantic embedder backed by ``fastembed.TextEmbedding``."""

    def __init__(
        self,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        cache_dir: str | None = "D:/GhostTraceModels",
    ) -> None:
        from fastembed import TextEmbedding  # type: ignore[import-not-found]

        kwargs: dict[str, Any] = {"model_name": model_name}
        if cache_dir:
            kwargs["cache_dir"] = str(cache_dir)
        self._model = TextEmbedding(**kwargs)
        self.model_name = model_name
        self.cache_dir = cache_dir
        self._dim: int | None = None

    @property
    def dim(self) -> int:
        if self._dim is None:
            probe = self.embed(["dimension probe"])
            self._dim = len(probe[0]) if probe else 384
        return self._dim

    def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        raw_vecs = list(self._model.embed(texts))
        vectors = [
            [float(x) for x in (v.tolist() if hasattr(v, "tolist") else v)]
            for v in raw_vecs
        ]
        if vectors and self._dim is None:
            self._dim = len(vectors[0])
        return vectors


def create_embedder(
    config: GhostTraceConfig | IndexingConfig | None = None,
) -> TextEmbedder:
    """Create the configured ``TextEmbedder``, falling back gracefully to hash projection."""
    if config is None:
        idx_cfg = load_config().indexing
    elif isinstance(config, GhostTraceConfig):
        idx_cfg = config.indexing
    else:
        idx_cfg = config

    if idx_cfg.embedding_backend.strip().lower() == "fastembed":
        try:
            return FastEmbedTextEmbedder(
                model_name=idx_cfg.embedding_model,
                cache_dir=idx_cfg.embedding_cache_dir,
            )
        except Exception:
            pass

    return HashProjectionEmbedder(dim=idx_cfg.embedding_dim)


def describe_embedder(embedder: TextEmbedder) -> str:
    """Return a concise human-readable description of an embedder instance."""
    if isinstance(embedder, FastEmbedTextEmbedder):
        return (
            f"fastembed (model={embedder.model_name}, "
            f"cache_dir={embedder.cache_dir}, dim={embedder.dim})"
        )
    if isinstance(embedder, HashProjectionEmbedder):
        return f"hash_projection (dim={embedder.dim})"
    return f"{type(embedder).__name__} (dim={embedder.dim})"


class SentenceTransformerEmbedder:
    """Optional local ONNX/sentence-transformers embedder hook (lazy-loaded)."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2", backend: str = "onnx") -> None:
        from sentence_transformers import SentenceTransformer  # type: ignore[import-not-found]

        self._model = SentenceTransformer(model_name, backend=backend)
        self._dim = int(self._model.get_sentence_embedding_dimension())

    @property
    def dim(self) -> int:
        return self._dim

    def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        embeddings = self._model.encode(texts, normalize_embeddings=True)
        return [row.tolist() for row in embeddings]


def pack_embedding(vec: Sequence[float]) -> bytes:
    """Serialize a float sequence into a compact little-endian float32 BLOB."""
    return struct.pack(f"<{len(vec)}f", *vec)


def unpack_embedding(blob: bytes) -> list[float]:
    """Deserialize a float32 BLOB back into a list of floats."""
    if not blob:
        return []
    count = len(blob) // 4
    return list(struct.unpack(f"<{count}f", blob))


def cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    """Compute cosine similarity between two equal-length float vectors."""
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


def phash_hamming_distance(hex_a: str, hex_b: str) -> int:
    """Return Hamming distance between two hex perceptual hashes."""
    return (int(hex_a, 16) ^ int(hex_b, 16)).bit_count()


def split_text_into_chunks(text: str, max_chars: int) -> list[str]:
    """Split text into bounded chunks preferring whitespace boundaries."""
    cleaned = " ".join(text.split()).strip()
    if not cleaned:
        return []
    if len(cleaned) <= max_chars:
        return [cleaned]

    chunks: list[str] = []
    start = 0
    while start < len(cleaned):
        end = min(start + max_chars, len(cleaned))
        if end < len(cleaned):
            split_at = cleaned.rfind(" ", start, end)
            if split_at > start:
                end = split_at
        piece = cleaned[start:end].strip()
        if piece:
            chunks.append(piece)
        start = end
        while start < len(cleaned) and cleaned[start] == " ":
            start += 1
    return chunks


class IndexResult(BaseModel):
    """Outcome of indexing a capture and its child chunks."""

    indexed: bool
    capture_id: str | None = None
    chunk_count: int = 0
    skipped_reason: str | None = None


class CaptureIndexer:
    """Splits approved captures into embedded child chunks and persists them atomically."""

    def __init__(
        self,
        conn: sqlite3.Connection,
        embedder: TextEmbedder | None = None,
        config: IndexingConfig | None = None,
    ) -> None:
        self.conn = conn
        self.config = config if config is not None else load_config().indexing
        self.embedder: TextEmbedder = (
            embedder
            if embedder is not None
            else create_embedder(self.config)
        )

    def _get_latest_session_capture(self, session_id: str) -> sqlite3.Row | None:
        return self.conn.execute(
            """
            SELECT capture_id, phash_hex, window_title
            FROM captures
            WHERE session_id = ? AND is_deleted = 0
            ORDER BY captured_at_ms DESC, rowid DESC
            LIMIT 1
            """,
            (session_id,),
        ).fetchone()

    def _get_capture_primary_text(self, capture_id: str) -> str:
        rows = self.conn.execute(
            """
            SELECT content_text
            FROM chunks
            WHERE capture_id = ? AND chunk_type NOT IN ('topic', 'open_tabs')
            ORDER BY chunk_index ASC
            """,
            (capture_id,),
        ).fetchall()
        return " ".join(row["content_text"] for row in rows)

    def _is_near_duplicate(
        self,
        prev_row: sqlite3.Row,
        capture: CaptureRecord,
        primary_text: str,
    ) -> str | None:
        if capture.phash_hex and prev_row["phash_hex"]:
            try:
                dist = phash_hamming_distance(capture.phash_hex, prev_row["phash_hex"])
                if dist <= self.config.dedup_phash_max_distance:
                    return f"pHash near-duplicate (hamming_distance={dist})"
            except ValueError:
                pass

        cleaned_new = " ".join(primary_text.split()).strip()
        if cleaned_new and prev_row["window_title"] == capture.window_title:
            prev_text = self._get_capture_primary_text(prev_row["capture_id"])
            if prev_text:
                vecs = self.embedder.embed([prev_text, cleaned_new])
                sim = cosine_similarity(vecs[0], vecs[1])
                if sim >= self.config.dedup_cosine_threshold:
                    return f"Semantic near-duplicate (cosine={sim:.4f})"

        return None

    def index_capture(
        self,
        capture: CaptureRecord,
        *,
        visual_summary: str | None = None,
        ui_text: str | None = None,
        ocr_text: str | None = None,
        topic: str | None = None,
        open_tabs: Sequence[str] | None = None,
        skip_duplicates: bool = True,
    ) -> IndexResult:
        """Chunk, embed, deduplicate, and atomically store a capture + child chunks."""
        prev_row = self._get_latest_session_capture(capture.session_id)

        primary_parts = [p for p in (visual_summary, ui_text, ocr_text) if p and p.strip()]
        primary_text = " ".join(primary_parts)

        if skip_duplicates and prev_row is not None:
            dup_reason = self._is_near_duplicate(prev_row, capture, primary_text)
            if dup_reason is not None:
                return IndexResult(
                    indexed=False,
                    capture_id=None,
                    chunk_count=0,
                    skipped_reason=dup_reason,
                )

        linked_capture = capture
        if linked_capture.prev_capture_id is None and prev_row is not None:
            linked_capture = linked_capture.model_copy(
                update={"prev_capture_id": prev_row["capture_id"]}
            )

        effective_topic = topic if topic is not None else linked_capture.session_topic_snap
        open_tabs_text = (
            "\n".join(t.strip() for t in open_tabs if t and t.strip())
            if open_tabs
            else None
        )
        typed_sources: list[tuple[ChunkType, str | None]] = [
            ("visual_summary", visual_summary),
            ("ui_text", ui_text),
            ("ocr_text", ocr_text),
            ("topic", effective_topic),
            ("open_tabs", open_tabs_text),
        ]

        pending_chunks: list[tuple[ChunkType, str]] = []
        for chunk_type, raw_text in typed_sources:
            if not raw_text:
                continue
            for piece in split_text_into_chunks(raw_text, self.config.chunk_max_chars):
                pending_chunks.append((chunk_type, piece))

        embeddings = (
            self.embedder.embed([text for _, text in pending_chunks])
            if pending_chunks
            else []
        )

        chunk_records = [
            ChunkRecord(
                chunk_id=f"chk_{uuid.uuid4().hex[:16]}",
                capture_id=linked_capture.capture_id,
                session_id=linked_capture.session_id,
                chunk_type=chunk_type,
                chunk_index=idx,
                content_text=text,
                embedding=pack_embedding(vec),
                embedding_dim=len(vec),
                created_at_ms=linked_capture.captured_at_ms,
            )
            for idx, ((chunk_type, text), vec) in enumerate(zip(pending_chunks, embeddings))
        ]

        insert_capture_with_chunks(self.conn, linked_capture, chunk_records)
        return IndexResult(
            indexed=True,
            capture_id=linked_capture.capture_id,
            chunk_count=len(chunk_records),
        )
