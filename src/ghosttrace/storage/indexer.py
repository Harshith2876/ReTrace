"""Parent-child capture chunking, offline embeddings, and duplicate suppression."""

from __future__ import annotations

import hashlib
import json
import math
import re
import sqlite3
import struct
import threading
import uuid
from typing import Any, Protocol, Sequence
from urllib.parse import urlparse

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
        self._lock = threading.Lock()

    @property
    def dim(self) -> int:
        if self._dim is None:
            probe = self.embed(["dimension probe"])
            self._dim = len(probe[0]) if probe else 384
        return self._dim

    def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        with self._lock:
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


_SHOPPING_DOMAIN_FRAGMENTS = ("myntra.com", "amazon.", "flipkart.com", "ajio.com")
_MRP_RE = re.compile(
    r"(?i)\bM\.?R\.?P\.?\s*:?\s*(₹|Rs\.?|INR|\$)?\s*([0-9][0-9,]*(?:\.[0-9]{1,2})?)\b"
)
_EXPLICIT_PRICE_RE = re.compile(
    r"(?i)(?:best\s+price|deal\s+price|offer\s+price|selling\s+price|price)\s*:?\s*(₹|Rs\.?|INR|\$)\s*([0-9][0-9,]*(?:\.[0-9]{1,2})?)\b"
)
_CURRENCY_AMOUNT_RE = re.compile(
    r"(?i)(₹|Rs\.?|INR|\$)\s*([0-9][0-9,]*(?:\.[0-9]{1,2})?)\b"
)
_DISCOUNT_RE = re.compile(
    r"(?i)(?:\b(\d{1,2})\s*%\s*OFF\b|\(\s*-\s*(\d{1,2})\s*%\s*\))"
)
_COUPON_RE = re.compile(
    r"(?i)\b(?:apply\s+coupon|coupon(?:\s+code)?|promo(?:\s+code)?|use\s+code|with\s+code)\b\s*[:\-]?\s*([A-Z0-9][A-Z0-9_-]{3,19})\b"
)


def is_shopping_domain(source_uri: str | None) -> bool:
    """Return True if ``source_uri`` belongs to a supported e-commerce domain."""
    if not source_uri or not source_uri.strip():
        return False
    raw = source_uri.strip().lower()
    parsed = urlparse(raw if "://" in raw else f"https://{raw}")
    host = (parsed.hostname or "").lower()
    return any(dom in host for dom in _SHOPPING_DOMAIN_FRAGMENTS)


def _format_currency_value(currency: str | None, amount: str) -> str:
    curr = (currency or "₹").strip()
    if curr == "₹":
        return f"₹{amount}"
    if curr == "$":
        return f"${amount}"
    if curr.lower() in {"rs", "rs.", "inr"}:
        return f"Rs. {amount}"
    return f"{curr}{amount}"


def extract_shopping_product_meta(text: str, source_uri: str | None) -> dict[str, str]:
    """Deterministically extract ``price``, ``mrp``, ``discount``, and ``coupon`` (<1 ms)."""
    if not is_shopping_domain(source_uri) or not text or not text.strip():
        return {}

    from ghosttrace.extractors.ocr_router import normalize_ocr_currency_noise

    normalized = normalize_ocr_currency_noise(text)
    meta: dict[str, str] = {}

    mrp_match = _MRP_RE.search(normalized)
    if mrp_match:
        meta["mrp"] = _format_currency_value(mrp_match.group(1), mrp_match.group(2))

    # Mask MRP spans before scanning for selling price so MRP isn't double-counted.
    masked_text = _MRP_RE.sub(" ", normalized)
    price_match = _EXPLICIT_PRICE_RE.search(masked_text) or _CURRENCY_AMOUNT_RE.search(masked_text)
    if price_match:
        meta["price"] = _format_currency_value(price_match.group(1), price_match.group(2))

    disc_match = _DISCOUNT_RE.search(normalized)
    if disc_match:
        pct = disc_match.group(1) or disc_match.group(2)
        if pct:
            meta["discount"] = f"{pct}% OFF"

    for coupon_match in _COUPON_RE.finditer(normalized):
        code = coupon_match.group(1).strip()
        if code == code.upper() and any(ch.isalpha() for ch in code):
            meta["coupon"] = code
            break

    return meta


def format_product_meta_line(product_meta: dict[str, Any] | None) -> str:
    """Format a compact ``[Price: ... | MRP: ... | Discount: ...]`` header line."""
    if not isinstance(product_meta, dict):
        return ""
    if not any(str(product_meta.get(k) or "").strip() for k in ("price", "mrp", "discount")):
        return ""
    parts: list[str] = []
    if str(product_meta.get("price") or "").strip():
        parts.append(f"Price: {str(product_meta['price']).strip()}")
    if str(product_meta.get("mrp") or "").strip():
        parts.append(f"MRP: {str(product_meta['mrp']).strip()}")
    if str(product_meta.get("discount") or "").strip():
        parts.append(f"Discount: {str(product_meta['discount']).strip()}")
    if str(product_meta.get("coupon") or "").strip():
        parts.append(f"Coupon: {str(product_meta['coupon']).strip()}")
    return "[" + " | ".join(parts) + "]" if parts else ""


def get_latest_product_meta_for_uri(conn: sqlite3.Connection, source_uri: str | None) -> dict[str, str]:
    """Fetch most recent ``product_meta`` fields recorded for the exact same ``source_uri``."""
    if not source_uri or not source_uri.strip():
        return {}
    rows = conn.execute(
        """
        SELECT structured_json
        FROM captures
        WHERE is_deleted = 0
          AND source_uri = ?
          AND structured_json IS NOT NULL
        ORDER BY captured_at_ms DESC, rowid DESC
        LIMIT 10
        """,
        (source_uri.strip(),),
    ).fetchall()
    for row in rows:
        try:
            parsed = json.loads(row["structured_json"])
        except Exception:
            continue
        if isinstance(parsed, dict) and isinstance(parsed.get("product_meta"), dict):
            return {
                str(k): str(v)
                for k, v in parsed["product_meta"].items()
                if isinstance(k, str) and v is not None and str(v).strip()
            }
    return {}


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
        self._embed_lock = threading.Lock()

    def _embed_texts(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        with self._embed_lock:
            return self.embedder.embed(texts)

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

        if is_shopping_domain(linked_capture.source_uri):
            existing_struct: dict[str, Any] = {}
            if linked_capture.structured_json:
                try:
                    parsed_struct = json.loads(linked_capture.structured_json)
                    if isinstance(parsed_struct, dict):
                        existing_struct = parsed_struct
                except Exception:
                    existing_struct = {}

            current_pm = (
                dict(existing_struct.get("product_meta", {}))
                if isinstance(existing_struct.get("product_meta"), dict)
                else {}
            )
            uia_meta_text = "\n".join(
                part
                for part in (linked_capture.window_title, ui_text)
                if part and part.strip()
            )
            extracted_pm = extract_shopping_product_meta(
                uia_meta_text,
                linked_capture.source_uri,
            )
            if ocr_text and ocr_text.strip():
                ocr_pm = extract_shopping_product_meta(ocr_text, linked_capture.source_uri)
                for k, v in ocr_pm.items():
                    if not extracted_pm.get(k):
                        extracted_pm[k] = v
            for k, v in extracted_pm.items():
                if not current_pm.get(k):
                    current_pm[k] = v

            inherited_pm = get_latest_product_meta_for_uri(self.conn, linked_capture.source_uri)
            for k in ("price", "mrp", "discount", "coupon"):
                if not current_pm.get(k) and inherited_pm.get(k):
                    current_pm[k] = inherited_pm[k]

            if current_pm:
                existing_struct["product_meta"] = current_pm
                linked_capture = linked_capture.model_copy(
                    update={
                        "structured_json": json.dumps(
                            existing_struct, ensure_ascii=False, separators=(",", ":")
                        )
                    }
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

        embeddings = self._embed_texts([text for _, text in pending_chunks])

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

    def attach_visual_summary(
        self,
        conn_or_capture_id: sqlite3.Connection | str,
        capture_id_or_result: str | Any,
        vlm_result: Any | None = None,
        *,
        max_payload_bytes: int = 1800,
    ) -> int:
        """Attach async VLM structured metadata + embedded chunks to an existing capture."""
        if isinstance(conn_or_capture_id, sqlite3.Connection):
            active_conn = conn_or_capture_id
            capture_id = str(capture_id_or_result)
            payload = vlm_result
        else:
            active_conn = self.conn
            capture_id = str(conn_or_capture_id)
            payload = capture_id_or_result

        if payload is None:
            return 0

        if hasattr(payload, "to_compact_json"):
            vlm_dict = json.loads(payload.to_compact_json(max_bytes=max_payload_bytes))
            visual_summary = str(getattr(payload, "visual_summary", "") or "").strip()
            raw_entities = list(getattr(payload, "key_entities", []) or [])
        elif hasattr(payload, "model_dump"):
            vlm_dict = dict(payload.model_dump())
            visual_summary = str(vlm_dict.get("visual_summary", "") or "").strip()
            raw_entities = list(vlm_dict.get("key_entities", []) or [])
        elif isinstance(payload, dict):
            vlm_dict = dict(payload)
            visual_summary = str(vlm_dict.get("visual_summary", "") or "").strip()
            raw_entities = list(vlm_dict.get("key_entities", []) or [])
        else:
            return 0

        dedup_entities: list[str] = []
        seen_ent: set[str] = set()
        for ent in raw_entities:
            cleaned = " ".join(str(ent).split()).strip()
            if cleaned and cleaned.lower() not in seen_ent:
                seen_ent.add(cleaned.lower())
                dedup_entities.append(cleaned)

        row = active_conn.execute(
            """
            SELECT capture_id, session_id, captured_at_ms, extraction_route, structured_json, is_deleted
            FROM captures
            WHERE capture_id = ?
            """,
            (capture_id,),
        ).fetchone()
        if row is None or bool(row["is_deleted"]):
            return 0

        existing_json: dict[str, Any] = {}
        if row["structured_json"]:
            try:
                parsed = json.loads(row["structured_json"])
                if isinstance(parsed, dict):
                    existing_json = parsed
            except Exception:
                existing_json = {}

        merged_json = {**existing_json, **vlm_dict}
        structured_json_str = json.dumps(merged_json, ensure_ascii=False, separators=(",", ":"))

        route_parts = [p for p in str(row["extraction_route"] or "").split("+") if p]
        if "vlm" not in route_parts:
            route_parts.append("vlm")
        new_route = "+".join(route_parts) if route_parts else "vlm"

        pending_chunks: list[tuple[ChunkType, str]] = []
        if visual_summary:
            for piece in split_text_into_chunks(visual_summary, self.config.chunk_max_chars):
                pending_chunks.append(("visual_summary", piece))
        if dedup_entities:
            entities_text = "Entities: " + ", ".join(dedup_entities)
            for piece in split_text_into_chunks(entities_text, self.config.chunk_max_chars):
                pending_chunks.append(("entities", piece))

        embeddings = self._embed_texts([text for _, text in pending_chunks])

        with active_conn:
            active_conn.execute(
                """
                UPDATE captures
                SET structured_json = ?, extraction_route = ?
                WHERE capture_id = ?
                """,
                (structured_json_str, new_route, capture_id),
            )
            active_conn.execute(
                """
                DELETE FROM chunks
                WHERE capture_id = ? AND chunk_type IN ('visual_summary', 'entities')
                """,
                (capture_id,),
            )
            max_idx_row = active_conn.execute(
                "SELECT COALESCE(MAX(chunk_index), -1) AS max_idx FROM chunks WHERE capture_id = ?",
                (capture_id,),
            ).fetchone()
            base_idx = int(max_idx_row["max_idx"]) + 1 if max_idx_row is not None else 0

            if pending_chunks:
                active_conn.executemany(
                    """
                    INSERT INTO chunks (
                        chunk_id,
                        capture_id,
                        session_id,
                        chunk_type,
                        chunk_index,
                        content_text,
                        embedding,
                        embedding_dim,
                        created_at_ms
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    [
                        (
                            f"chk_{uuid.uuid4().hex[:16]}",
                            capture_id,
                            str(row["session_id"]),
                            chunk_type,
                            base_idx + offset,
                            text,
                            pack_embedding(vec),
                            len(vec),
                            int(row["captured_at_ms"]),
                        )
                        for offset, ((chunk_type, text), vec) in enumerate(
                            zip(pending_chunks, embeddings)
                        )
                    ],
                )
        return len(pending_chunks)


def attach_visual_summary(
    conn: sqlite3.Connection,
    capture_id: str,
    vlm_result: Any,
    *,
    embedder: TextEmbedder | None = None,
    config: IndexingConfig | None = None,
    max_payload_bytes: int = 1800,
) -> int:
    """Module-level convenience helper to attach async VLM enrichment to SQLite."""
    indexer = CaptureIndexer(conn, embedder=embedder, config=config)
    return indexer.attach_visual_summary(
        conn,
        capture_id,
        vlm_result,
        max_payload_bytes=max_payload_bytes,
    )


def get_capture_on_demand_summary(conn: sqlite3.Connection, capture_id: str) -> str | None:
    """Return cached ``structured_json['on_demand_summary']`` for ``capture_id``, if present."""
    row = conn.execute(
        "SELECT structured_json FROM captures WHERE capture_id = ? AND is_deleted = 0",
        (capture_id,),
    ).fetchone()
    if row is None or not row["structured_json"]:
        return None
    try:
        parsed = json.loads(row["structured_json"])
        if isinstance(parsed, dict):
            val = parsed.get("on_demand_summary")
            if isinstance(val, str) and val.strip():
                return val.strip()
    except Exception:
        pass
    return None


def save_capture_on_demand_summary(
    conn: sqlite3.Connection,
    capture_id: str,
    summary: str,
) -> bool:
    """Persist ``structured_json['on_demand_summary']`` into ``captures`` safely."""
    cleaned = (summary or "").strip()
    if not cleaned:
        return False
    row = conn.execute(
        "SELECT structured_json FROM captures WHERE capture_id = ? AND is_deleted = 0",
        (capture_id,),
    ).fetchone()
    if row is None:
        return False

    existing: dict[str, Any] = {}
    if row["structured_json"]:
        try:
            parsed = json.loads(row["structured_json"])
            if isinstance(parsed, dict):
                existing = parsed
        except Exception:
            existing = {}

    existing["on_demand_summary"] = cleaned
    encoded = json.dumps(existing, ensure_ascii=False, separators=(",", ":"))
    with conn:
        cur = conn.execute(
            "UPDATE captures SET structured_json = ? WHERE capture_id = ?",
            (encoded, capture_id),
        )
    return cur.rowcount > 0
