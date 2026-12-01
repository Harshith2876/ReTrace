"""Single-worker 'Latest-Frame-Wins' conflating async queue for Tier 3 VLM enrichment."""

from __future__ import annotations

import sqlite3
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from ghosttrace.capture.ram_capture import CapturedFrame, clone_frame_for_vlm
from ghosttrace.config import IndexingConfig, PrivacyConfig, VLMConfig, load_config
from ghosttrace.extractors.uia_windows import UIAContext
from ghosttrace.extractors.vlm_runner import (
    VLMCooldownTracker,
    VisionExtractor,
    VisionPayload,
    _wipe_bytearray,
)
from ghosttrace.privacy.privacy_gate import evaluate_privacy
from ghosttrace.storage.db import init_db
from ghosttrace.storage.indexer import CaptureIndexer, TextEmbedder


@dataclass
class VLMWorkItem:
    """In-RAM work payload waiting in the capacity-1 VLM slot."""

    capture_id: str
    frame: CapturedFrame | None
    uia: UIAContext
    ocr_text: str = ""
    image_buffer: bytearray | None = None
    enqueued_at_ms: int = 0

    def wipe(self) -> None:
        """Zero out mutable in-RAM pixel and byte buffers immediately."""
        if self.frame is not None:
            self.frame.wipe()
            self.frame = None
        if self.image_buffer is not None:
            _wipe_bytearray(self.image_buffer)
            self.image_buffer = None


class LatestFrameVLMQueue:
    """Single-worker async VLM queue holding a bounded ``capacity = 1`` conflating slot."""

    capacity: int = 1

    def __init__(
        self,
        extractor: VisionExtractor,
        *,
        db_path: str | Path | None = None,
        embedder: TextEmbedder | None = None,
        indexing_config: IndexingConfig | None = None,
        privacy_config: PrivacyConfig | None = None,
        vlm_config: VLMConfig | None = None,
        rate_limiter: VLMCooldownTracker | None = None,
        on_result: Callable[[VLMWorkItem, VisionPayload | None, float], None] | None = None,
        auto_start: bool = True,
    ) -> None:
        full_cfg = (
            load_config()
            if (indexing_config is None or privacy_config is None or vlm_config is None)
            else None
        )
        self.extractor = extractor
        self.db_path = db_path
        self.embedder = embedder
        self.indexing_config = (
            indexing_config if indexing_config is not None else full_cfg.indexing  # type: ignore[union-attr]
        )
        self.privacy_config = (
            privacy_config if privacy_config is not None else full_cfg.privacy  # type: ignore[union-attr]
        )
        self.vlm_config = vlm_config if vlm_config is not None else full_cfg.vlm  # type: ignore[union-attr]
        self.rate_limiter = rate_limiter
        self.on_result = on_result

        self._lock = threading.Lock()
        self._cv = threading.Condition(self._lock)
        self._pending: VLMWorkItem | None = None
        self._busy: bool = False
        self._stop_requested: bool = False
        self._thread: threading.Thread | None = None

        self.dropped_stale_frames: int = 0
        self.processed_count: int = 0
        self.enriched_count: int = 0
        self.privacy_dropped_count: int = 0

        if auto_start:
            self.start()

    @property
    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def start(self) -> None:
        """Start the single background VLM worker thread."""
        with self._cv:
            if self.is_running:
                return
            self._stop_requested = False
            self._thread = threading.Thread(
                target=self._worker_loop,
                name="ghosttrace-vlm-worker",
                daemon=True,
            )
            self._thread.start()

    def submit(
        self,
        *,
        capture_id: str,
        frame: CapturedFrame,
        uia: UIAContext,
        ocr_text: str = "",
        image_bytes: bytes | bytearray | None = None,
    ) -> bool:
        """Submit a copy of an in-RAM frame into the capacity-1 conflating slot.

        If a previous frame is still waiting in the slot, it is overwritten, its
        mutable RAM buffer is wiped immediately, and ``dropped_stale_frames`` is
        incremented.
        """
        with self._cv:
            if self._stop_requested:
                return False

        cloned_frame = clone_frame_for_vlm(frame, max_dim=self.vlm_config.vlm_max_dim)
        copied_buf = bytearray(image_bytes) if image_bytes is not None else None
        item = VLMWorkItem(
            capture_id=capture_id,
            frame=cloned_frame,
            uia=uia,
            ocr_text=ocr_text,
            image_buffer=copied_buf,
            enqueued_at_ms=int(time.time() * 1000),
        )

        with self._cv:
            if self._stop_requested:
                item.wipe()
                return False
            if self._pending is not None:
                superseded = self._pending
                self._pending = None
                superseded.wipe()
                self.dropped_stale_frames += 1
            self._pending = item
            self._cv.notify_all()
            return True

    def wait_idle(self, timeout: float = 5.0) -> bool:
        """Block until the waiting slot is empty and any active VLM call finishes."""
        deadline = time.monotonic() + max(0.0, timeout)
        with self._cv:
            while self._pending is not None or self._busy:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return False
                self._cv.wait(timeout=remaining)
            return True

    def stop(self, timeout: float = 5.0) -> None:
        """Cancel any waiting frame, wipe pending buffers, and join the worker thread."""
        with self._cv:
            self._stop_requested = True
            if self._pending is not None:
                try:
                    self._pending.wipe()
                finally:
                    self._pending = None
            self._cv.notify_all()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=timeout)

    def _open_worker_db(self) -> tuple[sqlite3.Connection | None, CaptureIndexer | None]:
        if self.db_path is None or str(self.db_path) == ":memory:":
            return None, None
        conn = init_db(self.db_path)
        indexer = CaptureIndexer(
            conn,
            embedder=self.embedder,
            config=self.indexing_config,
        )
        return conn, indexer

    def _worker_loop(self) -> None:
        worker_conn: sqlite3.Connection | None = None
        worker_indexer: CaptureIndexer | None = None
        try:
            worker_conn, worker_indexer = self._open_worker_db()
            while True:
                with self._cv:
                    while self._pending is None and not self._stop_requested:
                        self._cv.wait()
                    if self._stop_requested:
                        if self._pending is not None:
                            try:
                                self._pending.wipe()
                            finally:
                                self._pending = None
                        break
                    item = self._pending
                    self._pending = None
                    self._busy = True

                assert item is not None
                t0 = time.perf_counter()
                payload: VisionPayload | None = None
                try:
                    can_run = True
                    if self.rate_limiter is not None:
                        if not self.rate_limiter.can_call(
                            max_calls_per_min=self.vlm_config.vlm_max_calls_per_min
                        ):
                            can_run = False
                        else:
                            self.rate_limiter.record()
                    if can_run and item.frame is not None and not item.frame.wiped:
                        payload = self.extractor.extract(item.frame, item.uia, item.ocr_text)
                except Exception:
                    payload = None
                finally:
                    item.wipe()

                elapsed_ms = (time.perf_counter() - t0) * 1000.0

                if payload is not None and not self.privacy_config.bypass_privacy_gate:
                    final_privacy = evaluate_privacy(
                        item.uia.app_name,
                        item.uia.window_title,
                        item.uia.source_uri,
                        payload.visual_summary,
                        vlm_privacy_risk=payload.privacy_risk,
                        config=self.privacy_config,
                    )
                    if not final_privacy.allowed:
                        if worker_conn is not None:
                            with worker_conn:
                                worker_conn.execute(
                                    "DELETE FROM captures WHERE capture_id = ?",
                                    (item.capture_id,),
                                )
                        with self._cv:
                            self.privacy_dropped_count += 1
                        print(
                            f"[VLM_PRIVACY_DROP] capture_id={item.capture_id} "
                            f"reason={final_privacy.reason}",
                            flush=True,
                        )
                        payload = None

                if payload is not None and worker_conn is not None and worker_indexer is not None:
                    try:
                        worker_indexer.attach_visual_summary(
                            worker_conn,
                            item.capture_id,
                            payload,
                            max_payload_bytes=self.vlm_config.max_payload_bytes,
                        )
                        with self._cv:
                            self.enriched_count += 1
                        print(
                            f"[VLM_ENRICHED] capture_id={item.capture_id} "
                            f"screen_type={payload.screen_type} ms={elapsed_ms:.0f}",
                            flush=True,
                        )
                    except Exception as exc:
                        print(
                            f"[VLM_ENRICH_ERROR] capture_id={item.capture_id} error={exc}",
                            flush=True,
                        )

                if self.on_result is not None:
                    try:
                        self.on_result(item, payload, elapsed_ms)
                    except Exception:
                        pass

                with self._cv:
                    self.processed_count += 1
                    self._busy = False
                    self._cv.notify_all()
        finally:
            with self._cv:
                if self._pending is not None:
                    self._pending.wipe()
                    self._pending = None
                self._busy = False
                self._cv.notify_all()
            if worker_conn is not None:
                try:
                    worker_conn.close()
                except Exception:
                    pass
