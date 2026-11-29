"""Background capture daemon running the zero-disk ingestion pipeline on a worker thread."""

from __future__ import annotations

import sqlite3
import threading
from pathlib import Path
from typing import Callable

from ghosttrace.config import GhostTraceConfig, load_config
from ghosttrace.pipeline import IngestionPipeline, TickResult
from ghosttrace.storage.db import init_db


class CaptureDaemon:
    """Dedicated worker-thread daemon driving periodic ``IngestionPipeline.tick()`` cycles."""

    def __init__(
        self,
        db_path: str | Path,
        *,
        config: GhostTraceConfig | None = None,
        poll_interval_s: float = 0.5,
        pipeline_factory: Callable[[sqlite3.Connection, GhostTraceConfig], IngestionPipeline]
        | None = None,
        on_tick: Callable[[TickResult], None] | None = None,
    ) -> None:
        self.db_path = db_path
        self.config = config if config is not None else load_config()
        self.poll_interval_s = max(0.01, poll_interval_s)
        self.pipeline_factory = pipeline_factory
        self.on_tick = on_tick

        self._stop_event = threading.Event()
        self._pause_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()

        self.tick_count: int = 0
        self.indexed_count: int = 0
        self.last_result: TickResult | None = None
        self.last_error: str | None = None

    @property
    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    @property
    def is_paused(self) -> bool:
        return self._pause_event.is_set()

    def pause(self) -> None:
        """Pause background capture ticks without stopping the worker thread."""
        self._pause_event.set()

    def resume(self) -> None:
        """Resume background capture ticks."""
        self._pause_event.clear()

    def start(self) -> None:
        """Start the dedicated background capture worker thread."""
        if self.is_running:
            return
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._run_loop,
            name="ghosttrace-capture-daemon",
            daemon=True,
        )
        self._thread.start()

    def stop(self, timeout: float = 3.0) -> None:
        """Signal graceful shutdown and wait for the worker thread to exit."""
        self._stop_event.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=timeout)

    def _run_loop(self) -> None:
        conn = init_db(self.db_path)
        try:
            pipeline = (
                self.pipeline_factory(conn, self.config)
                if self.pipeline_factory is not None
                else IngestionPipeline(conn, config=self.config)
            )
            while not self._stop_event.is_set():
                if self._pause_event.is_set():
                    self._stop_event.wait(self.poll_interval_s)
                    continue

                try:
                    result = pipeline.tick()
                    with self._lock:
                        self.tick_count += 1
                        if result.status == "indexed":
                            self.indexed_count += 1
                        self.last_result = result
                        self.last_error = None
                    if self.on_tick is not None:
                        self.on_tick(result)
                except Exception as exc:
                    with self._lock:
                        self.last_error = repr(exc)

                self._stop_event.wait(self.poll_interval_s)
        finally:
            conn.close()
