"""Background capture daemon running the zero-disk ingestion pipeline on a worker thread."""

from __future__ import annotations

import contextlib
import ctypes
import sqlite3
import sys
import threading
from pathlib import Path
from typing import Callable, Iterator

from ghosttrace.config import GhostTraceConfig, load_config
from ghosttrace.pipeline import IngestionPipeline, TickResult
from ghosttrace.storage.db import init_db


@contextlib.contextmanager
def _windows_com_context() -> Iterator[None]:
    """Initialize Windows COM/UIA for the current worker thread and clean up on exit."""
    if sys.platform != "win32":
        yield
        return

    try:
        import uiautomation as auto  # type: ignore[import-not-found]

        with auto.UIAutomationInitializerInThread():
            yield
        return
    except Exception:
        pass

    ole32 = getattr(getattr(ctypes, "windll", None), "ole32", None)
    coinit_ok = False
    if ole32 is not None:
        try:
            hr = ole32.CoInitialize(None)
            coinit_ok = hr in (0, 1)
        except Exception:
            coinit_ok = False
    try:
        yield
    finally:
        if coinit_ok and ole32 is not None:
            try:
                ole32.CoUninitialize()
            except Exception:
                pass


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
        on_error: Callable[[Exception], None] | None = None,
        ui_active_event: threading.Event | None = None,
    ) -> None:
        self.db_path = db_path
        self.config = config if config is not None else load_config()
        self.poll_interval_s = max(0.01, poll_interval_s)
        self.pipeline_factory = pipeline_factory
        self.on_tick = on_tick
        self.on_error = on_error
        self.ui_active_event = ui_active_event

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
        with _windows_com_context():
            conn = init_db(self.db_path)
            pipeline: IngestionPipeline | None = None
            try:
                pipeline = (
                    self.pipeline_factory(conn, self.config)
                    if self.pipeline_factory is not None
                    else IngestionPipeline(conn, config=self.config, async_vlm=True)
                )
                was_ui_active = False
                while not self._stop_event.is_set():
                    if self.ui_active_event is not None and self.ui_active_event.is_set():
                        was_ui_active = True
                        self._stop_event.wait(0.25)
                        continue

                    if was_ui_active:
                        was_ui_active = False
                        if hasattr(pipeline, "debouncer") and hasattr(
                            pipeline.debouncer, "reset_timer"
                        ):
                            pipeline.debouncer.reset_timer()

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
                        if self.on_error is not None:
                            try:
                                self.on_error(exc)
                            except Exception:
                                pass
                        else:
                            print(f"[ERROR] tick failed: {exc}", flush=True)

                    self._stop_event.wait(self.poll_interval_s)
            finally:
                if pipeline is not None and hasattr(pipeline, "stop"):
                    try:
                        pipeline.stop()
                    except Exception:
                        pass
                conn.close()
