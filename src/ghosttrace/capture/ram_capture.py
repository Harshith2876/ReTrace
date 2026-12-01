"""Zero-disk in-RAM screen capture primitives."""

from __future__ import annotations

import io
import time
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np
from PIL import Image


@dataclass
class CapturedFrame:
    """Ephemeral in-RAM screen frame. Never written to disk."""

    rgb_array: np.ndarray | None
    width: int
    height: int
    captured_at_ms: int
    monitor_index: int = 1
    wiped: bool = False

    def to_pil(self) -> Image.Image:
        """Create an in-memory PIL Image view/copy of the RGB array."""
        if self.wiped or self.rgb_array is None:
            raise RuntimeError("Cannot read frame after buffer has been wiped.")
        return Image.fromarray(self.rgb_array, mode="RGB")

    def to_jpeg_bytes(self, quality: int = 80, max_dim: int | None = None) -> bytes:
        """Encode the in-RAM frame into JPEG bytes inside io.BytesIO (never disk)."""
        img = self.to_pil()
        buf = io.BytesIO()
        try:
            if max_dim is not None and max_dim > 0 and (img.width > max_dim or img.height > max_dim):
                resample = getattr(getattr(Image, "Resampling", Image), "LANCZOS", Image.BICUBIC)
                img.thumbnail((max_dim, max_dim), resample=resample)
            img.save(buf, format="JPEG", quality=quality)
            return buf.getvalue()
        finally:
            img.close()
            buf.close()

    def wipe(self) -> None:
        """Zero out pixel buffer memory and drop array references."""
        if self.rgb_array is not None:
            try:
                self.rgb_array.fill(0)
            except Exception:
                pass
        self.rgb_array = None
        self.wiped = True


class FrameProvider(Protocol):
    """Protocol for capturing a screen frame into RAM."""

    def capture_frame(self, timestamp_ms: int | None = None) -> CapturedFrame: ...


class MssFrameProvider:
    """Captures the active monitor strictly into RAM using ``mss``."""

    def __init__(self, monitor_index: int = 1) -> None:
        self.monitor_index = monitor_index

    def capture_frame(self, timestamp_ms: int | None = None) -> CapturedFrame:
        import mss  # type: ignore[import-not-found]

        ts = timestamp_ms if timestamp_ms is not None else int(time.time() * 1000)
        with mss.mss() as sct:
            monitors = sct.monitors
            idx = self.monitor_index if self.monitor_index < len(monitors) else 0
            shot = sct.grab(monitors[idx])
            # mss returns BGRA bytes; reshape and slice to contiguous RGB in RAM.
            bgra = np.frombuffer(shot.bgra, dtype=np.uint8).reshape(
                shot.height, shot.width, 4
            )
            rgb = np.ascontiguousarray(bgra[:, :, 2::-1])
            return CapturedFrame(
                rgb_array=rgb,
                width=shot.width,
                height=shot.height,
                captured_at_ms=ts,
                monitor_index=idx,
            )


def frame_from_pil(
    image: Image.Image,
    *,
    timestamp_ms: int | None = None,
    monitor_index: int = 1,
) -> CapturedFrame:
    """Helper to wrap an in-memory PIL Image as a ``CapturedFrame``."""
    ts = timestamp_ms if timestamp_ms is not None else int(time.time() * 1000)
    rgb_img = image.convert("RGB")
    arr = np.array(rgb_img, dtype=np.uint8, copy=True)
    return CapturedFrame(
        rgb_array=arr,
        width=arr.shape[1],
        height=arr.shape[0],
        captured_at_ms=ts,
        monitor_index=monitor_index,
    )


def clone_frame_for_vlm(frame: CapturedFrame, *, max_dim: int = 512) -> CapturedFrame:
    """Create an independent, downscaled in-RAM ``CapturedFrame`` copy for async VLM work."""
    if frame.wiped or frame.rgb_array is None:
        raise RuntimeError("Cannot clone frame after buffer has been wiped.")
    if max_dim > 0 and (frame.width > max_dim or frame.height > max_dim):
        img = frame.to_pil()
        try:
            resample = getattr(getattr(Image, "Resampling", Image), "LANCZOS", Image.BICUBIC)
            img.thumbnail((max_dim, max_dim), resample=resample)
            arr = np.array(img, dtype=np.uint8, copy=True)
        finally:
            img.close()
        return CapturedFrame(
            rgb_array=arr,
            width=int(arr.shape[1]),
            height=int(arr.shape[0]),
            captured_at_ms=frame.captured_at_ms,
            monitor_index=frame.monitor_index,
        )
    arr = np.array(frame.rgb_array, dtype=np.uint8, copy=True)
    return CapturedFrame(
        rgb_array=arr,
        width=int(arr.shape[1]),
        height=int(arr.shape[0]),
        captured_at_ms=frame.captured_at_ms,
        monitor_index=frame.monitor_index,
    )
