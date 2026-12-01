"""Stage 2 ingestion filter: pure Pillow/NumPy perceptual hashing and settle debouncer."""

from __future__ import annotations

from collections import deque

import numpy as np
from PIL import Image
from pydantic import BaseModel

from ghosttrace.config import CaptureConfig, load_config


def _to_grayscale_pil(image: np.ndarray | Image.Image) -> Image.Image:
    if isinstance(image, Image.Image):
        return image.convert("L")
    return Image.fromarray(image).convert("L")


def compute_dhash(image: np.ndarray | Image.Image) -> str:
    """Compute a 64-bit difference hash (dHash) as a 16-char hex string."""
    gray = _to_grayscale_pil(image).resize((9, 8), Image.Resampling.BILINEAR)
    pixels = np.asarray(gray, dtype=np.int16)
    diff = pixels[:, 1:] > pixels[:, :-1]
    bits = diff.flatten()
    value = 0
    for bit in bits:
        value = (value << 1) | int(bool(bit))
    return f"{value:016x}"


def compute_phash(image: np.ndarray | Image.Image) -> str:
    """Compute a 64-bit DCT perceptual hash (pHash) using pure Pillow + NumPy."""
    gray = _to_grayscale_pil(image).resize((32, 32), Image.Resampling.BILINEAR)
    matrix = np.asarray(gray, dtype=np.float64)

    # 2D Type-II DCT on 32x32 block using orthonormal basis C
    n = 32
    k = np.arange(n)[:, None]
    x = np.arange(n)[None, :]
    basis = np.cos(np.pi * (2.0 * x + 1.0) * k / (2.0 * n))
    basis[0, :] *= 1.0 / np.sqrt(n)
    basis[1:, :] *= np.sqrt(2.0 / n)

    dct = basis @ matrix @ basis.T
    low_freq = dct[:8, :8].flatten()
    # Exclude DC term [0] when computing median threshold
    median = float(np.median(low_freq[1:]))

    value = 0
    for coef in low_freq:
        value = (value << 1) | (1 if coef > median else 0)
    return f"{value:016x}"


def hamming_distance(hex_a: str, hex_b: str) -> int:
    """Compute bitwise Hamming distance between two 64-bit hex hashes."""
    return (int(hex_a, 16) ^ int(hex_b, 16)).bit_count()


class DebouncerDecision(BaseModel):
    """Outcome of a single ``SettleDebouncer.update()`` tick."""

    emit: bool
    phash_hex: str
    hamming_distance: int | None = None
    reason: str


class SettleDebouncer:
    """Stateful Stage 2 gate suppressing rapid motion and enforcing settle + rate limits."""

    def __init__(self, config: CaptureConfig | None = None) -> None:
        self.config = config if config is not None else load_config().capture
        self._last_emitted_phash: str | None = None
        self._last_seen_phash: str | None = None
        self._pending_phash: str | None = None
        self._pending_since_ms: int | None = None
        self._emitted_timestamps_ms: deque[int] = deque()

    def reset_timer(self) -> None:
        """Reset the settle debounce timer so the next frame waits a full settle window."""
        self._last_seen_phash = None
        self._pending_phash = None
        self._pending_since_ms = None

    def _prune_rate_window(self, now_ms: int) -> None:
        cutoff = now_ms - 60_000
        while self._emitted_timestamps_ms and self._emitted_timestamps_ms[0] <= cutoff:
            self._emitted_timestamps_ms.popleft()

    def update(
        self,
        phash_hex: str,
        timestamp_ms: int,
        *,
        debounce_multiplier: float = 1.0,
    ) -> DebouncerDecision:
        """Process a frame hash at ``timestamp_ms`` and decide whether to emit."""
        settle_ms = int(self.config.settle_debounce_ms * debounce_multiplier)

        if self._last_seen_phash is None:
            self._last_seen_phash = phash_hex
            self._pending_phash = phash_hex
            self._pending_since_ms = timestamp_ms
            return DebouncerDecision(
                emit=False,
                phash_hex=phash_hex,
                hamming_distance=None,
                reason="Initial frame observed; waiting for settle debounce.",
            )

        step_dist = hamming_distance(phash_hex, self._last_seen_phash)
        self._last_seen_phash = phash_hex

        if step_dist > self.config.phash_rapid_motion_bits:
            self._pending_phash = phash_hex
            self._pending_since_ms = timestamp_ms
            return DebouncerDecision(
                emit=False,
                phash_hex=phash_hex,
                hamming_distance=step_dist,
                reason=(
                    f"Rapid scroll/motion detected (hamming={step_dist} > "
                    f"{self.config.phash_rapid_motion_bits}); resetting settle timer."
                ),
            )

        if step_dist >= self.config.phash_min_change_bits:
            self._pending_phash = phash_hex
            self._pending_since_ms = timestamp_ms
            return DebouncerDecision(
                emit=False,
                phash_hex=phash_hex,
                hamming_distance=step_dist,
                reason=f"Meaningful visual change (hamming={step_dist}); waiting for settle.",
            )

        # Frame is stable relative to the immediately preceding observation.
        if self._pending_phash is None or self._pending_since_ms is None:
            return DebouncerDecision(
                emit=False,
                phash_hex=phash_hex,
                hamming_distance=step_dist,
                reason="Screen unchanged since last emission.",
            )

        if self._last_emitted_phash is not None:
            dist_from_emitted = hamming_distance(self._pending_phash, self._last_emitted_phash)
            if dist_from_emitted < self.config.phash_min_change_bits:
                self._pending_phash = None
                self._pending_since_ms = None
                return DebouncerDecision(
                    emit=False,
                    phash_hex=phash_hex,
                    hamming_distance=dist_from_emitted,
                    reason="Screen matches previously emitted state.",
                )

        elapsed_ms = timestamp_ms - self._pending_since_ms
        if elapsed_ms < settle_ms:
            return DebouncerDecision(
                emit=False,
                phash_hex=phash_hex,
                hamming_distance=step_dist,
                reason=f"Settling ({elapsed_ms}ms < {settle_ms}ms).",
            )

        self._prune_rate_window(timestamp_ms)
        if len(self._emitted_timestamps_ms) >= self.config.max_extractions_per_min:
            return DebouncerDecision(
                emit=False,
                phash_hex=phash_hex,
                hamming_distance=step_dist,
                reason=(
                    f"Rate limit reached ({self.config.max_extractions_per_min} "
                    "extractions/min)."
                ),
            )

        dist_out = (
            hamming_distance(phash_hex, self._last_emitted_phash)
            if self._last_emitted_phash is not None
            else None
        )
        self._last_emitted_phash = phash_hex
        self._pending_phash = None
        self._pending_since_ms = None
        self._emitted_timestamps_ms.append(timestamp_ms)

        return DebouncerDecision(
            emit=True,
            phash_hex=phash_hex,
            hamming_distance=dist_out,
            reason=f"Frame settled for {elapsed_ms}ms and cleared rate limit.",
        )
