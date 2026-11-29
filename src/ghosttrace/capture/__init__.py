"""Zero-disk RAM screen capture, media/power filtering, and pHash settle debouncing."""

from ghosttrace.capture.media_filter import (
    MediaFilterResult,
    PowerStatus,
    evaluate_media_filter,
    get_power_status,
    is_fullscreen_window,
)
from ghosttrace.capture.phash import (
    DebouncerDecision,
    SettleDebouncer,
    compute_dhash,
    compute_phash,
    hamming_distance,
)
from ghosttrace.capture.ram_capture import (
    CapturedFrame,
    FrameProvider,
    MssFrameProvider,
)

__all__ = [
    "CapturedFrame",
    "DebouncerDecision",
    "FrameProvider",
    "MediaFilterResult",
    "MssFrameProvider",
    "PowerStatus",
    "SettleDebouncer",
    "compute_dhash",
    "compute_phash",
    "evaluate_media_filter",
    "get_power_status",
    "hamming_distance",
    "is_fullscreen_window",
]
