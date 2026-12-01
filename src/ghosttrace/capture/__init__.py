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
    clone_frame_for_vlm,
    frame_from_pil,
)
from ghosttrace.capture.vlm_queue import LatestFrameVLMQueue, VLMWorkItem

__all__ = [
    "CapturedFrame",
    "DebouncerDecision",
    "FrameProvider",
    "LatestFrameVLMQueue",
    "MediaFilterResult",
    "MssFrameProvider",
    "PowerStatus",
    "SettleDebouncer",
    "VLMWorkItem",
    "clone_frame_for_vlm",
    "compute_dhash",
    "compute_phash",
    "evaluate_media_filter",
    "frame_from_pil",
    "get_power_status",
    "hamming_distance",
    "is_fullscreen_window",
]
