"""3-Tier OS-First + Selective VLM extraction router."""

from ghosttrace.extractors.ocr_router import (
    OCRProvider,
    WinOCRProvider,
    run_conditional_ocr,
    should_run_ocr,
)
from ghosttrace.extractors.uia_windows import (
    UIAContext,
    UIAProvider,
    WindowsUIAProvider,
    extract_youtube_timestamp_locator,
    normalize_source_metadata,
)
from ghosttrace.extractors.vlm_runner import (
    NullVisionExtractor,
    OllamaSmolVLMExtractor,
    VLMCooldownTracker,
    VisionExtractor,
    VisionPayload,
    should_run_vlm,
    summarize_text_snapshot,
)

__all__ = [
    "NullVisionExtractor",
    "OCRProvider",
    "OllamaSmolVLMExtractor",
    "UIAContext",
    "UIAProvider",
    "VLMCooldownTracker",
    "VisionExtractor",
    "VisionPayload",
    "WinOCRProvider",
    "WindowsUIAProvider",
    "extract_youtube_timestamp_locator",
    "normalize_source_metadata",
    "run_conditional_ocr",
    "should_run_ocr",
    "should_run_vlm",
    "summarize_text_snapshot",
]
