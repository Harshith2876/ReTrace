"""Configuration loader for GhostTrace."""

from __future__ import annotations

import os
import tomllib
from pathlib import Path

from typing import Any

from pydantic import BaseModel, Field, model_validator

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = _PROJECT_ROOT / "config" / "default.toml"
DEFAULT_DB_PATH = "data/ghosttrace.sqlite3"


class StorageConfig(BaseModel):
    """Database storage configuration."""

    db_path: str = DEFAULT_DB_PATH


class CaptureConfig(BaseModel):
    """Capture, allowlist, media filter, battery, and debounce defaults."""

    settle_debounce_ms: int = 1800
    max_extractions_per_min: int = 12
    allowed_apps: list[str] = Field(default_factory=list)
    bypass_media_filter: bool = False
    phash_min_change_bits: int = 4
    phash_rapid_motion_bits: int = 16
    low_battery_percent: int = 20
    low_battery_debounce_multiplier: float = 2.0
    media_blocked_apps: list[str] = Field(
        default_factory=lambda: [
            "vlc.exe",
            "mpv.exe",
            "wmplayer.exe",
            "potplayermini64.exe",
            "netflix.exe",
        ]
    )
    blocked_media_apps: list[str] = Field(
        default_factory=lambda: [
            "vlc.exe",
            "mpv.exe",
            "wmplayer.exe",
            "potplayermini64.exe",
            "netflix.exe",
        ]
    )
    fullscreen_media_domains: list[str] = Field(
        default_factory=lambda: [
            "netflix.com",
            "primevideo.com",
            "hotstar.com",
            "twitch.tv",
            "disneyplus.com",
            "hulu.com",
        ]
    )
    media_blocked_title_keywords: list[str] = Field(
        default_factory=lambda: [
            "netflix",
            "twitch",
            "reels",
            "shorts",
            "tiktok",
            "disney+",
            "prime video",
            "hulu",
            "vlc media player",
        ]
    )
    idle_lock_titles: list[str] = Field(
        default_factory=lambda: [
            "windows default lock screen",
            "lockapp",
            "screen saver",
        ]
    )


class ExtractionConfig(BaseModel):
    """Tier 1/2 OS-first UIA and conditional OCR routing settings."""

    min_uia_text_chars: int = 80
    ocr_force_apps: list[str] = Field(
        default_factory=lambda: [
            "acrobat.exe",
            "acrord32.exe",
            "foxitpdfreader.exe",
            "sumatrapdf.exe",
            "photos.exe",
            "mspaint.exe",
            "figma.exe",
            "code.exe",
            "windowsterminal.exe",
            "powershell.exe",
            "pwsh.exe",
            "cmd.exe",
        ]
    )
    ocr_force_title_keywords: list[str] = Field(
        default_factory=lambda: [
            ".pdf",
            "pdf",
            "figma",
            "miro",
            "excalidraw",
            "whiteboard",
            "canvas",
            "image viewer",
        ]
    )


class VLMConfig(BaseModel):
    """Tier 3 selective local VLM (Ollama SmolVLM2) configuration."""

    vlm_enabled: bool = True
    vlm_model: str = "hf.co/ggml-org/SmolVLM2-256M-Video-Instruct-GGUF:Q8_0"
    summary_model: str | None = "qwen2.5:0.5b"
    vlm_max_dim: int = 512
    vlm_max_calls_per_min: int = 5
    vlm_max_calls_per_min_battery: int = 2
    vlm_timeout_sec: float = 25.0
    vlm_pause_on_battery: bool = False
    vlm_pause_on_low_battery: bool = True
    vlm_low_battery_percent: int = 30
    vlm_low_battery_hysteresis_percent: int = 3
    max_payload_bytes: int = 1800
    jpeg_quality: int = 80
    eligible_apps: list[str] = Field(
        default_factory=lambda: [
            "photos.exe",
            "microsoft.photos.exe",
            "screensketch.exe",
            "powerpnt.exe",
            "spotify.exe",
            "figma.exe",
            "mspaint.exe",
        ]
    )
    eligible_categories: list[str] = Field(
        default_factory=lambda: [
            "diagram",
            "chart",
            "shopping",
            "slides",
            "presentation",
            "design",
            "browser_visual",
        ]
    )
    eligible_title_keywords: list[str] = Field(
        default_factory=lambda: [
            "figma",
            "miro",
            "excalidraw",
            "mermaid",
            "draw.io",
            "lucidchart",
            "powerpoint",
            "google slides",
            "keynote",
            "slides",
            "myntra",
            "amazon",
            "flipkart",
            "ajio",
            "ebay",
            "etsy",
            "shopify",
            "diagram",
            "flowchart",
            "chart",
            "dashboard",
            "grafana",
            "architecture",
            "whiteboard",
            "canvas",
        ]
    )
    skip_plain_apps: list[str] = Field(
        default_factory=lambda: [
            "windowsterminal.exe",
            "powershell.exe",
            "pwsh.exe",
            "cmd.exe",
            "explorer.exe",
            "notepad.exe",
            "notepad++.exe",
            "code.exe",
            "devenv.exe",
            "pycharm64.exe",
        ]
    )

    @model_validator(mode="before")
    @classmethod
    def _normalize_legacy_vlm_keys(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        copied = dict(data)
        if "model_name" in copied and "vlm_model" not in copied:
            copied["vlm_model"] = copied.pop("model_name")
        if "pause_on_low_battery" in copied and "vlm_pause_on_low_battery" not in copied:
            copied["vlm_pause_on_low_battery"] = copied.pop("pause_on_low_battery")
        return copied

    @property
    def resolved_summary_model(self) -> str:
        if self.summary_model and self.summary_model.strip():
            return self.summary_model.strip()
        return self.vlm_model

    @property
    def model_name(self) -> str:
        return self.vlm_model

    @model_name.setter
    def model_name(self, value: str) -> None:
        self.vlm_model = value

    @property
    def pause_on_low_battery(self) -> bool:
        return self.vlm_pause_on_low_battery

    @pause_on_low_battery.setter
    def pause_on_low_battery(self, value: bool) -> None:
        self.vlm_pause_on_low_battery = value


class SessionConfig(BaseModel):
    """Session tracking and rolling topic settings."""

    inactivity_timeout_ms: int = 300_000
    max_topic_length: int = 240


class IndexingConfig(BaseModel):
    """Chunking, embedding, and near-duplicate suppression settings."""

    embedding_backend: str = "hash"
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    embedding_cache_dir: str = "D:/GhostTraceModels"
    embedding_dim: int = 128
    dedup_phash_max_distance: int = 4
    dedup_cosine_threshold: float = 0.96
    chunk_max_chars: int = 600


class RecallConfig(BaseModel):
    """Hybrid search, Spotlight hotkey, and Reciprocal Rank Fusion settings."""

    hotkey: str = "alt+space"
    top_k: int = 5
    expand_neighbors: bool = True
    rrf_k: int = 60
    bm25_top_k: int = 20
    vector_top_k: int = 20
    default_limit: int = 10
    min_semantic_score: float = 0.28
    max_occurrences: int = 5
    episode_gap_minutes: int = 20


class UIConfig(BaseModel):
    """Spotlight UI pagination and widget cap settings."""

    timeline_page_size: int = 10
    max_rendered_cards: int = 100


class PrivacyConfig(BaseModel):
    """Privacy gate blocklists and secret detection settings."""

    bypass_privacy_gate: bool = False
    ignore_url_slugs: bool = True
    blocked_window_keywords: list[str] = Field(default_factory=list)
    blocked_title_keywords: list[str] = Field(default_factory=list)
    blocked_domains: list[str] = Field(default_factory=list)
    secret_patterns: list[str] = Field(default_factory=list)
    entropy_threshold: float = 4.3
    min_entropy_token_length: int = 24


class GhostTraceConfig(BaseModel):
    """Top-level GhostTrace runtime configuration."""

    storage: StorageConfig = Field(default_factory=StorageConfig)
    capture: CaptureConfig = Field(default_factory=CaptureConfig)
    extraction: ExtractionConfig = Field(default_factory=ExtractionConfig)
    vlm: VLMConfig = Field(default_factory=VLMConfig)
    session: SessionConfig = Field(default_factory=SessionConfig)
    indexing: IndexingConfig = Field(default_factory=IndexingConfig)
    recall: RecallConfig = Field(default_factory=RecallConfig)
    ui: UIConfig = Field(default_factory=UIConfig)
    privacy: PrivacyConfig = Field(default_factory=PrivacyConfig)

    def resolve_db_path(self, base_dir: Path | None = None) -> Path | str:
        """Return a resolved filesystem Path for db_path, or ':memory:' unchanged."""
        if self.storage.db_path == ":memory:":
            return ":memory:"
        path = Path(self.storage.db_path)
        if path.is_absolute():
            return path
        root = base_dir if base_dir is not None else _PROJECT_ROOT
        return root / path


def load_config(
    config_path: str | Path | None = None,
    db_path_override: str | Path | None = None,
) -> GhostTraceConfig:
    """Load configuration from a TOML file with optional runtime overrides.

    Resolution order for config file:
    1. Explicit ``config_path`` argument
    2. ``GHOSTTRACE_CONFIG`` environment variable
    3. ``config/default.toml`` in the project root (if present; otherwise defaults)

    Resolution order for ``storage.db_path``:
    1. Explicit ``db_path_override`` argument
    2. ``GHOSTTRACE_DB_PATH`` environment variable
    3. Value from the loaded TOML file (defaulting to ``data/ghosttrace.sqlite3``)
    """
    env_config = os.environ.get("GHOSTTRACE_CONFIG")
    resolved_cfg_path = (
        Path(config_path)
        if config_path is not None
        else Path(env_config)
        if env_config
        else DEFAULT_CONFIG_PATH
    )

    raw_data: dict = {}
    if resolved_cfg_path.exists():
        with resolved_cfg_path.open("rb") as f:
            raw_data = tomllib.load(f)

    config = GhostTraceConfig.model_validate(raw_data)

    env_db_path = os.environ.get("GHOSTTRACE_DB_PATH")
    if db_path_override is not None:
        config.storage.db_path = str(db_path_override)
    elif env_db_path:
        config.storage.db_path = env_db_path

    return config
