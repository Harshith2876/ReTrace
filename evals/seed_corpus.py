"""Deterministic 10,000+ capture corpus generator for ReTrace retrieval evaluation."""

from __future__ import annotations

import argparse
import json
import random
import sqlite3
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from ghosttrace.config import IndexingConfig  # noqa: E402
from ghosttrace.schemas import ChunkType  # noqa: E402
from ghosttrace.storage.db import init_db  # noqa: E402
from ghosttrace.storage.indexer import (  # noqa: E402
    FastEmbedTextEmbedder,
    TextEmbedder,
    pack_embedding,
    split_text_into_chunks,
)

EVAL_DIR = Path(__file__).resolve().parent
DEFAULT_GOLDEN_PATH = EVAL_DIR / "golden_queries.json"
DEFAULT_EVAL_DB_PATH = EVAL_DIR / ".tmp_eval_10k.sqlite3"
DEFAULT_SEED = 42
DEFAULT_NUM_DISTRACTORS = 10_005
DEFAULT_BATCH_SIZE = 256
# Fixed afternoon anchor (2026-12-05 15:00:00 local) so relative calendar windows stay deterministic.
REFERENCE_NOW_MS = int(datetime(2026, 12, 5, 15, 0, 0).timestamp() * 1000)

_FORBIDDEN_DB_NAMES = frozenset({"ghosttrace.sqlite3", "retrace.sqlite3"})


@dataclass(frozen=True)
class SeedStats:
    """Summary of the seeded evaluation database."""

    db_path: Path
    num_captures: int
    num_chunks: int
    eval_now_ms: int
    rebuilt: bool
    elapsed_sec: float


def _assert_isolated_db_path(db_path: Path) -> Path:
    resolved = db_path.resolve()
    if resolved.name.lower() in _FORBIDDEN_DB_NAMES:
        raise ValueError(
            f"Refusing to touch production database path: {resolved}"
        )
    data_dir = (_REPO_ROOT / "data").resolve()
    if resolved.parent == data_dir:
        raise ValueError(
            f"Refusing to write evaluation DB inside data/ directory: {resolved}"
        )
    return resolved


def _remove_sqlite_files(db_path: Path) -> None:
    for suffix in ("", "-wal", "-shm"):
        candidate = Path(f"{db_path}{suffix}")
        if candidate.exists():
            candidate.unlink()


def _load_golden_cases(golden_path: Path) -> list[dict[str, Any]]:
    with golden_path.open("r", encoding="utf-8") as fh:
        data = json.load(fh)
    if not isinstance(data, list) or not data:
        raise ValueError(f"Expected non-empty JSON list in {golden_path}")
    return data


def _build_hard_distractor_templates() -> list[dict[str, Any]]:
    """Hard distractors sharing partial keywords, numbers, apps, and domains with golden cases."""
    return [
        {
            "app_name": "chrome.exe",
            "window_title": "HTTP Error 404 Not Found - Nginx Proxy Docs - Google Chrome",
            "source_uri": "https://nginx.org/en/docs/http/404",
            "ui_text": "Error 404 Not Found on upstream proxy route /api/v1/legacy",
            "ocr_text": "Verify try_files directive when troubleshooting Error 404 status codes.",
            "visual_summary": "Chrome browser tab displaying Nginx documentation for HTTP Error 404.",
            "topic": "Nginx Error 404 debugging",
        },
        {
            "app_name": "chrome.exe",
            "window_title": "HTTP Error 502 Bad Gateway - Stack Overflow",
            "source_uri": "https://stackoverflow.com/questions/491002/error-502",
            "ui_text": "Error 502 Bad Gateway upstream prematurely closed connection",
            "ocr_text": "Increase proxy_read_timeout when backend workers drop idle sockets.",
            "visual_summary": "Stack Overflow post diagnosing Error 502 Bad Gateway responses.",
            "topic": "HTTP Error 502 proxy troubleshooting",
        },
        {
            "app_name": "chrome.exe",
            "window_title": "Highlander Men Slim Fit Blue Jeans - Myntra - Google Chrome",
            "source_uri": "https://www.myntra.com/jeans/highlander/slim-blue/710221/buy",
            "ui_text": "Myntra jeans sale: Men Blue Tapered Fit Stretchable Jeans Rs. 999",
            "ocr_text": "Myntra jeans catalog with denim wash filter and size chart 30 32 34.",
            "visual_summary": "Myntra shopping page showing blue denim jeans product grid.",
            "topic": "Myntra jeans shopping",
        },
        {
            "app_name": "chrome.exe",
            "window_title": "HRX Men Checked Formal Shirts - Myntra - Google Chrome",
            "source_uri": "https://www.myntra.com/shirts/hrx/formal-checks/881011/buy",
            "ui_text": "Myntra Men Checked Formal Shirt Rs. 849 M.R.P. Rs. 1,699 (50% OFF)",
            "ocr_text": "Checked polyester formal shirt collection on Myntra with express delivery.",
            "visual_summary": "Myntra product listing for men's checked formal shirts.",
            "topic": "Myntra shirts browsing",
        },
        {
            "app_name": "code.exe",
            "window_title": "schema_migration_003.py - backend - Visual Studio Code",
            "source_uri": "file:///d:/projects/backend/migrations/schema_migration_003.py",
            "ui_text": "Running database migration batch step to backfill session_topic_snap column.",
            "ocr_text": "Database migration helper: ALTER TABLE sessions ADD COLUMN metadata_json TEXT;",
            "visual_summary": "VS Code editor showing Python database migration helper script.",
            "topic": "Database migration scripts",
        },
        {
            "app_name": "windowsterminal.exe",
            "window_title": "PowerShell - sqlite3 schema inspect",
            "source_uri": "file:///d:/projects/backend/scripts/check_db.ps1",
            "ui_text": "sqlite3.OperationalError: no such table: captures_archive",
            "ocr_text": "Database migration check failed before running schema init_db step.",
            "visual_summary": "Windows Terminal displaying sqlite3.OperationalError no such table.",
            "topic": "SQLite operational errors",
        },
        {
            "app_name": "windowsterminal.exe",
            "window_title": "PowerShell - WinError socket diagnostics",
            "source_uri": "file:///d:/logs/socket_winerror.log",
            "ui_text": "ConnectionResetError: [WinError 10054] An existing connection was forcibly closed",
            "ocr_text": "Retrying HTTP client pool after WinError 10054 or WinError 32 file sharing lock.",
            "visual_summary": "Dark PowerShell terminal showing WinError 10054 socket reset trace.",
            "topic": "Windows socket WinError logs",
        },
        {
            "app_name": "code.exe",
            "window_title": "com_bridge.py - automation - Visual Studio Code",
            "source_uri": "file:///d:/projects/automation/com_bridge.py",
            "ui_text": "COMException HRESULT 0x80070002 file not found in registry lookup",
            "ocr_text": "Fallback handler for 0x80070057 invalid parameter when reading desktop window handle.",
            "visual_summary": "VS Code editor inspecting Windows COM error codes 0x80070002.",
            "topic": "COM HRESULT debugging",
        },
        {
            "app_name": "windowsterminal.exe",
            "window_title": "Git Bash - feature branches",
            "source_uri": "file:///d:/projects/app/.git/refs",
            "ui_text": "$ git checkout -b fix/ui-scroll-jitter",
            "ocr_text": "Switched to a new branch 'fix/ui-scroll-jitter'; git status clean.",
            "visual_summary": "Git Bash terminal running git checkout -b on feature branch.",
            "topic": "Git branch management",
        },
        {
            "app_name": "chrome.exe",
            "window_title": "Refactor hotkey overlay by dev · Pull Request #412 · Google Chrome",
            "source_uri": "https://github.com/Harshith2876/Traceback/pull/412",
            "ui_text": "Pull Request PR #412 Merged into main: debounce spotlight query input",
            "ocr_text": "PR #419 and PR #412 closed after CI checks passed on Windows runner.",
            "visual_summary": "GitHub pull request #412 conversation and merge summary.",
            "topic": "GitHub pull requests",
        },
        {
            "app_name": "chrome.exe",
            "window_title": "Puma Men Black Running Shoes - Amazon.in - Google Chrome",
            "source_uri": "https://www.amazon.in/dp/B09PUMA881",
            "ui_text": "Puma Men's Velocity Nitro Running Shoes Rs. 6,499 Prime Delivery",
            "ocr_text": "Lightweight mesh upper running shoes with rubber traction grip.",
            "visual_summary": "Amazon product page displaying black and grey running shoes.",
            "topic": "Amazon footwear shopping",
        },
        {
            "app_name": "chrome.exe",
            "window_title": "Wrangler Regular Fit Jeans - Flipkart - Google Chrome",
            "source_uri": "https://www.flipkart.com/wrangler-regular-jeans/p/itm331029",
            "ui_text": "Wrangler Regular Men Light Blue Jeans Rs. 1,499 Big Billion Deal",
            "ocr_text": "Classic 5-pocket light wash cotton denim jeans on Flipkart.",
            "visual_summary": "Flipkart listing showing light blue denim jeans.",
            "topic": "Flipkart apparel browsing",
        },
        {
            "app_name": "code.exe",
            "window_title": "analytics_worker.py - services - Visual Studio Code",
            "source_uri": "file:///d:/projects/services/analytics_worker.py",
            "ui_text": "Python Traceback: KeyError: 'session_id' in transform_payload()",
            "ocr_text": "Python error caught in batch analytics job; added default dict lookup.",
            "visual_summary": "VS Code editor showing a Python KeyError exception in analytics_worker.py.",
            "topic": "Python debugging in VS Code",
        },
        {
            "app_name": "chrome.exe",
            "window_title": "System Architecture Flow - Lucidchart - Google Chrome",
            "source_uri": "https://lucid.app/documents/sys-arch-diagram",
            "ui_text": "Client App -> Load Balancer -> Auth Service -> Primary DB",
            "ocr_text": "Green healthcheck boxes with blue connector lines across regions.",
            "visual_summary": "Whiteboard architecture diagram with green service boxes and blue arrows.",
            "topic": "System architecture diagrams",
        },
        {
            "app_name": "spotify.exe",
            "window_title": "Kun Faya Kun - A.R. Rahman - Spotify",
            "source_uri": None,
            "ui_text": "Now Playing: Kun Faya Kun - A.R. Rahman, Javed Ali - Rockstar",
            "ocr_text": "Bollywood Acoustics Playlist 03:18 / 07:53",
            "visual_summary": "Dark mode Spotify window showing Rockstar album cover art.",
            "topic": "Spotify music playback",
        },
        {
            "app_name": "explorer.exe",
            "window_title": "Project Documents - File Explorer",
            "source_uri": "file:///d:/documents/archive",
            "ui_text": "quarterly_tax_summary_2025.pdf | architecture_notes.docx | receipts.xlsx",
            "ocr_text": "File Explorer list view sorted by Date modified descending.",
            "visual_summary": "Windows File Explorer displaying archived PDF and spreadsheet files.",
            "topic": "Local file organization",
        },
    ]


def _build_general_distractor_pools() -> dict[str, list[dict[str, Any]]]:
    """Diverse realistic activity templates across the 5 target desktop apps."""
    return {
        "chrome.exe": [
            (
                "SQLite WAL Mode & Concurrency Notes - Google Chrome",
                "https://www.sqlite.org/wal.html",
                "Write-Ahead Logging allows concurrent readers alongside one writer connection.",
                "PRAGMA journal_mode=WAL; synchronous=NORMAL; busy_timeout=5000;",
                "Chrome browser reading SQLite official WAL documentation page.",
                "SQLite WAL concurrency docs",
            ),
            (
                "FastAPI Dependency Injection Guide - Google Chrome",
                "https://fastapi.tiangolo.com/tutorial/dependencies/",
                "Sub-dependencies with yield handle database session teardown automatically.",
                "async def get_db(): db = SessionLocal(); try: yield db finally: db.close()",
                "Official FastAPI tutorial page showing Python dependency injection snippets.",
                "FastAPI backend docs",
            ),
            (
                "ONNX Runtime Execution Providers - Google Chrome",
                "https://onnxruntime.ai/docs/execution-providers/",
                "CPUExecutionProvider thread pool tuning intra_op_num_threads for low latency.",
                "InferenceSession options graph_optimization_level ORT_ENABLE_ALL.",
                "Chrome tab displaying ONNX Runtime CPU optimization documentation.",
                "ONNX Runtime performance",
            ),
            (
                "Men Solid Polo T-Shirts - Myntra - Google Chrome",
                "https://www.myntra.com/tshirts/us-polo/solid-polo/441209/buy",
                "U.S. Polo Assn. Men Navy Blue Solid Polo Collar T-Shirt Rs. 1,299",
                "100% pique weave, short sleeves, slim fit casual wear.",
                "Myntra shopping page displaying a navy blue polo shirt.",
                "Myntra apparel shopping",
            ),
            (
                "Logitech MX Master 3S Wireless Mouse - Amazon.in - Google Chrome",
                "https://www.amazon.in/dp/B0B11LJ69K",
                "Logitech MX Master 3S Ergonomic Wireless Mouse 8K DPI MagSpeed Scroll",
                "Quiet clicks, USB-C quick charge, multi-device Flow support Rs. 8,995.",
                "Amazon product page showing dark graphite wireless ergonomic mouse.",
                "Computer peripherals Amazon",
            ),
            (
                "Understanding Vector Quantization & HNSW - Google Chrome",
                "https://towardsdatascience.com/hnsw-vector-search-guide",
                "Hierarchical Navigable Small World graphs trade RAM overhead for sub-10ms ANN recall.",
                "efSearch controls candidate beam width during approximate nearest neighbor lookup.",
                "Engineering article with HNSW multi-layer graph illustration.",
                "Vector search indexing",
            ),
            (
                "Rust Async Tokio Runtime Internals - YouTube",
                "https://www.youtube.com/watch?v=tokio991",
                "Work-stealing executor queues and cooperative task polling in Tokio.",
                "12:45 / 41:20 - Avoid blocking std::thread::sleep inside async fn.",
                "YouTube coding lecture displaying Tokio task scheduler slides.",
                "Rust async video lecture",
            ),
            (
                "Refactor Tailwind Card Grid - ChatGPT - Google Chrome",
                "https://chatgpt.com/c/8821-tailwind-grid",
                "Use grid-cols-1 md:grid-cols-3 gap-4 for responsive dashboard cards.",
                "Ensure consistent padding and accessible focus-visible ring outlines.",
                "ChatGPT dark theme UI displaying CSS grid utility examples.",
                "Frontend CSS assistance",
            ),
        ],
        "code.exe": [
            (
                "ram_capture.py - traceback - Visual Studio Code",
                "file:///d:/traceback/src/ghosttrace/capture/ram_capture.py",
                "def capture_active_monitor_rgba() -> tuple[np.ndarray, CaptureMeta]:",
                "Captures screen frame directly into RAM buffer using mss without touching disk.",
                "VS Code editor open on ram_capture.py showing mss screen capture code.",
                "Screen capture pipeline",
            ),
            (
                "privacy_gate.py - traceback - Visual Studio Code",
                "file:///d:/traceback/src/ghosttrace/privacy/privacy_gate.py",
                "def evaluate_privacy(window_title, source_uri, text) -> PrivacyDecision:",
                "Blocks incognito windows, banking domains, and high-entropy secret tokens.",
                "VS Code showing regex secret scanning rules in privacy_gate.py.",
                "Privacy filter implementation",
            ),
            (
                "hotkey_bar.py - traceback - Visual Studio Code",
                "file:///d:/traceback/src/ghosttrace/ui/hotkey_bar.py",
                "class SpotlightController: handle_query_change and pagination state.",
                "Renders local search cards with relative timestamps and jump actions.",
                "VS Code displaying Tkinter/Qt Spotlight UI controller code.",
                "Spotlight UI development",
            ),
            (
                "vlm_runner.py - traceback - Visual Studio Code",
                "file:///d:/traceback/src/ghosttrace/extractors/vlm_runner.py",
                "Async Ollama SmolVLM2 inference worker extracting visual_summary and entities.",
                "Caps payload at 1800 bytes and pauses automatically on low battery.",
                "VS Code open to vlm_runner.py with Ollama client timeout settings.",
                "VLM extraction worker",
            ),
            (
                "test_query_parser.py - traceback - Visual Studio Code",
                "file:///d:/traceback/tests/test_query_parser.py",
                "def test_relative_duration_and_source_filters(): assert plan.app_filter == 'code.exe'",
                "Verifies deterministic QueryPlan parsing under 1 ms per query.",
                "VS Code showing pytest assertions for natural-language query parsing.",
                "QueryParser unit tests",
            ),
        ],
        "windowsterminal.exe": [
            (
                "PowerShell - python -m pytest",
                "file:///d:/traceback/tests",
                "PS D:\\traceback> python -m pytest -q tests/",
                "194 passed in 4.82s - all privacy, storage, and recall tests green.",
                "Dark Windows Terminal showing green pytest pass summary.",
                "Running pytest suite",
            ),
            (
                "PowerShell - git status & diff",
                "file:///d:/traceback",
                "PS D:\\traceback> git status -sb && git log -n 5 --oneline",
                "On branch main; clean working tree ready for release tag.",
                "PowerShell console showing concise git commit history.",
                "Git repository inspection",
            ),
            (
                "Ubuntu WSL - htop system monitor",
                "file:///d:/wsl/proc",
                "CPU[|||||| 18.4%] Mem[4.2G/16.0G] Swap[0K/4.0G] Load average: 0.74",
                "Background python3 workers idling at 1.2% CPU utilization.",
                "WSL terminal showing htop colorized CPU and RAM bars.",
                "System resource monitoring",
            ),
            (
                "PowerShell - pip list & venv check",
                "file:///d:/traceback/pyproject.toml",
                "PS D:\\traceback> python -m pip list --outdated",
                "pydantic 2.10.4 | numpy 2.4.3 | fastembed 0.4.2 | pytest 9.1.1",
                "Windows Terminal listing installed Python package versions.",
                "Python environment check",
            ),
        ],
        "spotify.exe": [
            (
                "Starboy - The Weeknd - Spotify",
                None,
                "Now Playing: Starboy - The Weeknd, Daft Punk - After Hours Radio",
                "Playback 01:52 / 03:50 | Volume 65% | Desktop Audio",
                "Spotify dark UI displaying red Starboy album artwork.",
                "Listening to Spotify",
            ),
            (
                "Lofi Beats - Deep Focus Coding - Spotify",
                None,
                "Now Playing: Warm Rain on Window - Lofi Girl Beats to Study/Code to",
                "Playlist: Deep Focus Instrumental | 02:11 / 02:48",
                "Spotify player showing animated lo-fi study desk artwork.",
                "Focus music playback",
            ),
            (
                "Blinding Lights - The Weeknd - Spotify",
                None,
                "Now Playing: Blinding Lights - The Weeknd - Synth Pop Essentials",
                "Playback 00:48 / 03:20 | Liked Songs",
                "Dark Spotify window with crimson night street artwork.",
                "Spotify music session",
            ),
        ],
        "explorer.exe": [
            (
                "Downloads - File Explorer",
                "file:///c:/users/admin/downloads",
                "model_weights_onnx.zip | monthly_bank_statement_redacted.pdf | setup_notes.txt",
                "14 items | 1 item selected 42.1 MB",
                "Windows File Explorer showing Downloads folder icon grid.",
                "Browsing Downloads folder",
            ),
            (
                "D:\\traceback\\data - File Explorer",
                "file:///d:/traceback/data",
                "ghosttrace.sqlite3 | ghosttrace.sqlite3-wal | ghosttrace.sqlite3-shm",
                "Date modified: Today | File size: 18,432 KB",
                "File Explorer viewing SQLite WAL database files.",
                "Inspecting database folder",
            ),
            (
                "Pictures\\Diagrams - File Explorer",
                "file:///c:/users/admin/pictures/diagrams",
                "architecture_v2.png | rrf_pipeline.svg | schema_erd.png",
                "Extra large icons view showing architecture thumbnails.",
                "File Explorer previewing system architecture PNG thumbnails.",
                "Reviewing exported diagrams",
            ),
        ],
    }


def _generate_distractor_records(
    rng: random.Random,
    *,
    num_distractors: int,
    now_ms: int,
    guarded_windows_ms: list[tuple[int, int]],
) -> list[dict[str, Any]]:
    hard_templates = _build_hard_distractor_templates()
    pools = _build_general_distractor_pools()
    app_weights = [
        ("chrome.exe", 0.42),
        ("code.exe", 0.25),
        ("windowsterminal.exe", 0.18),
        ("spotify.exe", 0.08),
        ("explorer.exe", 0.07),
    ]
    apps = [a for a, _ in app_weights]
    weights = [w for _, w in app_weights]

    # Spread distractors up to 28 days ago (plus out-of-window multi-day hard distractors)
    # so time-window queries face thousands of out-of-window distractors across multiple weeks.
    records: list[dict[str, Any]] = []
    twenty_eight_days_ms = 28 * 86_400_000

    def _safe_timestamp(min_age_ms: int, max_age_ms: int) -> int:
        for _ in range(25):
            age = rng.randint(min_age_ms, max_age_ms)
            ts = now_ms - age
            if not any(lo <= ts <= hi for lo, hi in guarded_windows_ms):
                return ts
        return now_ms - rng.randint(4 * 3_600_000, twenty_eight_days_ms)

    # Explicit multi-day out-of-window distractors for new multi-day visual + temporal queries.
    multiday_hard_distractors = [
        (
            "chrome.exe",
            "WROGN Men Forest Green Casual Shirt - Myntra - Google Chrome",
            "https://www.myntra.com/shirts/wrogn/forest-green-casual/918271/buy",
            "WROGN Men Forest Green Slim Fit Casual Shirt Rs. 1,099",
            "100% cotton spread collar green shirt on Myntra.",
            "Myntra product listing showing a forest green casual shirt (today).",
            "Myntra shopping",
            50 * 60_000,
        ),
        (
            "chrome.exe",
            "Mast & Harbour Olive Green Shirt - Myntra - Google Chrome",
            "https://www.myntra.com/shirts/mast-harbour/olive-green/551920/buy",
            "Mast & Harbour Men Olive Green Casual Shirt Rs. 799",
            "Half sleeve green shirt casual summer wear.",
            "Myntra product view of an olive green casual shirt (15 days ago).",
            "Myntra shopping",
            15 * 86_400_000,
        ),
        (
            "chrome.exe",
            "Taj West End Hotel Booking - Booking.com - Google Chrome",
            "https://www.booking.com/hotel/in/taj-west-end.html",
            "Booking.com Hotel Reservation #BK112098 - Taj West End",
            "Confirmed hotel booking check-in details and invoice.",
            "Booking.com hotel confirmation page (2 days ago).",
            "Travel bookings",
            2 * 86_400_000,
        ),
        (
            "chrome.exe",
            "ITC Gardenia Hotel Booking - Booking.com - Google Chrome",
            "https://www.booking.com/hotel/in/itc-gardenia.html",
            "Booking.com Hotel Reservation #BK004912 - ITC Gardenia",
            "Old hotel booking receipt from last month.",
            "Booking.com hotel booking voucher (25 days ago).",
            "Travel bookings",
            25 * 86_400_000,
        ),
        (
            "chrome.exe",
            "Auth Failover Diagram - Excalidraw - Google Chrome",
            "https://excalidraw.com/#room=auth-red-flow-old",
            "Auth Token Refresh -> Red Failover Box",
            "Flowchart showing red retry path on token expiry.",
            "Excalidraw canvas with a red failover flowchart (today).",
            "Architecture diagrams",
            3 * 3_600_000,
        ),
        (
            "chrome.exe",
            "Bose QuietComfort Ultra Headphones - Amazon.in - Google Chrome",
            "https://www.amazon.in/dp/B0CCZ26B5V",
            "Bose QuietComfort Ultra Wireless Headphones Rs. 35,900",
            "Spatial audio over-ear wireless headphones on Amazon.",
            "Amazon listing showing black Bose wireless headphones (18 days ago).",
            "Amazon shopping",
            18 * 86_400_000,
        ),
        (
            "windowsterminal.exe",
            "PowerShell - docker build error",
            "file:///d:/services/old_docker.log",
            "docker: Error response from daemon: network bridge not found",
            "Docker daemon error in Windows Terminal from 12 days ago.",
            "Dark terminal displaying Docker daemon error.",
            "Docker troubleshooting",
            12 * 86_400_000,
        ),
    ]
    for m_idx, (app, title, uri, ui_t, ocr_t, vis_t, top_t, age_ms) in enumerate(
        multiday_hard_distractors[:num_distractors]
    ):
        records.append(
            {
                "capture_id": f"cap_dist_{m_idx + 1:05d}",
                "captured_at_ms": now_ms - age_ms,
                "app_name": app,
                "window_title": title,
                "source_uri": uri,
                "ui_text": ui_t,
                "ocr_text": ocr_t,
                "visual_summary": vis_t,
                "topic": top_t,
            }
        )

    start_idx = len(records)
    # Inject 600 deliberate hard distractors across realistic out-of-window & near-window timestamps.
    num_hard = min(num_distractors, max(start_idx, min(600, num_distractors // 10)))
    for idx in range(start_idx, num_hard):
        tpl = hard_templates[idx % len(hard_templates)]
        # Make sure hard distractors for recent-window queries are outside the target window:
        # e.g., Myntra shirts distractors are >= 45 min old; VS Code Python distractors avoid yesterday's exact window or differ in error type.
        if "Myntra" in tpl["window_title"] or "myntra.com" in (tpl["source_uri"] or ""):
            ts = _safe_timestamp(45 * 60_000, 12 * 86_400_000)
        elif "Flipkart" in tpl["window_title"]:
            ts = _safe_timestamp(5 * 60_000, 3 * 86_400_000)
        elif "Amazon" in tpl["window_title"]:
            ts = _safe_timestamp(5 * 60_000, 36 * 3_600_000)
        else:
            ts = _safe_timestamp(35 * 60_000, twenty_eight_days_ms)

        records.append(
            {
                "capture_id": f"cap_dist_{idx + 1:05d}",
                "captured_at_ms": ts,
                "app_name": tpl["app_name"],
                "window_title": f"{tpl['window_title']} [#{idx + 1}]",
                "source_uri": (
                    f"{tpl['source_uri']}?item={idx + 1}"
                    if tpl["source_uri"] and tpl["source_uri"].startswith("http")
                    else (
                        f"{tpl['source_uri']}#{idx + 1}"
                        if tpl["source_uri"]
                        else None
                    )
                ),
                "ui_text": f"{tpl['ui_text']} (build #{idx + 1})",
                "ocr_text": f"{tpl['ocr_text']} [capture_seq={idx + 1}]",
                "visual_summary": f"{tpl['visual_summary']} Capture variant #{idx + 1}.",
                "topic": tpl["topic"],
            }
        )

    # Fill the remaining distractors up to num_distractors with realistic multi-app activity.
    topics_extra = [
        "sprint planning",
        "API latency tuning",
        "dependency audit",
        "unit test coverage",
        "telemetry dashboard",
        "schema refactoring",
        "browser research",
        "build pipeline",
    ]
    for idx in range(num_hard, num_distractors):
        app = rng.choices(apps, weights=weights, k=1)[0]
        title, uri, ui_t, ocr_t, vis_t, top_t = rng.choice(pools[app])
        extra_tag = topics_extra[idx % len(topics_extra)]
        # Keep general distractors between 2 minutes and 28 days old, avoiding guarded relational bands.
        ts = _safe_timestamp(120_000, twenty_eight_days_ms)
        if uri and uri.startswith("http"):
            sep = "&" if "?" in uri else "?"
            unique_uri: str | None = f"{uri}{sep}tab={idx + 1}"
        elif uri:
            unique_uri = f"{uri}#seq={idx + 1}"
        else:
            unique_uri = None

        records.append(
            {
                "capture_id": f"cap_dist_{idx + 1:05d}",
                "captured_at_ms": ts,
                "app_name": app,
                "window_title": f"{title} ({idx + 1})",
                "source_uri": unique_uri,
                "ui_text": f"{ui_t} [{extra_tag} #{idx + 1}]",
                "ocr_text": f"{ocr_t} [frame={idx + 1}]",
                "visual_summary": f"{vis_t} Context: {extra_tag} #{idx + 1}.",
                "topic": f"{top_t} - {extra_tag}",
            }
        )

    return records


def _prepare_capture_rows(
    raw_items: list[dict[str, Any]],
    *,
    chunk_max_chars: int,
) -> tuple[
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[tuple[str, str, str, ChunkType, int, str, int]],
]:
    """Build deterministic sessions, linked captures, and unembedded child chunks."""
    # Sort chronologically so per-app sessions and prev/next capture links are realistic.
    ordered = sorted(raw_items, key=lambda item: (int(item["captured_at_ms"]), item["capture_id"]))

    session_gap_ms = 300_000
    active_sessions: dict[str, dict[str, Any]] = {}
    sessions: list[dict[str, Any]] = []
    captures: list[dict[str, Any]] = []
    pending_chunks: list[tuple[str, str, str, ChunkType, int, str, int]] = []

    session_counter = 0
    chunk_counter = 0

    for item in ordered:
        app = str(item["app_name"])
        ts = int(item["captured_at_ms"])
        title = str(item["window_title"])
        topic = item.get("topic")

        sess = active_sessions.get(app)
        if sess is None or (ts - int(sess["ended_at_ms"])) > session_gap_ms:
            session_counter += 1
            sess = {
                "session_id": f"sess_eval_{session_counter:05d}",
                "app_name": app,
                "window_title_start": title,
                "started_at_ms": ts,
                "ended_at_ms": ts,
                "session_topic": topic,
                "updated_at_ms": ts,
                "last_capture_id": None,
            }
            active_sessions[app] = sess
            sessions.append(sess)
        else:
            sess["ended_at_ms"] = ts
            sess["updated_at_ms"] = ts
            if topic and not sess["session_topic"]:
                sess["session_topic"] = topic

        prev_id = sess["last_capture_id"]
        cap_id = str(item["capture_id"])
        if prev_id is not None and captures:
            # Link the previous capture in this session forward to cap_id.
            for back_idx in range(len(captures) - 1, -1, -1):
                if captures[back_idx]["capture_id"] == prev_id:
                    captures[back_idx]["next_capture_id"] = cap_id
                    break

        captures.append(
            {
                "capture_id": cap_id,
                "session_id": sess["session_id"],
                "prev_capture_id": prev_id,
                "next_capture_id": None,
                "captured_at_ms": ts,
                "phash_hex": None,
                "app_name": app,
                "window_title": title,
                "source_uri": item.get("source_uri"),
                "source_locator": None,
                "extraction_route": "uia+ocr+vlm",
                "structured_json": None,
                "session_topic_snap": topic,
                "is_deleted": 0,
            }
        )
        sess["last_capture_id"] = cap_id

        typed_sources: list[tuple[ChunkType, str | None]] = [
            ("visual_summary", item.get("visual_summary")),
            ("ui_text", item.get("ui_text")),
            ("ocr_text", item.get("ocr_text")),
            ("topic", topic),
        ]
        chunk_idx = 0
        for chunk_type, raw_text in typed_sources:
            if not raw_text or not str(raw_text).strip():
                continue
            for piece in split_text_into_chunks(str(raw_text), chunk_max_chars):
                chunk_counter += 1
                pending_chunks.append(
                    (
                        f"chk_eval_{chunk_counter:06d}",
                        cap_id,
                        sess["session_id"],
                        chunk_type,
                        chunk_idx,
                        piece,
                        ts,
                    )
                )
                chunk_idx += 1

    return sessions, captures, pending_chunks


def _read_existing_stats(db_path: Path) -> SeedStats | None:
    if not db_path.exists():
        return None
    conn = sqlite3.connect(str(db_path))
    try:
        meta_exists = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='eval_meta'"
        ).fetchone()
        if meta_exists is None:
            return None
        rows = dict(conn.execute("SELECT key, value FROM eval_meta").fetchall())
        cap_cnt = int(conn.execute("SELECT COUNT(*) FROM captures WHERE is_deleted = 0").fetchone()[0])
        chk_cnt = int(conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0])
        eval_now_ms = int(rows.get("eval_now_ms", REFERENCE_NOW_MS))
        return SeedStats(
            db_path=db_path,
            num_captures=cap_cnt,
            num_chunks=chk_cnt,
            eval_now_ms=eval_now_ms,
            rebuilt=False,
            elapsed_sec=0.0,
        )
    except Exception:
        return None
    finally:
        conn.close()


def ensure_seeded_db(
    db_path: Path = DEFAULT_EVAL_DB_PATH,
    *,
    golden_path: Path = DEFAULT_GOLDEN_PATH,
    seed: int = DEFAULT_SEED,
    num_distractors: int = DEFAULT_NUM_DISTRACTORS,
    now_ms: int = REFERENCE_NOW_MS,
    batch_size: int = DEFAULT_BATCH_SIZE,
    rebuild: bool = False,
    embedder: TextEmbedder | None = None,
    show_progress: bool = True,
) -> SeedStats:
    """Create or reuse the cached isolated evaluation SQLite database."""
    safe_db_path = _assert_isolated_db_path(db_path)

    if not rebuild:
        existing = _read_existing_stats(safe_db_path)
        if existing is not None and existing.num_captures >= num_distractors:
            return existing

    t0 = time.perf_counter()
    _remove_sqlite_files(safe_db_path)

    golden_cases = _load_golden_cases(golden_path)
    rng = random.Random(seed)

    raw_items: list[dict[str, Any]] = []
    guarded_windows_ms: list[tuple[int, int]] = []

    for case in golden_cases:
        doc = case["target_doc"]
        target_ts = now_ms - int(case["captured_offset_ms"])
        raw_items.append(
            {
                "capture_id": case["target_capture_id"],
                "captured_at_ms": target_ts,
                "app_name": doc["app_name"],
                "window_title": doc["window_title"],
                "source_uri": doc.get("source_uri"),
                "ui_text": doc.get("ui_text", ""),
                "ocr_text": doc.get("ocr_text", ""),
                "visual_summary": doc.get("visual_summary", ""),
                "topic": case["category"],
            }
        )
        for anchor in case.get("anchor_docs", []):
            anchor_ts = now_ms - int(anchor["captured_offset_ms"])
            raw_items.append(
                {
                    "capture_id": anchor["capture_id"],
                    "captured_at_ms": anchor_ts,
                    "app_name": anchor["app_name"],
                    "window_title": anchor["window_title"],
                    "source_uri": anchor.get("source_uri"),
                    "ui_text": anchor.get("ui_text", ""),
                    "ocr_text": anchor.get("ocr_text", ""),
                    "visual_summary": anchor.get("visual_summary", ""),
                    "topic": "Temporal Anchor",
                }
            )
            # Keep random distractors out of the immediate 2-minute window around relational anchors.
            guarded_windows_ms.append((anchor_ts - 120_000, anchor_ts + 120_000))

    distractors = _generate_distractor_records(
        rng,
        num_distractors=num_distractors,
        now_ms=now_ms,
        guarded_windows_ms=guarded_windows_ms,
    )
    raw_items.extend(distractors)

    idx_cfg = IndexingConfig()
    sessions, captures, pending_chunks = _prepare_capture_rows(
        raw_items, chunk_max_chars=idx_cfg.chunk_max_chars
    )

    active_embedder: TextEmbedder = (
        embedder
        if embedder is not None
        else FastEmbedTextEmbedder(
            model_name="sentence-transformers/all-MiniLM-L6-v2",
            cache_dir=idx_cfg.embedding_cache_dir,
        )
    )

    total_chunks = len(pending_chunks)
    if show_progress:
        print(
            f"[seed_corpus] Embedding {total_chunks:,} chunks across "
            f"{len(captures):,} captures (batch_size={batch_size}, seed={seed})..."
        )

    packed_vectors: list[tuple[bytes, int]] = []
    for start in range(0, total_chunks, batch_size):
        batch_texts = [row[5] for row in pending_chunks[start : start + batch_size]]
        vecs = active_embedder.embed(batch_texts)
        for vec in vecs:
            packed_vectors.append((pack_embedding(vec), len(vec)))
        if show_progress and ((start // batch_size) % 25 == 0 or start + batch_size >= total_chunks):
            done = min(start + batch_size, total_chunks)
            print(f"[seed_corpus] Embedded {done:,}/{total_chunks:,} chunks ({time.perf_counter() - t0:.1f}s)")

    conn = init_db(safe_db_path)
    try:
        with conn:
            conn.executemany(
                """
                INSERT INTO sessions (
                    session_id, app_name, window_title_start,
                    started_at_ms, ended_at_ms, session_topic, updated_at_ms
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        s["session_id"],
                        s["app_name"],
                        s["window_title_start"],
                        s["started_at_ms"],
                        s["ended_at_ms"],
                        s["session_topic"],
                        s["updated_at_ms"],
                    )
                    for s in sessions
                ],
            )
            next_links: list[tuple[str, str]] = []
            captures_to_insert = []
            for c in captures:
                if c["next_capture_id"] is not None:
                    next_links.append((c["next_capture_id"], c["capture_id"]))
                captures_to_insert.append(
                    (
                        c["capture_id"],
                        c["session_id"],
                        c["prev_capture_id"],
                        None,
                        c["captured_at_ms"],
                        c["phash_hex"],
                        c["app_name"],
                        c["window_title"],
                        c["source_uri"],
                        c["source_locator"],
                        c["extraction_route"],
                        c["structured_json"],
                        c["session_topic_snap"],
                        c["is_deleted"],
                    )
                )
            conn.executemany(
                """
                INSERT INTO captures (
                    capture_id, session_id, prev_capture_id, next_capture_id,
                    captured_at_ms, phash_hex, app_name, window_title,
                    source_uri, source_locator, extraction_route,
                    structured_json, session_topic_snap, is_deleted
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                captures_to_insert,
            )
            if next_links:
                conn.executemany(
                    "UPDATE captures SET next_capture_id = ? WHERE capture_id = ?",
                    next_links,
                )
            conn.executemany(
                """
                INSERT INTO chunks (
                    chunk_id, capture_id, session_id, chunk_type,
                    chunk_index, content_text, embedding, embedding_dim, created_at_ms
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        chunk_id,
                        cap_id,
                        sess_id,
                        chunk_type,
                        chunk_idx,
                        text,
                        blob,
                        dim,
                        ts,
                    )
                    for (chunk_id, cap_id, sess_id, chunk_type, chunk_idx, text, ts), (blob, dim) in zip(
                        pending_chunks, packed_vectors
                    )
                ],
            )
            conn.execute(
                "CREATE TABLE IF NOT EXISTS eval_meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)"
            )
            conn.executemany(
                "INSERT OR REPLACE INTO eval_meta (key, value) VALUES (?, ?)",
                [
                    ("eval_now_ms", str(now_ms)),
                    ("seed", str(seed)),
                    ("num_captures", str(len(captures))),
                    ("num_chunks", str(total_chunks)),
                ],
            )
    finally:
        conn.close()

    elapsed = time.perf_counter() - t0
    if show_progress:
        print(
            f"[seed_corpus] Seeded {safe_db_path} with {len(captures):,} captures "
            f"and {total_chunks:,} chunks in {elapsed:.2f}s."
        )
    return SeedStats(
        db_path=safe_db_path,
        num_captures=len(captures),
        num_chunks=total_chunks,
        eval_now_ms=now_ms,
        rebuilt=True,
        elapsed_sec=elapsed,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Seed deterministic 10k ReTrace evaluation corpus.")
    parser.add_argument("--db-path", type=Path, default=DEFAULT_EVAL_DB_PATH)
    parser.add_argument("--golden-path", type=Path, default=DEFAULT_GOLDEN_PATH)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--distractors", type=int, default=DEFAULT_NUM_DISTRACTORS)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--rebuild", action="store_true", help="Regenerate cached SQLite database.")
    args = parser.parse_args()

    stats = ensure_seeded_db(
        db_path=args.db_path,
        golden_path=args.golden_path,
        seed=args.seed,
        num_distractors=args.distractors,
        batch_size=args.batch_size,
        rebuild=args.rebuild,
    )
    print(
        f"Ready: db={stats.db_path} captures={stats.num_captures:,} "
        f"chunks={stats.num_chunks:,} rebuilt={stats.rebuilt}"
    )


if __name__ == "__main__":
    main()
