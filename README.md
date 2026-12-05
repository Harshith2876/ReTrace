# ReTrace — Zero-Disk Semantic Screen Memory for Windows

A zero-disk Screen-Memory system for Windows that captures your screen, saves compact JSON notes instead of screenshots, and lets you search everything you've seen across your desktop over time—100% offline, with zero cloud APIs.

![ReTrace Architecture](assets/demo.gif)
---

## Problem & Zero-Disk Architecture

Screen-memory tools like Microsoft Recall and Screenpipe continuously record compressed screenshots or video to disk, consuming gigabytes of storage and creating a high-value local target for infostealers and malware.

ReTrace solves this with **Zero-Disk Visual Ephemerality**:
- **In-RAM Capture & Buffer Zeroing:** Frames are captured via `mss` as atomic `CaptureEvent` objects (pairing the pixel buffer with foreground `HWND`, process, title, monitor index, and timestamp so metadata never drifts), processed strictly in memory, and explicitly zeroed/closed in `finally` blocks—**zero image files ever touch disk**.
- **3-Stage Ingestion Gate:** Pauses on active media/fullscreen video players, masks minor UI noise (taskbar clock strips and cursor blinks), ignores rapid scrolling, and emits a frame only after the screen changes meaningfully and settles for `1800 ms`.
- **Bounded Latest-Frame-Wins Queue:** A single-worker conflating queue (`capacity = 1`) allows at most one active extraction and one replaceable pending frame, wiping superseded buffers immediately under load.
- **Two-Stage Privacy Gate:**
  - *Stage A (Pre-VLM):* Runs on window metadata and UIA/OCR text before any pixels reach the vision model—dropping Incognito/InPrivate windows, password managers (`1Password`, `Bitwarden`, `KeePass`), banking domains, Luhn-validated cards, and secret tokens (with URL-aware sanitization to prevent false positives on URL slugs and UUIDs).
  - *Stage B (Pre-Index):* Re-validates combined extraction output (including VLM `privacy_risk`) before writing to SQLite.
- **Zero-Leak Telemetry:** Structured logs record only event IDs, timings, provenance flags, and error codes—never raw pixels, base64 payloads, or extracted body text.

<!-- Create a matching diagram (with exact stage labels!) and link it here -->
![ReTrace Architecture](assets/architecture.png)

---

## 3-Tier OS-First + Selective Async Extraction

Rather than running a heavy vision model on every frame, ReTrace escalates across three tiers and stops as soon as it has clean context:

| Tier | Engine | Trigger Condition | What It Captures | Typical Cost |
| --- | --- | --- | --- | --- |
| **Tier 1 (OS First)** | **Windows UI Automation (UIA)** | Always, on every settled frame | `DocumentControl` webpage body, exact titles, active browser URLs, open tab context (isolated from body text), local `file:///` paths | ~1–5 ms, near-zero CPU |
| **Tier 2 (Fallback Text)** | **Windows Native OCR (`Windows.Media.Ocr`)** | Conditionally when UIA text is sparse (`<150` chars) or on PDFs, images, canvas apps, and terminals | Pixel-trapped text after cropping out browser tab bars and the taskbar in RAM | ~15–40 ms, low CPU |
| **Tier 3 (Visual Semantics)** | **Local VLM (`SmolVLM2-256M` via Ollama)** | Selectively in the background on visual screens (shopping pages, diagrams, charts, slides, Spotify); pauses on battery | Colors, layouts, diagram structure, and visual entities as compact schema-enforced JSON | ~15.0 s async (`capacity = 1` queue) |

---

## Key Features

- **Universal 5-Layer Source Resolver (<20 ms):** Resolves clickable web URLs and local `file:///` paths (plus `t=Ns`, `page=N`, and `slide=N` locators) via a cascading pipeline:
  1. Browser UIA address bars & File Explorer `Shell.Application` / UIA paths.
  2. `psutil` process command-line arguments and open file handles.
  3. Windows & Office Recent `.lnk` shortcut parser (with 5s in-memory TTL cache).
  4. In-memory neighbor-directory LRU cache (resolves adjacent files when swiping in Windows Photos).
  5. VS Code / Cursor workspace resolver (`storage.json` + editor breadcrumbs).
- **Domain-Isolated Storage & Parent-Child Indexing:** Stores ~1–2 KB structured JSON records (~1 MB/day) in WAL-mode SQLite with domain-isolated browser sessions, `chunks_fts` (FTS5 with `porter unicode61` stemming + idempotent migration), and 384-dim `all-MiniLM-L6-v2` embeddings via `fastembed`. Open browser tabs are indexed separately at `0.45x` relevance weight so background tabs never drown out active page content.
- **Composable Natural-Language `QueryPlan` Router (<1 ms):** Deterministic parser that extracts relative/calendar time windows (`"last 30 min"`, `"yesterday"`, `"nov 30"`), app/domain hints (`"on myntra"`, `"in vs code"`), and conversational stopwords into SQL pre-filters and dismissible UI filter pills.
- **3-Mode Scalable Retrieval Engine:**
  - **Hybrid RAG Search:** Parallel SQLite FTS5 (BM25) + cosine similarity merged via Reciprocal Rank Fusion ($\text{RRF}$), with bounded top-30 in-memory slicing.
  - **Multi-Occurrence Relational Temporal Search (`before` / `after` / `around`):** Clusters consecutive captures within 20 min into distinct episodes across days (up to 5 occurrences, newest first) and searches surrounding cross-app memories with `30m → 2h → 24h` window step-up.
  - **Constant-Time Chronological Timeline:** Replaces `OFFSET` with $O(\log N)$ keyset cursor pagination on `idx_captures_time`, collapsing consecutive identical frames while lazy-loading 10 cards at a time with a 100-card Tkinter widget cap.

---

## Tech Stack

- **Core & Capture:** Python 3.11+, `mss`, `uiautomation`, `winocr` (`Windows.Media.Ocr`), `psutil`, `Pillow`, `NumPy`
- **Storage & Retrieval:** SQLite (WAL mode + FTS5 Porter stemming), `fastembed` (`all-MiniLM-L6-v2` ONNX, 384-dim)
- **Local AI (Optional):** Ollama (`SmolVLM2-256M` GGUF Q8_0 for async visual tagging & on-demand summaries)
- **Desktop UI & CLI:** `tkinter` (DPI-aware), Win32 `RegisterHotKey` (`ctypes`), `pytest`

---

## Performance & Architecture Benchmarks

| Metric | Measured Result | Notes |
| --- | ---: | --- |
| **Raw Screenshots Saved to Disk** | **0 files** | Verified via `stats` (`zero-disk verified: True`); only SQLite WAL files exist in `data/` |
| **Compact Record Footprint** | **~1–2 KB / capture** | ~1 MB/day estimated SQLite growth under normal desktop use |
| **Async VLM Pass (`SmolVLM2-256M`, CPU)** | **~15.0 s** | 512 px (~31–32 KB) in-RAM JPEG via Ollama; strictly offloaded to `capacity = 1` background queue |
| **Embedding Model** | **384-dim ONNX (~80 MB)** | `sentence-transformers/all-MiniLM-L6-v2` via `fastembed` |
| **Hybrid Search Latency (`10,110` captures)** | **32.12 ms p50 / 72.15 ms p95** | Benchmarked across `40,410` chunks (`evals/run_retrieval_eval.py`) |

### Retrieval Evaluation (`10,110` Captures / `40,410` Chunks, `100` Golden Queries)

Evaluated on an isolated synthetic benchmark (`evals/golden_queries.json`) spanning exact error codes, zero-overlap synonyms, visual descriptions, multi-day time/app filters, and simulated `Windows.Media.Ocr` character typos:

| Mode | Recall@5 | MRR@10 | p50 Latency | p95 Latency | Notes |
| --- | ---: | ---: | ---: | ---: | --- |
| **BM25-only (SQLite FTS5)** | 75.0% | 0.7083 | 12.41 ms | 53.69 ms | 100% R@5 on exact codes; 0% on pure synonyms; 66.7% on noisy OCR |
| **Dense-only (`all-MiniLM-L6-v2`)** | 93.0% | 0.8675 | 26.10 ms | 44.56 ms | Strong on synonyms (85.0%) & noisy OCR (86.7%); slips on exact codes (95.0%) |
| **Hybrid RRF (BM25 + Dense)** | **91.0%** | **0.8501** | **32.12 ms** | **72.15 ms** | Preserves exact-code precision (0.925 MRR), 100% time/app recall, & 80% noisy-OCR recall |
---

## Local Setup & Usage

### Prerequisites
- Windows 10/11 with Python 3.11+
- Optional: [Ollama](https://ollama.com/) installed locally for Tier 3 visual enrichment (`SmolVLM2-256M`) and on-demand summaries

### Installation
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e ".[windows,semantic,dev]"