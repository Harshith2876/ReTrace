# GhostTrace

A modular, zero-disk-screenshot local desktop memory system.

## Lean MVP Architecture (Milestones 1–4)

- **Zero-Disk RAM Capture & 3-Stage Gate**: Captures strictly in RAM (`mss` + `numpy`/`Pillow`), filters fullscreen/media/idle windows, applies `allowed_apps` filtering and `1800ms` pHash settle debouncing, and wipes pixel buffers immediately after extraction.
- **OS-First Extraction**: Uses Windows UI Automation (`uiautomation`) first + conditional Windows Native OCR (`winocr`), with local VLM (`vlm_enabled = false`) disabled by default for near-zero CPU overhead.
- **Local Semantic Embeddings on Drive D**: Uses `FastEmbedTextEmbedder` (`sentence-transformers/all-MiniLM-L6-v2` cached in `D:/GhostTraceModels`) with graceful offline `HashProjectionEmbedder` fallback.
- **Privacy Gate & Local SQLite + FTS5**: Drops incognito/password-manager windows, blocked financial domains, and detected secrets/PII before writing to WAL-mode SQLite with FTS5 + float32 embeddings.
- **Hybrid RAG & `Alt + Space` Spotlight**: Fuses BM25 and cosine similarity via RRF (`k=60`), hydrates parent captures + `t-1`/`t+1` neighbors, and provides one-click source jumps (web URLs with YouTube `t=...s` timestamps and local `file://` paths with Slide/Page hints).

## Quick Start (Drive D Semantic Setup)

1. Install GhostTrace with Windows OS extractors, local `fastembed` semantic embeddings, and dev tools:

```bash
pip install -e ".[windows,semantic,dev]"
```

2. Ensure Drive D model cache directory exists (configured in `config/default.toml` as `embedding_cache_dir = "D:/GhostTraceModels"`):

```powershell
New-Item -ItemType Directory -Force -Path "D:\GhostTraceModels" | Out-Null
```

3. Start the background capture daemon and `Alt + Space` Spotlight popup bar:

```bash
python -m ghosttrace run
```

4. Query your local activity memory from the terminal:

```bash
python -m ghosttrace search "sqlite wal" --neighbors
```

5. Inspect database statistics, active embedding backend, and confirm zero raw image files exist on disk:

```bash
python -m ghosttrace stats
```

6. Purge stored memories at any time:

```bash
python -m ghosttrace purge --capture-id <capture_id>
python -m ghosttrace purge --all
```

## Running Tests

```bash
python -m pytest -v
```
