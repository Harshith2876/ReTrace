# GhostTrace

A modular, zero-disk-screenshot local desktop memory system.

## Milestone 1: Project Scaffold, SQLite Database, and Privacy Gate

This milestone establishes:
- **Project structure & configuration** (`config/default.toml`, `ghosttrace.config`)
- **Typed domain schemas** (`ghosttrace.schemas`: `Session`, `CaptureRecord`, `ChunkRecord`, `PrivacyDecision`)
- **SQLite + FTS5 storage layer** (`ghosttrace.storage.db`) with WAL mode, foreign keys, linked capture chains, and trigger-synchronized FTS5 full-text search
- **Privacy Gate** (`ghosttrace.privacy.privacy_gate`) for dropping sensitive windows, blocked financial domains, high-risk VLM frames, and detected secrets/PII before persistence

## Running Tests

```bash
python -m pytest
```
