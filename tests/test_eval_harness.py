"""Fast unit tests for retrieval evaluation metric math, isolation guards, and mode switching."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

_EVALS_DIR = Path(__file__).resolve().parents[1] / "evals"
if str(_EVALS_DIR) not in sys.path:
    sys.path.insert(0, str(_EVALS_DIR))

from ghosttrace.config import RecallConfig  # noqa: E402
from ghosttrace.recall.hybrid_search import HybridSearcher  # noqa: E402
from ghosttrace.schemas import CaptureRecord  # noqa: E402
from ghosttrace.storage.db import init_db  # noqa: E402
from ghosttrace.storage.indexer import CaptureIndexer  # noqa: E402
from ghosttrace.storage.session_tracker import SessionTracker  # noqa: E402
from run_retrieval_eval import (  # noqa: E402
    compute_mrr,
    compute_percentile,
    compute_recall_at_k,
    evaluate_retrieval_suite,
    format_markdown_report,
)
from seed_corpus import ensure_seeded_db  # noqa: E402


class _EvalStubEmbedder:
    """Deterministic 4-D stub embedder separating semantic topics while blurring numeric error codes."""

    @property
    def dim(self) -> int:
        return 4

    def embed(self, texts: list[str]) -> list[list[float]]:
        vecs: list[list[float]] = []
        for text in texts:
            lower = text.lower()
            if "cotton" in lower or "t-shirt" in lower or "crewneck" in lower:
                vecs.append([1.0, 0.0, 0.0, 0.0])
            elif "vision" in lower or "vlm" in lower or "disadvantages" in lower or "drawbacks" in lower:
                vecs.append([0.0, 1.0, 0.0, 0.0])
            elif "dll" in lower:
                vecs.append([0.0, 0.0, 0.98, 0.2])
            elif "winerror" in lower or "error" in lower:
                # Deliberately maps competing error variants to the same vector to simulate dense code blurring.
                vecs.append([0.0, 0.0, 1.0, 0.0])
            else:
                vecs.append([0.0, 0.0, 0.0, 1.0])
        return vecs


def test_metric_math_recall_mrr_and_percentiles() -> None:
    ranks = [1, 3, 5, 6, 10, 11, None]
    assert compute_recall_at_k(ranks, k=5) == pytest.approx(3 / 7)
    assert compute_recall_at_k([], k=5) == 0.0

    # Ranks > 10 and None contribute 0 to MRR@10
    expected_mrr = (1.0 / 1 + 1.0 / 3 + 1.0 / 5 + 1.0 / 6 + 1.0 / 10 + 0.0 + 0.0) / 7
    assert compute_mrr(ranks, max_rank=10) == pytest.approx(expected_mrr)
    assert compute_mrr([], max_rank=10) == 0.0

    latencies = [10.0, 20.0, 30.0, 40.0, 100.0]
    assert compute_percentile(latencies, 50.0) == pytest.approx(30.0)
    assert compute_percentile(latencies, 95.0) == pytest.approx(88.0)
    assert compute_percentile([42.0], 95.0) == pytest.approx(42.0)
    assert compute_percentile([], 50.0) == 0.0

    with pytest.raises(ValueError):
        compute_percentile(latencies, 120.0)


def test_seed_corpus_refuses_production_db_paths(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    with pytest.raises(ValueError, match="production database"):
        ensure_seeded_db(repo_root / "data" / "ghosttrace.sqlite3")
    with pytest.raises(ValueError, match="production database"):
        ensure_seeded_db(repo_root / "data" / "retrace.sqlite3")
    with pytest.raises(ValueError, match="data/ directory"):
        ensure_seeded_db(repo_root / "data" / "custom_eval.sqlite3")


def test_mode_switching_and_eval_suite_on_50_row_db(tmp_path: Path) -> None:
    db_path = tmp_path / "tiny_50.sqlite3"
    conn = init_db(db_path)
    embedder = _EvalStubEmbedder()
    try:
        tracker = SessionTracker(conn)
        indexer = CaptureIndexer(conn, embedder=embedder)
        t0 = 1_764_900_000_000
        sess = tracker.get_or_create_session("windowsterminal.exe", "PowerShell", t0)

        # Insert 47 distractors (including 12 competing error variants) + 3 golden targets = 50 rows.
        for idx in range(47):
            is_winerr_dist = idx < 12
            text = (
                f"Runtime error [Code {1000 + idx}] socket reset"
                if is_winerr_dist
                else f"Routine background build step #{idx} compiling assets"
            )
            cap = CaptureRecord(
                capture_id=f"cap_dist_{idx:03d}",
                session_id=sess.session_id,
                captured_at_ms=t0 + idx * 1_000,
                app_name="windowsterminal.exe" if is_winerr_dist else "chrome.exe",
                window_title=f"Distractor {idx}",
                source_uri=f"https://example.com/item/{idx}",
                extraction_route="uia",
            )
            indexer.index_capture(cap, ocr_text=text, skip_duplicates=False)

        golden_targets = [
            (
                "cap_target_code",
                "windowsterminal.exe",
                "WinError 4551 Blocked DLL",
                "ImportError: DLL load failed [WinError 4551] App Control blocked",
                "https://docs.local/winerror-4551",
            ),
            (
                "cap_target_shirt",
                "chrome.exe",
                "Men Olive Crewneck T-Shirt - Myntra",
                "Roadster Men's Olive Crewneck T-Shirt breathable jersey Rs. 599",
                "https://www.myntra.com/tshirts/roadster/olive-crewneck/1",
            ),
            (
                "cap_target_vlm",
                "chrome.exe",
                "On-Device VLM Tradeoffs",
                "Drawbacks of on-device VLM inference on laptop GPU memory",
                "https://notes.dev/on-device-vlm",
            ),
        ]
        for offset, (cap_id, app, title, ocr, uri) in enumerate(golden_targets, start=50):
            indexer.index_capture(
                CaptureRecord(
                    capture_id=cap_id,
                    session_id=sess.session_id,
                    captured_at_ms=t0 + offset * 1_000,
                    app_name=app,
                    window_title=title,
                    source_uri=uri,
                    extraction_route="uia+vlm",
                ),
                ocr_text=ocr,
                skip_duplicates=False,
            )

        assert int(conn.execute("SELECT COUNT(*) FROM captures").fetchone()[0]) == 50

        searcher = HybridSearcher(
            conn,
            embedder=embedder,
            config=RecallConfig(rrf_k=60, bm25_top_k=10, vector_top_k=10, default_limit=10),
        )

        with pytest.raises(ValueError, match="Unsupported retrieval_mode"):
            searcher.search("WinError 4551", retrieval_mode="invalid")  # type: ignore[arg-type]

        # 1. BM25 finds exact code with strict 1/(60+1) score, misses semantic synonym.
        bm25_code = searcher.search("WinError 4551", retrieval_mode="bm25")
        assert bm25_code
        assert bm25_code[0].capture.capture_id == "cap_target_code"
        assert bm25_code[0].rrf_score == pytest.approx(1.0 / 61.0)
        assert bm25_code[0].matched_chunks[0].vector_rank is None

        bm25_sem = searcher.search("cotton casual top", retrieval_mode="bm25")
        assert bm25_sem == []

        # 2. Dense finds semantic synonym with strict 1/(60+1) score, blurs exact WinError among 12 distractors.
        dense_sem = searcher.search("cotton casual top", retrieval_mode="dense")
        assert dense_sem
        assert dense_sem[0].capture.capture_id == "cap_target_shirt"
        assert dense_sem[0].rrf_score == pytest.approx(1.0 / 61.0)
        assert dense_sem[0].matched_chunks[0].bm25_rank is None

        dense_code = searcher.search("WinError 4551", retrieval_mode="dense", limit=5)
        assert "cap_target_code" not in [h.capture.capture_id for h in dense_code]

        # 3. Hybrid fuses both signals and succeeds at rank 1 on both exact + semantic.
        hybrid_code = searcher.search("WinError 4551", retrieval_mode="hybrid", limit=5)
        assert hybrid_code[0].capture.capture_id == "cap_target_code"
        assert hybrid_code[0].rrf_score > (1.0 / 61.0)

        hybrid_sem = searcher.search("cotton casual top", retrieval_mode="hybrid")
        assert hybrid_sem[0].capture.capture_id == "cap_target_shirt"
    finally:
        conn.close()

    # Verify evaluate_retrieval_suite end-to-end on a 50-row isolated DB.
    golden_file = tmp_path / "mini_golden.json"
    mini_cases = [
        {
            "query_id": "m_1",
            "category": "Exact Codes",
            "query": "WinError 4551",
            "target_capture_id": "cap_mini_1",
            "captured_offset_ms": 60_000,
            "target_doc": {
                "app_name": "windowsterminal.exe",
                "window_title": "DLL Blocked",
                "source_uri": "file:///d:/err.log",
                "ui_text": "WinError 4551 blocked onnxruntime DLL",
                "ocr_text": "App Control blocked WinError 4551",
                "visual_summary": "Terminal showing WinError 4551.",
            },
        },
        {
            "query_id": "m_2",
            "category": "Semantic/Synonyms",
            "query": "cotton casual top",
            "target_capture_id": "cap_mini_2",
            "captured_offset_ms": 120_000,
            "target_doc": {
                "app_name": "chrome.exe",
                "window_title": "Men Olive Crewneck T-Shirt",
                "source_uri": "https://www.myntra.com/tshirts/1",
                "ui_text": "Olive Crewneck T-Shirt Rs. 599",
                "ocr_text": "Breathable jersey weave",
                "visual_summary": "E-commerce product page for olive tee.",
            },
        },
        {
            "query_id": "m_3",
            "category": "Semantic/Synonyms",
            "query": "disadvantages of local vision models",
            "target_capture_id": "cap_mini_3",
            "captured_offset_ms": 180_000,
            "target_doc": {
                "app_name": "chrome.exe",
                "window_title": "On-Device VLM Tradeoffs",
                "source_uri": "https://notes.dev/vlm",
                "ui_text": "Drawbacks of on-device VLM inference on laptop GPU",
                "ocr_text": "High VRAM usage and thermal throttling",
                "visual_summary": "Article detailing drawbacks of on-device VLM.",
            },
        },
    ]
    golden_file.write_text(json.dumps(mini_cases), encoding="utf-8")

    eval_db = tmp_path / ".tmp_mini_eval.sqlite3"
    results_file = tmp_path / "mini_results.json"
    report = evaluate_retrieval_suite(
        db_path=eval_db,
        golden_path=golden_file,
        results_path=results_file,
        num_distractors=47,
        rebuild=True,
        embedder=embedder,
        show_progress=False,
    )
    assert report["corpus"]["num_captures"] == 50
    assert results_file.exists()
    assert report["modes"]["hybrid"]["overall"]["recall_at_5"] >= report["modes"]["bm25"]["overall"]["recall_at_5"]
    md = format_markdown_report(report)
    assert "| Hybrid RRF |" in md
    assert "| Exact Codes |" in md


def test_vector_index_cache_refreshes_on_insert_and_delete(tmp_path: Path) -> None:
    conn = init_db(tmp_path / "vec_cache.sqlite3")
    embedder = _EvalStubEmbedder()
    try:
        tracker = SessionTracker(conn)
        indexer = CaptureIndexer(conn, embedder=embedder)
        t0 = 1_764_900_000_000
        sess = tracker.get_or_create_session("chrome.exe", "Browser", t0)

        indexer.index_capture(
            CaptureRecord(
                capture_id="cap_first",
                session_id=sess.session_id,
                captured_at_ms=t0,
                app_name="chrome.exe",
                window_title="Cotton Tee",
                source_uri="https://www.myntra.com/1",
                extraction_route="uia",
            ),
            ocr_text="Roadster Men's Olive Crewneck T-Shirt",
            skip_duplicates=False,
        )

        searcher = HybridSearcher(conn, embedder=embedder)
        hits_1 = searcher.search("cotton casual top", retrieval_mode="dense")
        assert [h.capture.capture_id for h in hits_1] == ["cap_first"]
        assert searcher._vector_cache is not None
        assert searcher._vector_cache.db_total_chunks == 1

        # Insert a new matching capture -> cache must refresh automatically.
        indexer.index_capture(
            CaptureRecord(
                capture_id="cap_second",
                session_id=sess.session_id,
                captured_at_ms=t0 + 5_000,
                app_name="chrome.exe",
                window_title="Second Crewneck Tee",
                source_uri="https://www.myntra.com/2",
                extraction_route="uia",
            ),
            ocr_text="Another cotton crewneck shirt",
            skip_duplicates=False,
        )
        hits_2 = searcher.search("cotton casual top", retrieval_mode="dense")
        assert {h.capture.capture_id for h in hits_2} == {"cap_first", "cap_second"}
        assert searcher._vector_cache.db_total_chunks == 2

        # Soft-delete cap_first -> cache must refresh and exclude cap_first.
        with conn:
            conn.execute("UPDATE captures SET is_deleted = 1 WHERE capture_id = 'cap_first'")
        hits_3 = searcher.search("cotton casual top", retrieval_mode="dense")
        assert [h.capture.capture_id for h in hits_3] == ["cap_second"]
        assert searcher._vector_cache.db_active_captures == 1
    finally:
        conn.close()
