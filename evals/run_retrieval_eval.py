"""Reproducible retrieval benchmark across BM25-only, Dense-only, and Hybrid RRF."""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
_EVAL_DIR = Path(__file__).resolve().parent
for _p in (str(_SRC_DIR), str(_EVAL_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from ghosttrace.config import IndexingConfig, RecallConfig  # noqa: E402
from ghosttrace.recall.hybrid_search import HybridSearcher, RetrievalMode  # noqa: E402
from ghosttrace.storage.db import init_db  # noqa: E402
from ghosttrace.storage.indexer import FastEmbedTextEmbedder, TextEmbedder  # noqa: E402
from seed_corpus import (  # noqa: E402
    DEFAULT_EVAL_DB_PATH,
    DEFAULT_GOLDEN_PATH,
    DEFAULT_NUM_DISTRACTORS,
    DEFAULT_SEED,
    SeedStats,
    ensure_seeded_db,
)

DEFAULT_RESULTS_PATH = _EVAL_DIR / "results" / "retrace_eval.json"
MODES: tuple[RetrievalMode, ...] = ("bm25", "dense", "hybrid")
CATEGORY_ORDER: tuple[str, ...] = (
    "Exact Codes",
    "Semantic/Synonyms",
    "Visual",
    "Time/App Filtered",
    "Noisy OCR",
)
WARMUP_QUERIES: tuple[str, ...] = (
    "sqlite3.OperationalError database is locked",
    "cotton casual top",
    "red deadlock flowchart",
    "shirts on myntra in the last 30 min",
    "hotel booking confirmation",
)


def compute_recall_at_k(ranks: Sequence[int | None], k: int = 5) -> float:
    """Fraction of queries whose target capture appears within top ``k`` hits."""
    if not ranks:
        return 0.0
    hits = sum(1 for r in ranks if r is not None and 1 <= r <= k)
    return hits / len(ranks)


def compute_mrr(ranks: Sequence[int | None], max_rank: int = 10) -> float:
    """Mean Reciprocal Rank truncated at ``max_rank`` (0 if absent or > max_rank)."""
    if not ranks:
        return 0.0
    total = sum((1.0 / r) for r in ranks if r is not None and 1 <= r <= max_rank)
    return total / len(ranks)


def compute_percentile(values: Sequence[float], percentile: float) -> float:
    """Linearly interpolated percentile over ``values`` (0 <= percentile <= 100)."""
    if not values:
        return 0.0
    if not 0.0 <= percentile <= 100.0:
        raise ValueError(f"percentile must be in [0, 100], got {percentile}")
    ordered = sorted(float(v) for v in values)
    if len(ordered) == 1:
        return ordered[0]
    pos = (percentile / 100.0) * (len(ordered) - 1)
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return ordered[lo]
    frac = pos - lo
    return ordered[lo] * (1.0 - frac) + ordered[hi] * frac


def _summarize_records(records: list[dict[str, Any]]) -> dict[str, Any]:
    ranks = [rec["rank"] for rec in records]
    latencies = [rec["latency_ms"] for rec in records]
    return {
        "count": len(records),
        "recall_at_5": round(compute_recall_at_k(ranks, k=5), 4),
        "mrr": round(compute_mrr(ranks, max_rank=10), 4),
        "p50_latency_ms": round(compute_percentile(latencies, 50.0), 2),
        "p95_latency_ms": round(compute_percentile(latencies, 95.0), 2),
        "mean_latency_ms": round(sum(latencies) / len(latencies), 2) if latencies else 0.0,
    }


def warmup_searcher(
    searcher: HybridSearcher,
    *,
    now_ms: int,
    warmup_queries: Sequence[str] = WARMUP_QUERIES,
) -> None:
    """Warm up FastEmbed ONNX session and SQLite page cache with untimed queries."""
    for idx, q in enumerate(warmup_queries):
        mode: RetrievalMode = MODES[idx % len(MODES)]
        searcher.search_with_metadata(
            q,
            limit=10,
            expand_neighbors=True,
            now_ms=now_ms,
            retrieval_mode=mode,
        )


def evaluate_mode(
    searcher: HybridSearcher,
    golden_cases: list[dict[str, Any]],
    *,
    mode: RetrievalMode,
    now_ms: int,
    top_k_mrr: int = 10,
) -> dict[str, Any]:
    """Run all golden queries sequentially for a single retrieval mode."""
    per_query: list[dict[str, Any]] = []
    for case in golden_cases:
        query = str(case["query"])
        target_id = str(case["target_capture_id"])

        t0 = time.perf_counter()
        result = searcher.search_with_metadata(
            query,
            limit=top_k_mrr,
            expand_neighbors=True,
            now_ms=now_ms,
            retrieval_mode=mode,
        )
        latency_ms = (time.perf_counter() - t0) * 1000.0

        hit_ids = [hit.capture.capture_id for hit in result.hits[:top_k_mrr]]
        try:
            rank: int | None = hit_ids.index(target_id) + 1
        except ValueError:
            rank = None

        per_query.append(
            {
                "query_id": case["query_id"],
                "category": case["category"],
                "query": query,
                "target_capture_id": target_id,
                "rank": rank,
                "hit_at_5": bool(rank is not None and rank <= 5),
                "reciprocal_rank": round(1.0 / rank, 6) if (rank is not None and rank <= top_k_mrr) else 0.0,
                "latency_ms": round(latency_ms, 3),
                "top_hit_ids": hit_ids[:5],
            }
        )

    overall = _summarize_records(per_query)

    categories_seen = list(CATEGORY_ORDER)
    for rec in per_query:
        if rec["category"] not in categories_seen:
            categories_seen.append(rec["category"])

    by_category: dict[str, dict[str, Any]] = {}
    for cat in categories_seen:
        cat_records = [r for r in per_query if r["category"] == cat]
        if cat_records:
            by_category[cat] = _summarize_records(cat_records)

    return {
        "mode": mode,
        "overall": overall,
        "by_category": by_category,
        "queries": per_query,
    }


def evaluate_retrieval_suite(
    db_path: Path = DEFAULT_EVAL_DB_PATH,
    *,
    golden_path: Path = DEFAULT_GOLDEN_PATH,
    results_path: Path | None = DEFAULT_RESULTS_PATH,
    seed: int = DEFAULT_SEED,
    num_distractors: int = DEFAULT_NUM_DISTRACTORS,
    rebuild: bool = False,
    embedder: TextEmbedder | None = None,
    modes: Sequence[RetrievalMode] = MODES,
    recall_config: RecallConfig | None = None,
    show_progress: bool = True,
) -> dict[str, Any]:
    """Seed/load isolated corpus, run warmup, evaluate all modes, and persist JSON results."""
    idx_cfg = IndexingConfig()
    active_embedder: TextEmbedder = (
        embedder
        if embedder is not None
        else FastEmbedTextEmbedder(
            model_name="sentence-transformers/all-MiniLM-L6-v2",
            cache_dir=idx_cfg.embedding_cache_dir,
        )
    )

    stats: SeedStats = ensure_seeded_db(
        db_path=db_path,
        golden_path=golden_path,
        seed=seed,
        num_distractors=num_distractors,
        rebuild=rebuild,
        embedder=active_embedder,
        show_progress=show_progress,
    )

    with golden_path.open("r", encoding="utf-8") as fh:
        golden_cases: list[dict[str, Any]] = json.load(fh)

    conn = init_db(stats.db_path)
    try:
        searcher = HybridSearcher(
            conn,
            embedder=active_embedder,
            config=recall_config if recall_config is not None else RecallConfig(),
        )
        warmup_searcher(searcher, now_ms=stats.eval_now_ms)

        mode_results: dict[str, dict[str, Any]] = {}
        for mode in modes:
            if show_progress:
                print(f"[eval] Running {len(golden_cases)} queries in mode='{mode}'...")
            mode_results[mode] = evaluate_mode(
                searcher,
                golden_cases,
                mode=mode,
                now_ms=stats.eval_now_ms,
            )
    finally:
        conn.close()

    report: dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "corpus": {
            "db_path": str(stats.db_path),
            "num_captures": stats.num_captures,
            "num_chunks": stats.num_chunks,
            "num_golden_queries": len(golden_cases),
            "eval_now_ms": stats.eval_now_ms,
            "seed": seed,
            "rebuilt": stats.rebuilt,
            "embedder_dim": active_embedder.dim,
            "embedder_type": type(active_embedder).__name__,
        },
        "modes": mode_results,
    }

    if results_path is not None:
        results_path.parent.mkdir(parents=True, exist_ok=True)
        with results_path.open("w", encoding="utf-8") as fh:
            json.dump(report, fh, indent=2)

    return report


def format_markdown_report(report: dict[str, Any]) -> str:
    """Render overall and per-category Markdown comparison tables."""
    corpus = report["corpus"]
    modes_data = report["modes"]
    mode_names = [m for m in MODES if m in modes_data] + [
        m for m in modes_data if m not in MODES
    ]

    lines: list[str] = [
        "# ReTrace Retrieval Evaluation",
        "",
        (
            f"- **Corpus:** `{corpus['num_captures']:,}` captures, "
            f"`{corpus['num_chunks']:,}` chunks (`seed={corpus['seed']}`)"
        ),
        f"- **Queries:** `{corpus['num_golden_queries']}` golden queries (`5` untimed warmup queries)",
        f"- **Embedder:** `{corpus['embedder_type']}` (`dim={corpus['embedder_dim']}`)",
        "",
        "## Overall Comparison",
        "",
        "| Mode | Recall@5 | MRR@10 | p50 Latency (ms) | p95 Latency (ms) |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    label_map = {"bm25": "BM25-only", "dense": "Dense-only", "hybrid": "Hybrid RRF"}
    for m in mode_names:
        ov = modes_data[m]["overall"]
        lines.append(
            f"| {label_map.get(m, m)} | {ov['recall_at_5'] * 100:.1f}% | "
            f"{ov['mrr']:.4f} | {ov['p50_latency_ms']:.2f} | {ov['p95_latency_ms']:.2f} |"
        )

    categories: list[str] = []
    for m in mode_names:
        for cat in modes_data[m]["by_category"]:
            if cat not in categories:
                categories.append(cat)

    lines.extend(
        [
            "",
            "## Per-Category Breakdown",
            "",
            "| Category | N | BM25 R@5 / MRR | Dense R@5 / MRR | Hybrid R@5 / MRR |",
            "| --- | ---: | ---: | ---: | ---: |",
        ]
    )
    for cat in categories:
        count = 0
        cells: list[str] = []
        for m in ("bm25", "dense", "hybrid"):
            cat_stats = modes_data.get(m, {}).get("by_category", {}).get(cat)
            if cat_stats:
                count = cat_stats["count"]
                cells.append(f"{cat_stats['recall_at_5'] * 100:.1f}% / {cat_stats['mrr']:.3f}")
            else:
                cells.append("-")
        lines.append(f"| {cat} | {count} | {cells[0]} | {cells[1]} | {cells[2]} |")

    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run ReTrace BM25 vs Dense vs Hybrid RRF evaluation.")
    parser.add_argument("--db-path", type=Path, default=DEFAULT_EVAL_DB_PATH)
    parser.add_argument("--golden-path", type=Path, default=DEFAULT_GOLDEN_PATH)
    parser.add_argument("--results-path", type=Path, default=DEFAULT_RESULTS_PATH)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--distractors", type=int, default=DEFAULT_NUM_DISTRACTORS)
    parser.add_argument("--rebuild", action="store_true", help="Regenerate cached 10k SQLite DB.")
    args = parser.parse_args()

    report = evaluate_retrieval_suite(
        db_path=args.db_path,
        golden_path=args.golden_path,
        results_path=args.results_path,
        seed=args.seed,
        num_distractors=args.distractors,
        rebuild=args.rebuild,
        show_progress=True,
    )
    print()
    print(format_markdown_report(report))
    print(f"\nSaved full JSON results to: {args.results_path}")


if __name__ == "__main__":
    main()
