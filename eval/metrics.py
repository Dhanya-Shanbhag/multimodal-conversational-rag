"""
Retrieval + refusal metrics for the frozen eval set.

Hit@k / Recall@k / MRR@k are computed at (pdf_name, page) level.
Separates vector-only ranking from reranked ranking.
"""
from __future__ import annotations

from typing import Any, Iterable


def _page_key(pdf_name: str, page: int) -> tuple[str, int]:
    return (str(pdf_name), int(page))


def relevant_keys(qrels_for_q: list[dict[str, Any]], min_relevance: int = 1) -> set[tuple[str, int]]:
    keys: set[tuple[str, int]] = set()
    for row in qrels_for_q:
        if int(row.get("relevance", 0)) >= min_relevance:
            keys.add(_page_key(row["pdf_name"], row["page"]))
    return keys


def hits_to_page_keys(hits: list[dict[str, Any]]) -> list[tuple[str, int]]:
    """Preserve rank order; dedupe pages keeping first occurrence."""
    seen: set[tuple[str, int]] = set()
    ordered: list[tuple[str, int]] = []
    for h in hits:
        md = h.get("metadata") or {}
        key = _page_key(md.get("pdf_name", ""), md.get("page", -1))
        if key in seen:
            continue
        seen.add(key)
        ordered.append(key)
    return ordered


def hit_at_k(ranked_pages: list[tuple[str, int]], relevant: set[tuple[str, int]], k: int) -> float:
    if not relevant:
        return 0.0
    top = set(ranked_pages[:k])
    return 1.0 if top & relevant else 0.0


def recall_at_k(ranked_pages: list[tuple[str, int]], relevant: set[tuple[str, int]], k: int) -> float:
    if not relevant:
        return 0.0
    top = set(ranked_pages[:k])
    return len(top & relevant) / len(relevant)


def mrr_at_k(ranked_pages: list[tuple[str, int]], relevant: set[tuple[str, int]], k: int) -> float:
    if not relevant:
        return 0.0
    for i, page in enumerate(ranked_pages[:k], start=1):
        if page in relevant:
            return 1.0 / i
    return 0.0


def aggregate_metrics(rows: Iterable[dict[str, float]]) -> dict[str, float]:
    rows = list(rows)
    if not rows:
        return {}
    keys = rows[0].keys()
    return {k: round(sum(r[k] for r in rows) / len(rows), 4) for k in keys}


def refusal_confusion(should_refuse: bool, did_refuse: bool) -> str:
    if should_refuse and did_refuse:
        return "true_refuse"
    if should_refuse and not did_refuse:
        return "false_answer"  # answered OOD — bad
    if not should_refuse and did_refuse:
        return "false_refuse"  # refused in-scope — bad
    return "true_answer"
