"""
Retrieve candidates from Chroma, then rerank with a local cross-encoder.

Design:
  - candidate_k: broad vector pool (e.g. 20–40)
  - final_k: small context for the LLM (default 5)
  - Keep vector scores AND rerank scores so we can diagnose failures separately.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

from sentence_transformers import CrossEncoder, SentenceTransformer

from src.index.embed_index import IndexConfig, query_collection

DEFAULT_RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
DEFAULT_CANDIDATE_K = 30
DEFAULT_FINAL_K = 5


@dataclass
class RetrieveRerankConfig:
    index: IndexConfig = field(default_factory=IndexConfig)
    rerank_model: str = DEFAULT_RERANK_MODEL
    candidate_k: int = DEFAULT_CANDIDATE_K
    final_k: int = DEFAULT_FINAL_K


def retrieve_then_rerank(
    query: str,
    *,
    config: RetrieveRerankConfig,
    embed_model: SentenceTransformer | None = None,
    reranker: CrossEncoder | None = None,
) -> dict[str, Any]:
    if config.final_k > config.candidate_k:
        raise ValueError("final_k must be <= candidate_k")

    embed_model = embed_model or SentenceTransformer(config.index.embed_model)
    reranker = reranker or CrossEncoder(config.rerank_model)

    t_vec0 = time.perf_counter()
    retrieved = query_collection(
        query,
        config=config.index,
        n_results=config.candidate_k,
        model=embed_model,
    )
    t_vector_search_s = time.perf_counter() - t_vec0
    candidates = retrieved["hits"]

    if not candidates:
        return {
            "query": query,
            "candidate_k": config.candidate_k,
            "final_k": config.final_k,
            "embed_model": config.index.embed_model,
            "rerank_model": config.rerank_model,
            "candidates": [],
            "candidates_vector_order": [],
            "candidates_reranked": [],
            "final": [],
            "latency_s": {
                "vector_search": round(t_vector_search_s, 4),
                "rerank": 0.0,
                "retrieve_rerank_total": round(t_vector_search_s, 4),
            },
        }

    t_rr0 = time.perf_counter()
    pairs = [(query, hit["text"]) for hit in candidates]
    scores = reranker.predict(pairs)
    # CrossEncoder may return numpy array
    scored = []
    for hit, score in zip(candidates, scores):
        item = {
            **hit,
            "vector_distance": hit["distance"],
            "rerank_score": float(score),
        }
        scored.append(item)

    scored_sorted = sorted(scored, key=lambda x: x["rerank_score"], reverse=True)
    final = scored_sorted[: config.final_k]
    t_rerank_s = time.perf_counter() - t_rr0

    return {
        "query": query,
        "candidate_k": config.candidate_k,
        "final_k": config.final_k,
        "embed_model": config.index.embed_model,
        "rerank_model": config.rerank_model,
        "candidates_vector_order": candidates,
        "candidates_reranked": scored_sorted,
        "final": final,
        "latency_s": {
            "vector_search": round(t_vector_search_s, 4),
            "rerank": round(t_rerank_s, 4),
            "retrieve_rerank_total": round(t_vector_search_s + t_rerank_s, 4),
        },
    }


def compare_vector_vs_rerank(
    query: str,
    *,
    config: RetrieveRerankConfig,
    embed_model: SentenceTransformer | None = None,
    reranker: CrossEncoder | None = None,
) -> dict[str, Any]:
    """Side-by-side: top-final_k by vector distance vs after rerank."""
    result = retrieve_then_rerank(
        query,
        config=config,
        embed_model=embed_model,
        reranker=reranker,
    )
    vector_top = result["candidates_vector_order"][: config.final_k]
    return {
        "query": query,
        "vector_top": [
            {
                "rank": i + 1,
                "chunk_id": h["chunk_id"],
                "distance": h["distance"],
                "pdf_name": h["metadata"].get("pdf_name"),
                "page": h["metadata"].get("page"),
                "type": h["metadata"].get("type"),
                "text_preview": h["text"][:160].replace("\n", " | "),
            }
            for i, h in enumerate(vector_top)
        ],
        "rerank_top": [
            {
                "rank": i + 1,
                "chunk_id": h["chunk_id"],
                "vector_distance": h["vector_distance"],
                "rerank_score": h["rerank_score"],
                "pdf_name": h["metadata"].get("pdf_name"),
                "page": h["metadata"].get("page"),
                "type": h["metadata"].get("type"),
                "text_preview": h["text"][:160].replace("\n", " | "),
            }
            for i, h in enumerate(result["final"])
        ],
        "candidate_k": config.candidate_k,
        "final_k": config.final_k,
    }
