"""
Compare vector-only top-5 vs retrieve(candidate_k) → rerank → final top-5.

Uses the frozen Chroma index. Does not call an LLM.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sentence_transformers import CrossEncoder, SentenceTransformer

from src.index.embed_index import DEFAULT_COLLECTION, DEFAULT_EMBED_MODEL, IndexConfig
from src.retrieve.rerank import (
    DEFAULT_CANDIDATE_K,
    DEFAULT_FINAL_K,
    DEFAULT_RERANK_MODEL,
    RetrieveRerankConfig,
    compare_vector_vs_rerank,
)

DEFAULT_QUERIES = [
    "What was Duolingo daily active users in Q1 2026?",
    "What was Capgemini revenue growth at constant exchange rates?",
    "What is Duolingo free cash flow in Q1 2026?",
    "Who is Capgemini writing to in the July 2026 letter?",
]


def _print_side_by_side(cmp: dict) -> None:
    print("=" * 78)
    print("Q:", cmp["query"])
    print(f"--- vector top-{cmp['final_k']} (by distance, lower better) ---")
    for h in cmp["vector_top"]:
        print(
            f"  {h['rank']}. dist={h['distance']:.4f} "
            f"p={h['page']} type={h['type']} | {h['text_preview'][:100]}"
        )
    print(f"--- rerank top-{cmp['final_k']} (from {cmp['candidate_k']} cands) ---")
    for h in cmp["rerank_top"]:
        print(
            f"  {h['rank']}. rr={h['rerank_score']:.4f} dist={h['vector_distance']:.4f} "
            f"p={h['page']} type={h['type']} | {h['text_preview'][:100]}"
        )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--chroma-dir", default=str(ROOT / "artifacts" / "chroma" / "v1"))
    parser.add_argument("--collection", default=DEFAULT_COLLECTION)
    parser.add_argument("--embed-model", default=DEFAULT_EMBED_MODEL)
    parser.add_argument("--rerank-model", default=DEFAULT_RERANK_MODEL)
    parser.add_argument("--candidate-k", type=int, default=DEFAULT_CANDIDATE_K)
    parser.add_argument("--final-k", type=int, default=DEFAULT_FINAL_K)
    parser.add_argument("--query", action="append", default=None)
    args = parser.parse_args()

    queries = args.query or DEFAULT_QUERIES
    cfg = RetrieveRerankConfig(
        index=IndexConfig(
            embed_model=args.embed_model,
            collection_name=args.collection,
            chroma_dir=Path(args.chroma_dir),
        ),
        rerank_model=args.rerank_model,
        candidate_k=args.candidate_k,
        final_k=args.final_k,
    )

    print("Loading embed + rerank models...", flush=True)
    embed_model = SentenceTransformer(cfg.index.embed_model)
    reranker = CrossEncoder(cfg.rerank_model)

    comparisons = []
    for q in queries:
        cmp = compare_vector_vs_rerank(
            q, config=cfg, embed_model=embed_model, reranker=reranker
        )
        comparisons.append(cmp)
        _print_side_by_side(cmp)

    out = Path(args.chroma_dir) / "rerank_probe.json"
    out.write_text(json.dumps(comparisons, indent=2), encoding="utf-8")
    print(f"Wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
