"""
Probe vector retrieval against the frozen Chroma index (no rerank/LLM).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sentence_transformers import SentenceTransformer

from src.index.embed_index import DEFAULT_COLLECTION, DEFAULT_EMBED_MODEL, IndexConfig, query_collection

DEFAULT_QUERIES = [
    "What was Duolingo daily active users in Q1 2026?",
    "What was Capgemini revenue growth at constant exchange rates?",
    "What is Duolingo free cash flow in Q1 2026?",
    "Who is Capgemini writing to in the July 2026 letter?",
]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--chroma-dir", default=str(ROOT / "artifacts" / "chroma" / "v1"))
    parser.add_argument("--collection", default=DEFAULT_COLLECTION)
    parser.add_argument("--embed-model", default=DEFAULT_EMBED_MODEL)
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--query", action="append", default=None)
    args = parser.parse_args()

    queries = args.query or DEFAULT_QUERIES
    config = IndexConfig(
        embed_model=args.embed_model,
        collection_name=args.collection,
        chroma_dir=Path(args.chroma_dir),
    )
    model = SentenceTransformer(config.embed_model)
    results = []
    for q in queries:
        res = query_collection(q, config=config, n_results=args.k, model=model)
        results.append(res)
        print("=" * 70)
        print("Q:", q)
        for i, hit in enumerate(res["hits"], 1):
            md = hit["metadata"]
            print(
                f"  {i}. dist={hit['distance']:.4f} "
                f"pdf={md.get('pdf_name','')[:40]} p={md.get('page')} type={md.get('type')}"
            )
            print("     ", hit["text"][:140].replace("\n", " | "))

    out = Path(args.chroma_dir) / "retrieve_probe.json"
    out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
