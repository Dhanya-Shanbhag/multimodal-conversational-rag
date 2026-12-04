"""
Ask a question against the frozen multimodal RAG index (retrieve → rerank → ground → Ollama).
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sentence_transformers import CrossEncoder, SentenceTransformer

from src.generate.answer import AskConfig, ask
from src.generate.grounding import GroundingConfig
from src.generate.ollama_client import DEFAULT_HOST, DEFAULT_MODEL
from src.index.embed_index import DEFAULT_COLLECTION, DEFAULT_EMBED_MODEL, IndexConfig
from src.retrieve.rerank import (
    DEFAULT_CANDIDATE_K,
    DEFAULT_FINAL_K,
    DEFAULT_RERANK_MODEL,
    RetrieveRerankConfig,
)


def main() -> int:
    parser = argparse.ArgumentParser(description="Grounded RAG ask (local Ollama)")
    parser.add_argument("question", nargs="?", help="Question to ask")
    parser.add_argument("--question", dest="question_flag", default=None)
    parser.add_argument("--chroma-dir", default=str(ROOT / "artifacts" / "chroma" / "v1"))
    parser.add_argument("--collection", default=DEFAULT_COLLECTION)
    parser.add_argument("--embed-model", default=DEFAULT_EMBED_MODEL)
    parser.add_argument("--rerank-model", default=DEFAULT_RERANK_MODEL)
    parser.add_argument("--candidate-k", type=int, default=DEFAULT_CANDIDATE_K)
    parser.add_argument("--final-k", type=int, default=DEFAULT_FINAL_K)
    parser.add_argument(
        "--llm-provider",
        choices=["ollama", "openai_compatible"],
        default="ollama",
        help="ollama (default, local) or openai_compatible (Groq/HF via API key)",
    )
    parser.add_argument("--ollama-model", default=DEFAULT_MODEL)
    parser.add_argument("--ollama-host", default=DEFAULT_HOST)
    parser.add_argument(
        "--openai-model",
        default=None,
        help="Model id for openai_compatible (default from AskConfig / Groq openai/gpt-oss-20b)",
    )
    parser.add_argument("--min-top1-rerank", type=float, default=1.0)
    parser.add_argument(
        "--probe",
        action="store_true",
        help="Run a small in-scope + OOD probe set instead of one question",
    )
    args = parser.parse_args()

    cfg = AskConfig(
        retrieve=RetrieveRerankConfig(
            index=IndexConfig(
                embed_model=args.embed_model,
                collection_name=args.collection,
                chroma_dir=Path(args.chroma_dir),
            ),
            rerank_model=args.rerank_model,
            candidate_k=args.candidate_k,
            final_k=args.final_k,
        ),
        grounding=GroundingConfig(min_top1_rerank=args.min_top1_rerank),
        llm_provider=args.llm_provider,
        ollama_model=args.ollama_model,
        ollama_host=args.ollama_host,
    )
    if args.openai_model:
        cfg.openai_model = args.openai_model

    print("Loading embed + rerank models...", flush=True)
    embed_model = SentenceTransformer(cfg.retrieve.index.embed_model)
    reranker = CrossEncoder(cfg.retrieve.rerank_model)

    if args.probe:
        questions = [
            "What was Duolingo daily active users in Q1 2026?",
            "What was Capgemini revenue growth at constant exchange rates in 2025?",
            "What is Tesla's Q1 2026 revenue?",  # OOD
            "Who won the 2022 FIFA World Cup?",  # OOD
        ]
    else:
        q = args.question_flag or args.question
        if not q:
            parser.error("Provide a question or use --probe")
        questions = [q]

    runs_dir = ROOT / "artifacts" / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_path = runs_dir / f"ask_{stamp}.json"

    results = []
    for q in questions:
        print("=" * 78, flush=True)
        print("Q:", q, flush=True)
        res = ask(q, config=cfg, embed_model=embed_model, reranker=reranker)
        results.append(res)
        print("grounding:", res["grounding"]["allow"], "-", res["grounding"]["reason"], flush=True)
        print("refused:", res["refused"], flush=True)
        print(res["answer"], flush=True)
        if res.get("citations"):
            print("citation tags:", [c["tag"] for c in res["citations"]], flush=True)
        lat = res.get("latency_s") or {}
        print(
            "latency_s:",
            f"vec={lat.get('vector_search_s')} rerank={lat.get('rerank_s')} "
            f"ttft={lat.get('llm_ttft_s')} llm={lat.get('llm_total_s')} "
            f"total={lat.get('total_s')}",
            flush=True,
        )

    payload = {"created_at_utc": datetime.now(timezone.utc).isoformat(), "results": results}
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
