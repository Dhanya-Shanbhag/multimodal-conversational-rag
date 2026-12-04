"""
Retest known false-refuse / pilot questions after prompt+retry fix.
Saves a tagged run JSON; does not overwrite prior baselines.
"""
from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sentence_transformers import CrossEncoder, SentenceTransformer

from src.generate.answer import AskConfig, ask
from src.generate.grounding import GroundingConfig
from src.index.embed_index import IndexConfig
from src.retrieve.rerank import RetrieveRerankConfig

QUESTIONS = [
    ("q001", "What were Duolingo daily active users (DAUs) in Q1 2026?"),
    ("q002", "How many paid subscribers did Duolingo have at period end in Q1 2026?"),
    ("q003", "What was Duolingo revenue in Q1 2026?"),
    ("q004", "What was Duolingo total bookings in Q1 2026?"),
    ("q005", "What was Duolingo free cash flow in Q1 2026?"),
]


def main() -> int:
    cfg = AskConfig(
        retrieve=RetrieveRerankConfig(
            index=IndexConfig(chroma_dir=ROOT / "artifacts" / "chroma" / "v1")
        ),
        grounding=GroundingConfig(),
        ollama_model="mistral",
        judge_model="mistral",
        retry_on_false_refuse=True,
    )
    print("Loading models...", flush=True)
    embed = SentenceTransformer(cfg.retrieve.index.embed_model)
    rerank = CrossEncoder(cfg.retrieve.rerank_model)

    rows = []
    for qid, q in QUESTIONS:
        print("=" * 70, flush=True)
        print(qid, q, flush=True)
        res = ask(
            q,
            config=cfg,
            embed_model=embed,
            reranker=rerank,
            score_gen_faithfulness=True,
        )
        row = {
            "id": qid,
            "question": q,
            "refused": res["refused"],
            "grounding_reason": res["grounding"]["reason"],
            "top1_rerank": res["grounding"].get("top1_rerank"),
            "answer_preview": (res.get("answer") or "")[:300],
            "raw_preview": (res.get("raw_llm") or "")[:300],
            "false_refuse_retry": res.get("false_refuse_retry"),
            "faithfulness": (res.get("faithfulness") or {}).get("faithfulness"),
            "latency_s": res.get("latency_s"),
        }
        rows.append(row)
        print(
            f"  refused={row['refused']} faith={row['faithfulness']} "
            f"retry={bool((row.get('false_refuse_retry') or {}).get('attempted'))} "
            f"recovered={(row.get('false_refuse_retry') or {}).get('recovered')} "
            f"ans={row['answer_preview'][:120]!r}",
            flush=True,
        )

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = ROOT / "artifacts" / "runs" / f"retest_false_refuse_{stamp}_mistral.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "answer_model": "mistral",
        "fix": "prompt_tighten + insufficient_retry_on_strong_evidence",
        "n_answered": sum(1 for r in rows if not r["refused"]),
        "n_refused": sum(1 for r in rows if r["refused"]),
        "results": rows,
    }
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Wrote {out}", flush=True)
    print(
        json.dumps(
            {
                "n_answered": payload["n_answered"],
                "n_refused": payload["n_refused"],
                "ids_answered": [r["id"] for r in rows if not r["refused"]],
            },
            indent=2,
        ),
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
