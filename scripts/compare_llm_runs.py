"""
Compare two frozen generation eval runs (e.g. mistral vs qwen2.5:1.5b).

Does not overwrite baselines. Writes a comparison JSON under artifacts/runs/.
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]


def _load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _gen_index(payload: dict[str, Any]) -> dict[str, dict[str, Any]]:
    rows = payload.get("generation_rows") or []
    return {r["id"]: r for r in rows}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", required=True, help="Path to mistral (or baseline) eval JSON")
    parser.add_argument("--candidate", required=True, help="Path to candidate eval JSON")
    parser.add_argument(
        "--out",
        default="",
        help="Output comparison JSON path (default under artifacts/runs/)",
    )
    args = parser.parse_args()

    base = _load(Path(args.baseline))
    cand = _load(Path(args.candidate))
    b_sum = base.get("summary") or {}
    c_sum = cand.get("summary") or {}
    b_gen = b_sum.get("generation") or {}
    c_gen = c_sum.get("generation") or {}
    b_rows = _gen_index(base)
    c_rows = _gen_index(cand)
    ids = sorted(set(b_rows) | set(c_rows))

    per_q = []
    for qid in ids:
        b = b_rows.get(qid) or {}
        c = c_rows.get(qid) or {}
        bl = b.get("latency_s") or {}
        cl = c.get("latency_s") or {}
        per_q.append(
            {
                "id": qid,
                "baseline": {
                    "model": b.get("answer_model") or b_sum.get("answer_model"),
                    "refused": b.get("refused"),
                    "label": b.get("label"),
                    "faithfulness": b.get("faithfulness"),
                    "total_s": bl.get("total_s"),
                    "llm_ttft_s": bl.get("llm_ttft_s"),
                    "llm_total_s": bl.get("llm_total_s"),
                    "answer_preview": b.get("answer_preview"),
                },
                "candidate": {
                    "model": c.get("answer_model") or c_sum.get("answer_model"),
                    "refused": c.get("refused"),
                    "label": c.get("label"),
                    "faithfulness": c.get("faithfulness"),
                    "total_s": cl.get("total_s"),
                    "llm_ttft_s": cl.get("llm_ttft_s"),
                    "llm_total_s": cl.get("llm_total_s"),
                    "answer_preview": c.get("answer_preview"),
                },
            }
        )

    comparison = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "baseline_path": str(Path(args.baseline)),
        "candidate_path": str(Path(args.candidate)),
        "retrieval_note": (
            "Hit@k/MRR are LLM-independent; use baseline retrieval_aggregate for both."
        ),
        "retrieval_aggregate_baseline": b_sum.get("retrieval_aggregate"),
        "baseline_answer_model": b_sum.get("answer_model") or "mistral",
        "candidate_answer_model": c_sum.get("answer_model"),
        "judge_model_baseline": b_sum.get("judge_model") or "mistral",
        "judge_model_candidate": c_sum.get("judge_model"),
        "generation_aggregate": {
            "baseline": {
                "n_evaluated": b_gen.get("n_evaluated"),
                "n_answered": b_gen.get("n_answered"),
                "n_refused": b_gen.get("n_refused"),
                "faithfulness_mean": b_gen.get("faithfulness_mean"),
                "latency_mean_s": b_gen.get("latency_mean_s"),
            },
            "candidate": {
                "n_evaluated": c_gen.get("n_evaluated"),
                "n_answered": c_gen.get("n_answered"),
                "n_refused": c_gen.get("n_refused"),
                "faithfulness_mean": c_gen.get("faithfulness_mean"),
                "latency_mean_s": c_gen.get("latency_mean_s"),
            },
        },
        "per_query": per_q,
    }

    # Simple speedup if both have mean totals
    b_tot = ((b_gen.get("latency_mean_s") or {}).get("total_s"))
    c_tot = ((c_gen.get("latency_mean_s") or {}).get("total_s"))
    if isinstance(b_tot, (int, float)) and isinstance(c_tot, (int, float)) and c_tot > 0:
        comparison["total_latency_speedup_vs_baseline"] = round(float(b_tot) / float(c_tot), 3)

    out = Path(args.out) if args.out else None
    if out is None:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        out = ROOT / "artifacts" / "runs" / f"compare_llm_{stamp}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(comparison, indent=2), encoding="utf-8")

    print(json.dumps(comparison["generation_aggregate"], indent=2))
    if "total_latency_speedup_vs_baseline" in comparison:
        print("speedup_vs_baseline:", comparison["total_latency_speedup_vs_baseline"])
    print(f"Wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
