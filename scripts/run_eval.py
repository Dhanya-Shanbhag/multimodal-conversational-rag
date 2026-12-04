"""
Run frozen eval:
  - Retrieval: Hit@k / Recall@k / MRR@k (vector vs rerank), page-level qrels
  - Refusal: grounding gate on all questions; optional LLM ask for OOD (+ spot in-scope)
  - Generation (optional): stage latency + local faithfulness judge on answered asks

Does not rebuild the Chroma index.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sentence_transformers import CrossEncoder, SentenceTransformer

from eval.metrics import (
    aggregate_metrics,
    hit_at_k,
    hits_to_page_keys,
    mrr_at_k,
    recall_at_k,
    refusal_confusion,
    relevant_keys,
)
from src.generate.answer import AskConfig, ask
from src.generate.grounding import GroundingConfig, assess_evidence
from src.index.embed_index import IndexConfig
from src.retrieve.rerank import RetrieveRerankConfig, retrieve_then_rerank

KS = (1, 3, 5, 10)


def _mean(vals: list[float | None]) -> float | None:
    xs = [float(v) for v in vals if v is not None]
    return round(statistics.mean(xs), 4) if xs else None


def _summarize_latency(rows: list[dict[str, Any]]) -> dict[str, Any]:
    keys = [
        "vector_search_s",
        "rerank_s",
        "grounding_s",
        "llm_ttft_s",
        "llm_decode_s",
        "llm_total_s",
        "faithfulness_judge_s",
        "total_s",
    ]
    return {k: _mean([r.get(k) for r in rows]) for k in keys}


def load_questions(path: Path) -> list[dict]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def metric_row(ranked_pages, relevant, prefix: str) -> dict[str, float]:
    out: dict[str, float] = {}
    for k in KS:
        out[f"{prefix}_hit@{k}"] = hit_at_k(ranked_pages, relevant, k)
        out[f"{prefix}_recall@{k}"] = recall_at_k(ranked_pages, relevant, k)
        out[f"{prefix}_mrr@{k}"] = mrr_at_k(ranked_pages, relevant, k)
    return out


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--questions", default=str(ROOT / "eval" / "questions.jsonl"))
    parser.add_argument("--qrels", default=str(ROOT / "eval" / "qrels.json"))
    parser.add_argument("--chroma-dir", default=str(ROOT / "artifacts" / "chroma" / "v1"))
    parser.add_argument("--candidate-k", type=int, default=30)
    parser.add_argument("--final-k", type=int, default=5)
    parser.add_argument("--min-top1-rerank", type=float, default=1.0)
    parser.add_argument(
        "--with-llm-ood",
        action="store_true",
        help="Also run full Ollama ask on OOD questions (slower)",
    )
    parser.add_argument(
        "--with-llm-inscope-sample",
        type=int,
        default=0,
        help="Also run full ask on N in-scope questions (spot-check false refusals)",
    )
    parser.add_argument(
        "--with-generation",
        action="store_true",
        help="Run ask+latency+faithfulness on in-scope questions (generation eval)",
    )
    parser.add_argument(
        "--generation-limit",
        type=int,
        default=0,
        help="Limit in-scope generation eval to N questions (0=all)",
    )
    parser.add_argument(
        "--ollama-model",
        default="mistral",
        help="Answer LLM via Ollama (generation A/B)",
    )
    parser.add_argument(
        "--judge-model",
        default="mistral",
        help="Faithfulness judge model (keep fixed across A/B)",
    )
    parser.add_argument(
        "--run-tag",
        default="",
        help="Optional tag appended to eval output filename (e.g. qwen25_1p5b)",
    )
    args = parser.parse_args()

    questions = load_questions(Path(args.questions))
    qrels_all = json.loads(Path(args.qrels).read_text(encoding="utf-8"))
    qrels_all = {k: v for k, v in qrels_all.items() if not k.startswith("_")}

    cfg = RetrieveRerankConfig(
        index=IndexConfig(chroma_dir=Path(args.chroma_dir)),
        candidate_k=args.candidate_k,
        final_k=args.final_k,
    )
    grounding_cfg = GroundingConfig(min_top1_rerank=args.min_top1_rerank)
    ask_cfg = AskConfig(
        retrieve=cfg,
        grounding=grounding_cfg,
        ollama_model=args.ollama_model,
        judge_model=args.judge_model,
    )

    print("Loading models...", flush=True)
    embed_model = SentenceTransformer(cfg.index.embed_model)
    reranker = CrossEncoder(cfg.rerank_model)

    per_query = []
    retrieval_rows = []
    grounding_labels = []

    for q in questions:
        qid = q["id"]
        print(f"[{qid}] {q['question'][:70]}", flush=True)
        rr = retrieve_then_rerank(
            q["question"],
            config=cfg,
            embed_model=embed_model,
            reranker=reranker,
        )
        vector_pages = hits_to_page_keys(rr["candidates_vector_order"])
        rerank_pages = hits_to_page_keys(rr["candidates_reranked"])
        final_pages = hits_to_page_keys(rr["final"])

        decision = assess_evidence(rr["final"], config=grounding_cfg)
        did_refuse_ground = not decision.allow
        should_refuse = bool(q.get("should_refuse"))
        g_label = refusal_confusion(should_refuse, did_refuse_ground)
        grounding_labels.append(g_label)

        row: dict = {
            "id": qid,
            "type": q["type"],
            "question": q["question"],
            "should_refuse": should_refuse,
            "grounding_allow": decision.allow,
            "grounding_reason": decision.reason,
            "grounding_top1_rerank": decision.top1_rerank,
            "grounding_label": g_label,
            "final_pages": [{"pdf": p, "page": pg} for p, pg in final_pages],
        }

        if q["type"] == "in_scope":
            relevant = relevant_keys(qrels_all.get(qid, []))
            m = {}
            m.update(metric_row(vector_pages, relevant, "vector"))
            m.update(metric_row(rerank_pages, relevant, "rerank"))
            # Also score the packed final_k list specifically
            for k in (1, 3, 5):
                m[f"final_hit@{k}"] = hit_at_k(final_pages, relevant, k)
                m[f"final_mrr@{k}"] = mrr_at_k(final_pages, relevant, k)
            row["metrics"] = m
            row["relevant_pages"] = [{"pdf": p, "page": pg} for p, pg in sorted(relevant)]
            retrieval_rows.append(m)

        per_query.append(row)

    # Optional LLM refusal checks / generation eval
    llm_results = []
    generation_rows: list[dict[str, Any]] = []
    ood_qs = [q for q in questions if q["type"] == "ood"]
    inscope_qs = [q for q in questions if q["type"] == "in_scope"]
    llm_targets = []
    if args.with_llm_ood:
        llm_targets.extend(ood_qs)
    if args.with_llm_inscope_sample > 0:
        llm_targets.extend(inscope_qs[: args.with_llm_inscope_sample])

    gen_targets: list[dict] = []
    if args.with_generation:
        gen_targets = list(inscope_qs)
        if args.generation_limit and args.generation_limit > 0:
            gen_targets = gen_targets[: args.generation_limit]

    # Avoid duplicate asks when sample overlaps generation set
    gen_ids = {q["id"] for q in gen_targets}
    llm_targets = [q for q in llm_targets if q["id"] not in gen_ids]

    for q in gen_targets:
        print(f"[gen {q['id']}] ask + faithfulness...", flush=True)
        res = ask(
            q["question"],
            config=ask_cfg,
            embed_model=embed_model,
            reranker=reranker,
            score_gen_faithfulness=True,
        )
        label = refusal_confusion(bool(q["should_refuse"]), bool(res["refused"]))
        lat = res.get("latency_s") or {}
        faith = res.get("faithfulness") or {}
        gen_row = {
            "id": q["id"],
            "type": q["type"],
            "answer_model": args.ollama_model,
            "judge_model": args.judge_model,
            "should_refuse": q["should_refuse"],
            "refused": res["refused"],
            "label": label,
            "grounding": res["grounding"],
            "answer_preview": (res.get("answer") or "")[:240],
            "latency_s": lat,
            "faithfulness": faith.get("faithfulness") if isinstance(faith, dict) else None,
            "n_claims": faith.get("n_claims") if isinstance(faith, dict) else None,
            "unsupported_claims": faith.get("unsupported_claims")
            if isinstance(faith, dict)
            else None,
        }
        generation_rows.append(gen_row)
        for row in per_query:
            if row["id"] == q["id"]:
                row["generation"] = gen_row
                break
        print(
            f"  refused={res['refused']} faith={gen_row['faithfulness']} "
            f"total_s={lat.get('total_s')} vec={lat.get('vector_search_s')} "
            f"rerank={lat.get('rerank_s')} ttft={lat.get('llm_ttft_s')} "
            f"llm={lat.get('llm_total_s')}",
            flush=True,
        )

    for q in llm_targets:
        print(f"[llm {q['id']}] asking...", flush=True)
        res = ask(
            q["question"],
            config=ask_cfg,
            embed_model=embed_model,
            reranker=reranker,
            score_gen_faithfulness=False,
        )
        label = refusal_confusion(bool(q["should_refuse"]), bool(res["refused"]))
        llm_results.append(
            {
                "id": q["id"],
                "type": q["type"],
                "should_refuse": q["should_refuse"],
                "refused": res["refused"],
                "label": label,
                "grounding": res["grounding"],
                "answer_preview": (res.get("answer") or "")[:240],
                "latency_s": res.get("latency_s"),
            }
        )

    n_ood = sum(1 for q in questions if q["type"] == "ood")
    n_in = sum(1 for q in questions if q["type"] == "in_scope")
    ood_g = [refusal_confusion(True, not r["grounding_allow"]) for r in per_query if r["type"] == "ood"]
    in_g = [refusal_confusion(False, not r["grounding_allow"]) for r in per_query if r["type"] == "in_scope"]

    answered = [g for g in generation_rows if not g.get("refused")]
    faith_scores = [g["faithfulness"] for g in answered if g.get("faithfulness") is not None]
    latency_agg = _summarize_latency([g.get("latency_s") or {} for g in generation_rows])

    summary = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "answer_model": args.ollama_model,
        "judge_model": args.judge_model,
        "run_tag": args.run_tag or None,
        "n_questions": len(questions),
        "n_in_scope": n_in,
        "n_ood": n_ood,
        "candidate_k": args.candidate_k,
        "final_k": args.final_k,
        "min_top1_rerank": args.min_top1_rerank,
        "retrieval_aggregate": aggregate_metrics(retrieval_rows),
        "retrieval_note": (
            "Hit@k/MRR depend only on embed+Chroma+rerank; answer LLM does not change them."
        ),
        "grounding_refusal": {
            "in_scope": {
                "n": n_in,
                "true_answer": in_g.count("true_answer"),
                "false_refuse": in_g.count("false_refuse"),
                "accuracy": round(in_g.count("true_answer") / n_in, 4) if n_in else None,
            },
            "ood": {
                "n": n_ood,
                "true_refuse": ood_g.count("true_refuse"),
                "false_answer": ood_g.count("false_answer"),
                "accuracy": round(ood_g.count("true_refuse") / n_ood, 4) if n_ood else None,
            },
        },
        "llm_refusal": llm_results,
        "generation": {
            "n_evaluated": len(generation_rows),
            "n_answered": len(answered),
            "n_refused": len(generation_rows) - len(answered),
            "faithfulness_mean": round(sum(faith_scores) / len(faith_scores), 4)
            if faith_scores
            else None,
            "latency_mean_s": latency_agg,
            "note": (
                "Faithfulness is a generation-stage metric (claims supported by retrieved evidence). "
                "Latency formula: total ≈ vector_search + rerank + grounding + llm_total "
                "(+ faithfulness_judge when enabled)."
            ),
        },
    }

    out_dir = ROOT / "artifacts" / "runs"
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    tag = f"_{args.run_tag}" if args.run_tag else ""
    out_path = out_dir / f"eval_{stamp}{tag}.json"
    payload = {
        "summary": summary,
        "per_query": per_query,
        "generation_rows": generation_rows,
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print("=== RETRIEVAL (in-scope aggregate) ===")
    print(json.dumps(summary["retrieval_aggregate"], indent=2))
    print("=== GROUNDING REFUSAL ===")
    print(json.dumps(summary["grounding_refusal"], indent=2))
    if llm_results:
        print("=== LLM REFUSAL SAMPLE ===")
        print(json.dumps(llm_results, indent=2))
    if generation_rows:
        print("=== GENERATION (latency + faithfulness) ===")
        print(json.dumps(summary["generation"], indent=2))
    print(f"Wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
