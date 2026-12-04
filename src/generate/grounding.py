"""
Evidence gating before calling the answer LLM.

Uses rerank scores from the frozen retrieve→rerank stage.
If evidence is weak, we refuse without calling the LLM (cheap + safer).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any


# ms-marco MiniLM logits: strong in-scope hits were ~5–7 in our probe;
# unrelated pairs are typically near/below 0. Start conservative.
DEFAULT_MIN_TOP1_RERANK = 1.0
DEFAULT_MIN_TOP3_AVG_RERANK = 0.0


@dataclass
class GroundingConfig:
    min_top1_rerank: float = DEFAULT_MIN_TOP1_RERANK
    min_top3_avg_rerank: float = DEFAULT_MIN_TOP3_AVG_RERANK
    require_nonempty: bool = True


@dataclass
class GroundingDecision:
    allow: bool
    reason: str
    top1_rerank: float | None
    top3_avg_rerank: float | None
    n_evidence: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "allow": self.allow,
            "reason": self.reason,
            "top1_rerank": self.top1_rerank,
            "top3_avg_rerank": self.top3_avg_rerank,
            "n_evidence": self.n_evidence,
        }


def assess_evidence(
    final_hits: list[dict[str, Any]],
    *,
    config: GroundingConfig | None = None,
) -> GroundingDecision:
    config = config or GroundingConfig()
    n = len(final_hits)
    if config.require_nonempty and n == 0:
        return GroundingDecision(
            allow=False,
            reason="no_retrieved_evidence",
            top1_rerank=None,
            top3_avg_rerank=None,
            n_evidence=0,
        )

    scores = [float(h.get("rerank_score", 0.0)) for h in final_hits]
    top1 = scores[0]
    top3_avg = sum(scores[:3]) / max(1, min(3, len(scores)))

    if top1 < config.min_top1_rerank:
        return GroundingDecision(
            allow=False,
            reason=f"top1_rerank_below_threshold ({top1:.3f} < {config.min_top1_rerank})",
            top1_rerank=top1,
            top3_avg_rerank=top3_avg,
            n_evidence=n,
        )
    if top3_avg < config.min_top3_avg_rerank:
        return GroundingDecision(
            allow=False,
            reason=f"top3_avg_rerank_below_threshold ({top3_avg:.3f} < {config.min_top3_avg_rerank})",
            top1_rerank=top1,
            top3_avg_rerank=top3_avg,
            n_evidence=n,
        )

    return GroundingDecision(
        allow=True,
        reason="evidence_ok",
        top1_rerank=top1,
        top3_avg_rerank=top3_avg,
        n_evidence=n,
    )
