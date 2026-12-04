"""
Local LLM-as-judge faithfulness (generation-stage metric).

Faithfulness / groundedness: are claims in the answer supported by the
retrieved evidence? This evaluates generation given context — not retrieval Hit@k.
"""
from __future__ import annotations

import json
import re
from typing import Any

from src.generate.ollama_client import DEFAULT_HOST, DEFAULT_MODEL, ollama_chat_timed

JUDGE_SYSTEM = """You are a strict faithfulness judge for a RAG system.
You must decide whether the ANSWER's factual claims are supported by the EVIDENCE.
Ignore style, citations formatting, and whether the answer is complete.
Unsupported claims include invented numbers, wrong entities, or facts not in evidence.
"""

JUDGE_USER_TEMPLATE = """EVIDENCE:
{evidence}

ANSWER:
{answer}

Task:
1) List atomic factual claims in the ANSWER (skip citation tags like [E1] and boilerplate).
2) For each claim, mark supported=true if the EVIDENCE explicitly supports it; else false.
3) Return ONLY valid JSON with this schema:
{{
  "claims": [{{"claim": "...", "supported": true}}],
  "unsupported_claims": ["..."],
  "faithfulness": 0.0
}}
faithfulness must be supported_claims / max(total_claims, 1), a float in [0,1].
If the answer has no factual claims, set claims=[] and faithfulness=1.0.
"""


def _extract_json(text: str) -> dict[str, Any]:
    text = text.strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    # fenced or noisy output
    m = re.search(r"\{[\s\S]*\}", text)
    if not m:
        raise ValueError(f"Judge did not return JSON: {text[:300]}")
    return json.loads(m.group(0))


def score_faithfulness(
    *,
    evidence: str,
    answer: str,
    model: str = DEFAULT_MODEL,
    host: str = DEFAULT_HOST,
    temperature: float = 0.0,
) -> dict[str, Any]:
    prompt = JUDGE_USER_TEMPLATE.format(evidence=evidence.strip(), answer=answer.strip())
    timed = ollama_chat_timed(
        prompt,
        model=model,
        host=host,
        system=JUDGE_SYSTEM,
        temperature=temperature,
        stream=True,
    )
    raw = timed["content"]
    try:
        parsed = _extract_json(raw)
    except Exception as e:  # noqa: BLE001
        return {
            "faithfulness": None,
            "claims": [],
            "unsupported_claims": [],
            "error": str(e),
            "raw_judge": raw,
            "judge_latency_s": {
                "ttft_s": timed.get("ttft_s"),
                "llm_total_s": timed.get("llm_total_s"),
            },
        }

    claims = parsed.get("claims") or []
    unsupported = parsed.get("unsupported_claims")
    if unsupported is None:
        unsupported = [
            c.get("claim")
            for c in claims
            if isinstance(c, dict) and not c.get("supported", False)
        ]

    # Prefer recomputing from claims when possible (more reliable than model float).
    if claims:
        supported_n = sum(
            1 for c in claims if isinstance(c, dict) and bool(c.get("supported"))
        )
        faithfulness = supported_n / len(claims)
    else:
        try:
            faithfulness = float(parsed.get("faithfulness", 1.0))
        except (TypeError, ValueError):
            faithfulness = 1.0

    faithfulness = max(0.0, min(1.0, float(faithfulness)))
    return {
        "faithfulness": round(faithfulness, 4),
        "n_claims": len(claims),
        "n_supported": int(round(faithfulness * max(len(claims), 1))) if claims else 0,
        "claims": claims,
        "unsupported_claims": unsupported,
        "raw_judge": raw,
        "judge_latency_s": {
            "ttft_s": timed.get("ttft_s"),
            "llm_total_s": timed.get("llm_total_s"),
        },
    }
