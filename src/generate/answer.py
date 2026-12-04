"""
Grounded answer generation with citations (pdf / page / figure_id).
Includes stage latency (vector / rerank / LLM TTFT+total) and optional faithfulness.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from sentence_transformers import CrossEncoder, SentenceTransformer

from src.generate.faithfulness import score_faithfulness
from src.generate.grounding import GroundingConfig, GroundingDecision, assess_evidence
from src.generate.ollama_client import DEFAULT_HOST, DEFAULT_MODEL, ollama_chat_timed
from src.generate.openai_client import (
    DEFAULT_OPENAI_COMPAT_BASE_URL,
    DEFAULT_OPENAI_COMPAT_MODEL,
    openai_compatible_chat_timed,
)
from src.index.embed_index import IndexConfig
from src.retrieve.rerank import RetrieveRerankConfig, retrieve_then_rerank

# Providers: local Ollama (default) | OpenAI-compatible cloud (Groq / HF Inference / etc.)
PROVIDER_OLLAMA = "ollama"
PROVIDER_OPENAI_COMPAT = "openai_compatible"

REFUSAL_TEXT = (
    "I don't have enough evidence in the indexed shareholder documents to answer "
    "that confidently. Please ask about content covered in the uploaded PDFs."
)

SYSTEM_PROMPT = """You are a careful assistant answering questions ONLY from the provided evidence snippets.
Rules:
- Use only facts present in the evidence. Do not use outside knowledge.
- If conversation history is provided, use it only to interpret the user's intent and keep continuity.
  Never treat prior chat turns as a source of financial facts; retrieved evidence is authoritative.
- Scan EVERY snippet carefully, including metrics tables and OCR text.
- If ANY snippet contains a number or fact that answers the question, you MUST state that fact. Do not refuse.
- Table / metrics reading (critical):
  - Before selecting a value, trace BOTH the exact row label AND the column header
    (including time period such as Q1 2026 / Q1 2025, and units such as
    "in thousands", "in millions", "$M", or "%").
  - Match the question to that row label + column/period + unit combination.
  - If multiple numbers appear in the same block, NEVER substitute an adjacent
    metric or line item (e.g. do not return Net Income when asked for Total Bookings,
    or Revenue when asked for Free Cash Flow).
- Examples of must-answer cases:
  - Question asks for revenue and evidence shows "$292.0M" or "Revenues ... 291,967" → answer with that figure.
  - Question asks for total bookings and evidence shows "$308.5M" → answer $308.5M.
  - Question asks for free cash flow and evidence shows "$147.8M" or "147,786" → answer that figure.
- Formatting differences ($, commas, thousands vs millions, OCR typos) still count as the same fact.
- Reply with exactly the single token INSUFFICIENT_EVIDENCE (and nothing else) ONLY if:
  (a) the evidence is about a different company/topic than the question, OR
  (b) after scanning all snippets, the asked fact is truly absent.
- Never invent values. Never refuse when the answer is present in different wording/format.
- Keep answers concise (1-3 sentences).
- When you answer (not refuse), end with a Citations section listing used tags like [E1], [E2].
- Prefer numbers and names exactly as written in the evidence.
"""

RETRY_SYSTEM_PROMPT = """You extract answers from evidence. The evidence IS relevant.
Find the value that answers the question and report it briefly with citations [E#].
Do NOT say INSUFFICIENT_EVIDENCE. Do NOT invent values.
Table / metrics reading (critical):
- Trace BOTH the exact row label AND the column header (time period + units such as
  "in thousands" / "in millions") before choosing a number.
- If multiple numbers appear in the same block, NEVER substitute an adjacent metric
  or line item (e.g. Net Income vs Total Bookings vs Revenue vs Free Cash Flow).
Pick only the value whose row label and column/period match the question.
"""

_REFUSAL_TOKEN = "INSUFFICIENTEVIDENCE"


def _normalize_refusal_text(raw: str) -> str:
    return (
        raw.upper()
        .replace(" ", "")
        .replace("_", "")
        .replace("-", "")
        .replace(".", "")
        .replace(":", "")
        .replace(",", "")
        .strip()
    )


def _looks_like_insufficient_refusal(raw: str) -> bool:
    """True if the model is declaring insufficient evidence (token-only or leading essay)."""
    normalized = _normalize_refusal_text(raw)
    if not normalized:
        return False
    if normalized == _REFUSAL_TOKEN:
        return True
    # "INSUFFICIENT_EVIDENCE. The evidence does not..." style hedges
    if normalized.startswith(_REFUSAL_TOKEN):
        return True
    return False


@dataclass
class AskConfig:
    retrieve: RetrieveRerankConfig = field(default_factory=RetrieveRerankConfig)
    grounding: GroundingConfig = field(default_factory=GroundingConfig)
    # Default stays local Ollama so existing scripts / eval keep working unchanged.
    llm_provider: str = PROVIDER_OLLAMA
    ollama_model: str = DEFAULT_MODEL
    ollama_host: str = DEFAULT_HOST
    # OpenAI-compatible cloud (Groq, Hugging Face Inference, etc.)
    openai_model: str = DEFAULT_OPENAI_COMPAT_MODEL
    openai_api_key: str | None = None  # falls back to GROQ_API_KEY / OPENAI_API_KEY
    openai_base_url: str | None = None  # falls back to OPENAI_BASE_URL / Groq default
    # Keep judge fixed across A/B so we compare answer models fairly (local Ollama).
    judge_model: str = DEFAULT_MODEL
    temperature: float = 0.1
    stream_llm: bool = True
    # If evidence is strong but the LLM still emits exact INSUFFICIENT_EVIDENCE, retry once.
    retry_on_false_refuse: bool = True
    retry_min_top1_rerank: float = 2.0


def answer_model_name(config: AskConfig) -> str:
    if config.llm_provider == PROVIDER_OPENAI_COMPAT:
        return config.openai_model
    return config.ollama_model


def _chat_timed(
    prompt: str,
    *,
    config: AskConfig,
    system: str | None,
    temperature: float,
) -> dict[str, Any]:
    provider = (config.llm_provider or PROVIDER_OLLAMA).strip().lower()
    if provider == PROVIDER_OPENAI_COMPAT:
        return openai_compatible_chat_timed(
            prompt,
            model=config.openai_model,
            system=system,
            temperature=temperature,
            api_key=config.openai_api_key,
            base_url=config.openai_base_url or DEFAULT_OPENAI_COMPAT_BASE_URL,
            stream=config.stream_llm,
        )
    if provider != PROVIDER_OLLAMA:
        raise ValueError(
            f"Unknown llm_provider={config.llm_provider!r}. "
            f"Use {PROVIDER_OLLAMA!r} or {PROVIDER_OPENAI_COMPAT!r}."
        )
    return ollama_chat_timed(
        prompt,
        model=config.ollama_model,
        host=config.ollama_host,
        system=system,
        temperature=temperature,
        stream=config.stream_llm,
    )


def _format_evidence(hits: list[dict[str, Any]]) -> tuple[str, list[dict[str, Any]]]:
    blocks: list[str] = []
    cites: list[dict[str, Any]] = []
    for i, hit in enumerate(hits, 1):
        md = hit.get("metadata") or {}
        tag = f"E{i}"
        fig = md.get("figure_id") or ""
        cite = {
            "tag": tag,
            "chunk_id": hit.get("chunk_id"),
            "pdf_name": md.get("pdf_name"),
            "page": md.get("page"),
            "type": md.get("type"),
            "figure_id": fig or None,
            "rerank_score": hit.get("rerank_score"),
            "vector_distance": hit.get("vector_distance", hit.get("distance")),
        }
        cites.append(cite)
        header = (
            f"[{tag}] pdf={md.get('pdf_name')} | page={md.get('page')} "
            f"| type={md.get('type')}"
            + (f" | figure_id={fig}" if fig else "")
        )
        blocks.append(header + "\n" + (hit.get("text") or "").strip())
    return "\n\n".join(blocks), cites


def _format_chat_history_block(
    chat_history: list[dict[str, Any]] | None,
    *,
    max_turns: int = 10,
) -> str:
    if not chat_history:
        return ""
    lines: list[str] = []
    for turn in chat_history[-max_turns:]:
        role = str(turn.get("role") or "user").upper()
        content = (turn.get("content") or "").strip()
        if not content:
            continue
        lines.append(f"{role}: {content}")
    if not lines:
        return ""
    return (
        "Conversation history (for intent/continuity only — NOT a source of facts):\n"
        + "\n".join(lines)
        + "\n\n"
    )


def build_user_prompt(
    question: str,
    evidence_block: str,
    *,
    chat_history: list[dict[str, Any]] | None = None,
) -> str:
    hist = _format_chat_history_block(chat_history)
    return (
        f"{hist}"
        f"Question:\n{question}\n\n"
        f"Evidence snippets:\n{evidence_block}\n\n"
        "Answer using only the evidence. End with a Citations list of [E#] tags used."
    )


def ask(
    question: str,
    *,
    config: AskConfig | None = None,
    embed_model: SentenceTransformer | None = None,
    reranker: CrossEncoder | None = None,
    score_gen_faithfulness: bool = False,
    retrieval_query: str | None = None,
    chat_history: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """
    Single-turn grounded ask (backward compatible).

    Conversational hooks (optional):
      retrieval_query — used only for retrieve/rerank/grounding (defaults to question)
      chat_history — prior turns for generation continuity; never used as fact source
    """
    config = config or AskConfig()
    started = datetime.now(timezone.utc)
    t_all0 = time.perf_counter()
    search_query = (retrieval_query or question or "").strip() or question

    rr = retrieve_then_rerank(
        search_query,
        config=config.retrieve,
        embed_model=embed_model,
        reranker=reranker,
    )
    rr_latency = rr.get("latency_s") or {
        "vector_search": None,
        "rerank": None,
        "retrieve_rerank_total": None,
    }

    t_g0 = time.perf_counter()
    final_hits = rr.get("final") or []
    decision: GroundingDecision = assess_evidence(final_hits, config=config.grounding)
    evidence_block, citations = _format_evidence(final_hits)
    t_grounding_s = time.perf_counter() - t_g0

    latency: dict[str, Any] = {
        "vector_search_s": rr_latency.get("vector_search"),
        "rerank_s": rr_latency.get("rerank"),
        "grounding_s": round(t_grounding_s, 4),
        "llm_ttft_s": None,
        "llm_decode_s": None,
        "llm_total_s": None,
        "faithfulness_judge_s": None,
        "total_s": None,
        "formula": "total ≈ vector_search + rerank + grounding + llm_total (+ judge if enabled)",
    }

    result: dict[str, Any] = {
        "question": question,
        "retrieval_query": search_query,
        "created_at_utc": started.isoformat(),
        "grounding": decision.to_dict(),
        "citations": citations,
        "evidence_block": evidence_block,
        "final_context": [
            {
                "chunk_id": h.get("chunk_id"),
                "rerank_score": h.get("rerank_score"),
                "metadata": h.get("metadata"),
                "text": h.get("text"),
            }
            for h in final_hits
        ],
        "retrieve": {
            "candidate_k": rr.get("candidate_k"),
            "final_k": rr.get("final_k"),
            "embed_model": rr.get("embed_model"),
            "rerank_model": rr.get("rerank_model"),
            "search_query": search_query,
        },
        "llm_provider": config.llm_provider,
        "llm_model": answer_model_name(config),
        "ollama_model": config.ollama_model,  # kept for backward-compatible run JSON
        "judge_model": config.judge_model,
        "latency_s": latency,
        "faithfulness": None,
    }

    if not decision.allow:
        result["refused"] = True
        result["answer"] = REFUSAL_TEXT
        result["raw_llm"] = None
        latency["total_s"] = round(time.perf_counter() - t_all0, 4)
        return result

    prompt = build_user_prompt(question, evidence_block, chat_history=chat_history)
    timed = _chat_timed(
        prompt,
        config=config,
        system=SYSTEM_PROMPT,
        temperature=config.temperature,
    )
    raw = timed["content"]
    llm_calls = 1
    ttft_vals = [timed.get("ttft_s")]
    llm_totals = [timed.get("llm_total_s")]

    top1 = decision.top1_rerank
    retried = False
    first_raw = raw
    if (
        _looks_like_insufficient_refusal(raw)
        and config.retry_on_false_refuse
        and top1 is not None
        and float(top1) >= config.retry_min_top1_rerank
    ):
        retried = True
        retry_prompt = (
            f"Question:\n{question}\n\n"
            f"Evidence snippets (relevant — extract the answer):\n{evidence_block}\n\n"
            "Return the answer value from the evidence with Citations [E#]."
        )
        timed2 = _chat_timed(
            retry_prompt,
            config=config,
            system=RETRY_SYSTEM_PROMPT,
            temperature=0.0,
        )
        raw = timed2["content"]
        llm_calls = 2
        ttft_vals.append(timed2.get("ttft_s"))
        llm_totals.append(timed2.get("llm_total_s"))
        result["false_refuse_retry"] = {
            "attempted": True,
            "first_raw": first_raw,
            "top1_rerank": top1,
        }

    # Aggregate LLM latency across attempts
    llm_total_sum = sum(float(x) for x in llm_totals if x is not None)
    latency["llm_total_s"] = round(llm_total_sum, 4) if llm_totals else None
    latency["llm_ttft_s"] = next((x for x in ttft_vals if x is not None), None)
    latency["llm_calls"] = llm_calls
    if timed.get("ttft_s") is not None and timed.get("llm_total_s") is not None:
        latency["llm_decode_s"] = round(
            float(timed["llm_total_s"]) - float(timed["ttft_s"] or 0), 4
        )

    # Still refusing after optional retry → hard refuse for the user.
    if _looks_like_insufficient_refusal(raw):
        result["refused"] = True
        result["answer"] = REFUSAL_TEXT
        result["raw_llm"] = raw
        result["grounding"]["reason"] = (
            "llm_insufficient_evidence_after_retry"
            if retried
            else "llm_insufficient_evidence"
        )
        if retried:
            result["false_refuse_retry"]["recovered"] = False
        latency["total_s"] = round(time.perf_counter() - t_all0, 4)
        return result

    result["refused"] = False
    result["answer"] = raw
    result["raw_llm"] = raw
    if retried:
        result["false_refuse_retry"]["recovered"] = True

    if score_gen_faithfulness:
        faith = score_faithfulness(
            evidence=evidence_block,
            answer=raw,
            model=config.judge_model,
            host=config.ollama_host,
        )
        result["faithfulness"] = faith
        jl = (faith or {}).get("judge_latency_s") or {}
        latency["faithfulness_judge_s"] = jl.get("llm_total_s")

    latency["total_s"] = round(time.perf_counter() - t_all0, 4)
    return result


def default_ask_config(project_root: Path) -> AskConfig:
    return AskConfig(
        retrieve=RetrieveRerankConfig(
            index=IndexConfig(
                chroma_dir=project_root / "artifacts" / "chroma" / "v1",
            )
        )
    )
