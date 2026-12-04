"""
Context-aware query understanding for Conversational RAG.

One LLM call over a sliding window of recent turns → classification + retrieval_query.
The original user utterance is never replaced for display; only retrieval_query
is used for vector search / rerank.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any, Callable

from src.conversation.store import MessageRow
from src.generate.answer import AskConfig, _chat_timed

CLASS_FOLLOW_UP = "follow_up"
CLASS_STANDALONE = "standalone"
CLASS_TOPIC_CHANGE = "topic_change"
VALID_CLASSES = frozenset({CLASS_FOLLOW_UP, CLASS_STANDALONE, CLASS_TOPIC_CHANGE})

UNDERSTAND_SYSTEM = """You rewrite user questions for a document retrieval system over shareholder PDFs (Duolingo, Capgemini).
Return ONLY a JSON object with keys:
  "classification": one of "follow_up", "standalone", "topic_change"
  "retrieval_query": a self-contained search question with entities, metrics, and time periods filled in
  "rationale": brief reason (one short sentence)

Rules:
- follow_up: refers to prior turn(s) (pronouns, "that", "and revenue", "same quarter", etc.) → expand fully.
- standalone: understandable alone → retrieval_query can match the user text (light cleanup OK).
- topic_change: new subject/company/metric unrelated to prior focus → do NOT graft old entities; use the new topic.
- retrieval_query must be a single clear question suitable for embedding search.
- Do not invent facts or numbers; only resolve references using conversation history.
- Never answer the question; only classify and rewrite for retrieval.
"""


@dataclass
class QueryUnderstanding:
    classification: str
    retrieval_query: str
    original_question: str
    rationale: str | None = None
    raw_llm: str | None = None
    used_llm: bool = False
    fallback_reason: str | None = None


def format_history_for_prompt(history: list[MessageRow] | list[dict[str, Any]], *, max_chars: int = 4000) -> str:
    lines: list[str] = []
    for turn in history:
        if isinstance(turn, MessageRow):
            role, content = turn.role, turn.content
        else:
            role, content = turn.get("role", "user"), turn.get("content", "")
        if role not in ("user", "assistant"):
            continue
        piece = f"{role.upper()}: {(content or '').strip()}"
        lines.append(piece)
    text = "\n".join(lines).strip()
    if len(text) > max_chars:
        text = text[-max_chars:]
    return text or "(no prior turns)"


def _extract_json_object(raw: str) -> dict[str, Any] | None:
    raw = (raw or "").strip()
    if not raw:
        return None
    try:
        obj = json.loads(raw)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass
    m = re.search(r"\{[\s\S]*\}", raw)
    if not m:
        return None
    try:
        obj = json.loads(m.group(0))
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        return None


def _normalize_classification(value: Any) -> str:
    s = str(value or "").strip().lower().replace("-", "_").replace(" ", "_")
    aliases = {
        "followup": CLASS_FOLLOW_UP,
        "follow_up": CLASS_FOLLOW_UP,
        "topicchange": CLASS_TOPIC_CHANGE,
        "topic_change": CLASS_TOPIC_CHANGE,
        "new_topic": CLASS_TOPIC_CHANGE,
        "standalone": CLASS_STANDALONE,
        "independent": CLASS_STANDALONE,
    }
    return aliases.get(s, s if s in VALID_CLASSES else CLASS_STANDALONE)


def understand_query(
    question: str,
    history: list[MessageRow] | list[dict[str, Any]],
    *,
    config: AskConfig,
    rewrite_enabled: bool = True,
    chat_fn: Callable[..., dict[str, Any]] | None = None,
) -> QueryUnderstanding:
    """
    Produce classification + retrieval_query.

    On LLM failure or empty history with rewrite off: safe fallback to original question.
    """
    q = (question or "").strip()
    if not q:
        return QueryUnderstanding(
            classification=CLASS_STANDALONE,
            retrieval_query="",
            original_question="",
            fallback_reason="empty_question",
        )

    # No history → nothing to rewrite
    if not history:
        return QueryUnderstanding(
            classification=CLASS_STANDALONE,
            retrieval_query=q,
            original_question=q,
            used_llm=False,
            fallback_reason="no_history",
        )

    if not rewrite_enabled:
        return QueryUnderstanding(
            classification=CLASS_STANDALONE,
            retrieval_query=q,
            original_question=q,
            used_llm=False,
            fallback_reason="rewrite_disabled",
        )

    hist_block = format_history_for_prompt(history)
    user_prompt = (
        f"Conversation history (oldest → newest):\n{hist_block}\n\n"
        f"Latest user message:\n{q}\n\n"
        "Respond with JSON only."
    )

    fn = chat_fn or _chat_timed
    try:
        timed = fn(
            user_prompt,
            config=config,
            system=UNDERSTAND_SYSTEM,
            temperature=0.0,
        )
        raw = (timed.get("content") or "").strip()
    except Exception as e:  # noqa: BLE001 — degrade safely for retrieval
        return QueryUnderstanding(
            classification=CLASS_STANDALONE,
            retrieval_query=q,
            original_question=q,
            used_llm=False,
            fallback_reason=f"llm_error:{type(e).__name__}",
        )

    parsed = _extract_json_object(raw)
    if not parsed:
        return QueryUnderstanding(
            classification=CLASS_STANDALONE,
            retrieval_query=q,
            original_question=q,
            raw_llm=raw,
            used_llm=True,
            fallback_reason="unparseable_json",
        )

    classification = _normalize_classification(parsed.get("classification"))
    retrieval_query = str(parsed.get("retrieval_query") or "").strip() or q
    rationale = str(parsed.get("rationale") or "").strip() or None

    return QueryUnderstanding(
        classification=classification,
        retrieval_query=retrieval_query,
        original_question=q,
        rationale=rationale,
        raw_llm=raw,
        used_llm=True,
    )
