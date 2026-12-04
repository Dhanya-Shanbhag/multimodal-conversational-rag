"""
Conversational RAG orchestrator: session → history → understand → ask → persist.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from sentence_transformers import CrossEncoder, SentenceTransformer

from src.conversation.config import ConversationConfig
from src.conversation.store import ConversationStore, MessageRow
from src.conversation.understand import QueryUnderstanding, understand_query
from src.generate.answer import AskConfig, ask


@dataclass
class ConversationalTurnResult:
    session_id: str
    original_question: str
    understanding: QueryUnderstanding
    ask_result: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        u = self.understanding
        return {
            "session_id": self.session_id,
            "original_question": self.original_question,
            "understanding": {
                "classification": u.classification,
                "retrieval_query": u.retrieval_query,
                "rationale": u.rationale,
                "used_llm": u.used_llm,
                "fallback_reason": u.fallback_reason,
            },
            "ask": self.ask_result,
        }


def _history_as_dicts(rows: list[MessageRow]) -> list[dict[str, str]]:
    return [{"role": m.role, "content": m.content} for m in rows]


class ConversationalOrchestrator:
    def __init__(
        self,
        store: ConversationStore,
        *,
        ask_config: AskConfig,
        conversation_config: ConversationConfig | None = None,
        embed_model: SentenceTransformer | None = None,
        reranker: CrossEncoder | None = None,
    ) -> None:
        self.store = store
        self.ask_config = ask_config
        self.conversation_config = conversation_config or ConversationConfig()
        self.embed_model = embed_model
        self.reranker = reranker

    def run_turn(
        self,
        question: str,
        *,
        session_id: str | None = None,
        persist_user: bool = True,
        understanding: QueryUnderstanding | None = None,
    ) -> ConversationalTurnResult:
        """
        persist_user=False: use when retrying the same turn after a provider failure
        (user row already written). Pass understanding to reuse the rewrite.
        """
        sid = self.store.ensure_session(session_id)
        history = self.store.get_recent_messages(
            sid,
            limit=self.conversation_config.max_history_turns,
        )
        # If user row already persisted, exclude the trailing duplicate for rewrite context.
        history_for_rewrite = history
        if not persist_user and history and history[-1].role == "user" and history[-1].content == question:
            history_for_rewrite = history[:-1]

        if understanding is None:
            understanding = understand_query(
                question,
                history_for_rewrite,
                config=self.ask_config,
                rewrite_enabled=self.conversation_config.rewrite_enabled,
            )

        if persist_user:
            # Persist user turn first (survives refresh even if generation fails mid-way).
            self.store.add_message(sid, "user", question)

        ask_result = ask(
            question,
            config=self.ask_config,
            embed_model=self.embed_model,
            reranker=self.reranker,
            score_gen_faithfulness=False,
            retrieval_query=understanding.retrieval_query,
            chat_history=_history_as_dicts(history_for_rewrite),
        )

        answer_text = ask_result.get("answer") or ""
        self.store.add_message(
            sid,
            "assistant",
            answer_text,
            classification=understanding.classification,
            retrieval_query=understanding.retrieval_query,
            refused=bool(ask_result.get("refused")),
            meta={
                "grounding": ask_result.get("grounding"),
                "latency_s": ask_result.get("latency_s"),
                "llm_provider": ask_result.get("llm_provider"),
                "llm_model": ask_result.get("llm_model"),
                "understanding": {
                    "used_llm": understanding.used_llm,
                    "fallback_reason": understanding.fallback_reason,
                    "rationale": understanding.rationale,
                },
            },
        )

        ask_result = {
            **ask_result,
            "session_id": sid,
            "understanding": {
                "classification": understanding.classification,
                "retrieval_query": understanding.retrieval_query,
                "rationale": understanding.rationale,
                "used_llm": understanding.used_llm,
                "fallback_reason": understanding.fallback_reason,
            },
        }

        return ConversationalTurnResult(
            session_id=sid,
            original_question=question,
            understanding=understanding,
            ask_result=ask_result,
        )
