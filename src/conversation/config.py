"""Conversation / session settings (sliding window + retention; no summarization)."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class ConversationConfig:
    # Sliding window: max prior messages loaded for rewrite + generate prompts.
    max_history_turns: int = 10
    rewrite_enabled: bool = True
    # Delete messages older than this many hours (default 24h = 1 day). UTC.
    retention_hours: float = 24.0
    # Minimum gap between opportunistic cleanup attempts.
    cleanup_interval_minutes: float = 15.0
    # Advisory lock key for cleanup (arbitrary stable int64).
    cleanup_lock_key: int = 874_221_903
