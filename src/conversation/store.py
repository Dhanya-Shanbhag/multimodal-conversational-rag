"""
PostgreSQL-backed session + message store.

Connection via DATABASE_URL (local Windows Postgres or hosted Neon/Supabase).
Cleanup is opportunistic (safe for Hugging Face Spaces with no cron):
  - On mutating / load paths, maybe_cleanup() runs if due.
  - Uses pg_try_advisory_lock so concurrent requests do not block or stampede.
  - Deletes stale messages (UTC) then empty / expired sessions.
"""
from __future__ import annotations

import json
import os
import uuid
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from src.conversation.config import ConversationConfig

SCHEMA_PATH = Path(__file__).resolve().parent / "schema.sql"


def resolve_database_url(explicit: str | None = None) -> str:
    url = (explicit or os.environ.get("DATABASE_URL") or "").strip()
    if not url:
        raise RuntimeError(
            "DATABASE_URL is not set. Point it at local Postgres, e.g. "
            "postgresql://USER:PASSWORD@localhost:5432/multimodal_rag "
            "or a hosted free-tier URL for Hugging Face Spaces."
        )
    return url


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


@dataclass
class MessageRow:
    id: int
    session_id: str
    role: str
    content: str
    created_at: datetime
    classification: str | None = None
    retrieval_query: str | None = None
    refused: bool | None = None
    meta: dict[str, Any] | None = None


class ConversationStore:
    def __init__(
        self,
        database_url: str | None = None,
        *,
        config: ConversationConfig | None = None,
    ) -> None:
        self.database_url = resolve_database_url(database_url)
        self.config = config or ConversationConfig()
        self._pool = None  # lazy

    def _connect(self):
        try:
            import psycopg
            from psycopg.rows import dict_row
        except ImportError as e:
            raise RuntimeError(
                "psycopg is required for conversation persistence. "
                "Install with: pip install 'psycopg[binary]'"
            ) from e
        conn = psycopg.connect(self.database_url, row_factory=dict_row)
        return conn

    def apply_schema(self) -> None:
        sql = SCHEMA_PATH.read_text(encoding="utf-8")
        with self._connect() as conn:
            conn.execute(sql)
            conn.commit()

    def ping(self) -> bool:
        with self._connect() as conn:
            row = conn.execute("SELECT 1 AS ok").fetchone()
            return bool(row and row.get("ok") == 1)

    # ----- sessions -----

    def create_session(self, session_id: str | None = None, title: str | None = None) -> str:
        sid = session_id or str(uuid.uuid4())
        # Validate UUID shape early
        uuid.UUID(sid)
        now = utcnow()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO sessions (id, created_at, updated_at, title)
                VALUES (%s, %s, %s, %s)
                ON CONFLICT (id) DO NOTHING
                """,
                (sid, now, now, title),
            )
            conn.commit()
        self.maybe_cleanup()
        return sid

    def session_exists(self, session_id: str) -> bool:
        uuid.UUID(session_id)
        with self._connect() as conn:
            row = conn.execute(
                "SELECT 1 AS ok FROM sessions WHERE id = %s",
                (session_id,),
            ).fetchone()
            return bool(row)

    def touch_session(self, session_id: str) -> None:
        with self._connect() as conn:
            conn.execute(
                "UPDATE sessions SET updated_at = %s WHERE id = %s",
                (utcnow(), session_id),
            )
            conn.commit()

    def ensure_session(self, session_id: str | None) -> str:
        """Resume if id exists; otherwise create (new or first-seen id)."""
        if session_id:
            sid = session_id.strip()
            uuid.UUID(sid)
            if self.session_exists(sid):
                return sid
            return self.create_session(sid)
        return self.create_session()

    # ----- messages -----

    def add_message(
        self,
        session_id: str,
        role: str,
        content: str,
        *,
        classification: str | None = None,
        retrieval_query: str | None = None,
        refused: bool | None = None,
        meta: dict[str, Any] | None = None,
    ) -> int:
        if role not in ("user", "assistant", "system"):
            raise ValueError(f"invalid role: {role}")
        now = utcnow()
        meta_json = json.dumps(meta) if meta is not None else None
        with self._connect() as conn:
            row = conn.execute(
                """
                INSERT INTO messages (
                    session_id, role, content, created_at,
                    classification, retrieval_query, refused, meta
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s::jsonb)
                RETURNING id
                """,
                (
                    session_id,
                    role,
                    content,
                    now,
                    classification,
                    retrieval_query,
                    refused,
                    meta_json,
                ),
            ).fetchone()
            conn.execute(
                "UPDATE sessions SET updated_at = %s WHERE id = %s",
                (now, session_id),
            )
            conn.commit()
            msg_id = int(row["id"])
        self.maybe_cleanup()
        return msg_id

    def get_recent_messages(
        self,
        session_id: str,
        *,
        limit: int | None = None,
    ) -> list[MessageRow]:
        """Return oldest→newest within the sliding window (last `limit` rows)."""
        self.maybe_cleanup()
        lim = limit if limit is not None else self.config.max_history_turns
        lim = max(1, int(lim))
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM (
                    SELECT id, session_id, role, content, created_at,
                           classification, retrieval_query, refused, meta
                    FROM messages
                    WHERE session_id = %s
                    ORDER BY created_at DESC, id DESC
                    LIMIT %s
                ) recent
                ORDER BY created_at ASC, id ASC
                """,
                (session_id, lim),
            ).fetchall()
        return [self._row_to_message(r) for r in rows]

    @staticmethod
    def _row_to_message(r: dict[str, Any]) -> MessageRow:
        meta = r.get("meta")
        if isinstance(meta, str):
            try:
                meta = json.loads(meta)
            except json.JSONDecodeError:
                meta = {"raw": meta}
        return MessageRow(
            id=int(r["id"]),
            session_id=str(r["session_id"]),
            role=r["role"],
            content=r["content"],
            created_at=r["created_at"],
            classification=r.get("classification"),
            retrieval_query=r.get("retrieval_query"),
            refused=r.get("refused"),
            meta=meta if isinstance(meta, dict) else None,
        )

    # ----- cleanup -----

    def maybe_cleanup(self, *, force: bool = False) -> dict[str, Any] | None:
        """
        Opportunistic retention cleanup (Spaces-friendly).

        Returns cleanup stats dict if a cleanup ran, else None.
        Never raises into the request path for lock contention; DB errors propagate
        only when force=True (tests / admin script).
        """
        try:
            return self._cleanup_inner(force=force)
        except Exception:
            if force:
                raise
            # Do not interrupt active chat requests if cleanup fails transiently.
            return None

    def _cleanup_inner(self, *, force: bool) -> dict[str, Any] | None:
        cfg = self.config
        retention = timedelta(hours=float(cfg.retention_hours))
        interval = timedelta(minutes=float(cfg.cleanup_interval_minutes))
        now = utcnow()
        cutoff = now - retention

        with self._connect() as conn:
            # Non-blocking advisory lock — another request may be cleaning.
            locked = conn.execute(
                "SELECT pg_try_advisory_lock(%s) AS ok",
                (int(cfg.cleanup_lock_key),),
            ).fetchone()
            if not locked or not locked.get("ok"):
                return None

            try:
                meta = conn.execute(
                    "SELECT last_cleanup_at FROM conversation_meta WHERE id = 1"
                ).fetchone()
                last = meta["last_cleanup_at"] if meta else None
                if last is not None and last.tzinfo is None:
                    last = last.replace(tzinfo=timezone.utc)
                if not force and last is not None and (now - last) < interval:
                    return None

                deleted_msgs = conn.execute(
                    """
                    DELETE FROM messages
                    WHERE created_at < %s
                    RETURNING id
                    """,
                    (cutoff,),
                ).fetchall()

                # Drop sessions past retention only (by updated_at).
                # Important: never delete "empty" sessions solely because they have
                # no messages yet — create_session() leaves an empty row until the
                # first user message; wiping those caused FK failures in tests/UI.
                deleted_sessions = conn.execute(
                    """
                    DELETE FROM sessions
                    WHERE updated_at < %s
                    RETURNING id
                    """,
                    (cutoff,),
                ).fetchall()

                conn.execute(
                    """
                    INSERT INTO conversation_meta (id, last_cleanup_at)
                    VALUES (1, %s)
                    ON CONFLICT (id) DO UPDATE SET last_cleanup_at = EXCLUDED.last_cleanup_at
                    """,
                    (now,),
                )
                conn.commit()
                return {
                    "ran_at_utc": now.isoformat(),
                    "cutoff_utc": cutoff.isoformat(),
                    "deleted_messages": len(deleted_msgs),
                    "deleted_sessions": len(deleted_sessions),
                }
            finally:
                conn.execute(
                    "SELECT pg_advisory_unlock(%s)",
                    (int(cfg.cleanup_lock_key),),
                )
                conn.commit()
