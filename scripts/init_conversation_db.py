"""
Apply conversational RAG schema to PostgreSQL.

Usage (PowerShell):
  $env:DATABASE_URL = "postgresql://USER:PASSWORD@localhost:5432/multimodal_rag"
  .\\.venv\\Scripts\\python.exe scripts\\init_conversation_db.py

Creates tables: sessions, messages, conversation_meta.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.conversation.config import ConversationConfig
from src.conversation.store import ConversationStore, resolve_database_url


def main() -> int:
    parser = argparse.ArgumentParser(description="Init conversation Postgres schema")
    parser.add_argument(
        "--database-url",
        default=None,
        help="Override DATABASE_URL for this run",
    )
    parser.add_argument(
        "--ping-only",
        action="store_true",
        help="Only test connectivity; do not apply schema",
    )
    args = parser.parse_args()

    url = resolve_database_url(args.database_url)
    # Redact password in log
    safe = url
    if "@" in url and "://" in url:
        scheme, rest = url.split("://", 1)
        if "@" in rest and ":" in rest.split("@", 1)[0]:
            userinfo, hostpart = rest.split("@", 1)
            user = userinfo.split(":", 1)[0]
            safe = f"{scheme}://{user}:***@{hostpart}"

    print(f"Connecting to {safe} …", flush=True)
    store = ConversationStore(url, config=ConversationConfig())
    if args.ping_only:
        ok = store.ping()
        print("ping:", "ok" if ok else "FAILED")
        return 0 if ok else 1

    store.apply_schema()
    print("Schema applied (sessions, messages, conversation_meta).", flush=True)
    print("ping:", "ok" if store.ping() else "FAILED", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
