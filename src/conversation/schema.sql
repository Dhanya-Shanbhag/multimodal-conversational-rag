-- Conversational RAG persistence (UTC timestamps throughout).
-- Applied by scripts/init_conversation_db.py

CREATE TABLE IF NOT EXISTS sessions (
    id              UUID PRIMARY KEY,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT (NOW() AT TIME ZONE 'UTC'),
    updated_at      TIMESTAMPTZ NOT NULL DEFAULT (NOW() AT TIME ZONE 'UTC'),
    title           TEXT
);

CREATE TABLE IF NOT EXISTS messages (
    id              BIGSERIAL PRIMARY KEY,
    session_id      UUID NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    role            TEXT NOT NULL CHECK (role IN ('user', 'assistant', 'system')),
    content         TEXT NOT NULL,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT (NOW() AT TIME ZONE 'UTC'),
    -- Assistant / turn diagnostics (nullable for plain user rows)
    classification  TEXT,
    retrieval_query TEXT,
    refused         BOOLEAN,
    meta            JSONB
);

CREATE INDEX IF NOT EXISTS idx_messages_session_created
    ON messages (session_id, created_at);

CREATE INDEX IF NOT EXISTS idx_messages_created_at
    ON messages (created_at);

CREATE INDEX IF NOT EXISTS idx_sessions_updated_at
    ON sessions (updated_at);

-- Singleton row for opportunistic cleanup coordination (HF Spaces has no cron).
CREATE TABLE IF NOT EXISTS conversation_meta (
    id              SMALLINT PRIMARY KEY CHECK (id = 1),
    last_cleanup_at TIMESTAMPTZ
);

INSERT INTO conversation_meta (id, last_cleanup_at)
VALUES (1, NULL)
ON CONFLICT (id) DO NOTHING;
