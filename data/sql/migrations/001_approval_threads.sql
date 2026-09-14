-- Additive migration for databases created before LangGraph orchestration.
-- Safe to run repeatedly; it never touches existing reservation data.
CREATE TABLE IF NOT EXISTS approval_threads (
    approval_request_id INTEGER PRIMARY KEY REFERENCES approval_requests(id) ON DELETE CASCADE,
    thread_id TEXT NOT NULL,
    created_at TIMESTAMP NOT NULL DEFAULT NOW()
);
