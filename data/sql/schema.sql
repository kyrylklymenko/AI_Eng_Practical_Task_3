-- Enable pgvector for static content embeddings
CREATE EXTENSION IF NOT EXISTS vector;

-- DROP tables if they exist (for dev purposes)
DROP TABLE IF EXISTS doc_chunks CASCADE;
DROP TABLE IF EXISTS spaces CASCADE;
DROP TABLE IF EXISTS working_hours CASCADE;
DROP TABLE IF EXISTS availability CASCADE;
DROP TABLE IF EXISTS reservations CASCADE;
DROP TABLE IF EXISTS approval_requests CASCADE;
DROP TABLE IF EXISTS approval_threads CASCADE;

-- ============ STATIC DATA (retrieved via similarity search) ============

CREATE TABLE doc_chunks (
    id SERIAL PRIMARY KEY,
    source TEXT NOT NULL,              -- which file this chunk came from
    content TEXT NOT NULL,
    embedding VECTOR(1536),            -- matches text-embedding-3-small
    metadata JSONB NOT NULL DEFAULT '{}'
);

-- Build this index AFTER you've loaded chunks in, not before (ivfflat needs
-- data present to build good clusters). Fine to skip entirely at this scale.
-- CREATE INDEX ON doc_chunks USING ivfflat (embedding vector_cosine_ops) WITH (lists = 100);

-- ============ DYNAMIC DATA (queried directly, no embeddings) ============

CREATE TABLE spaces (
    id SERIAL PRIMARY KEY,
    name TEXT NOT NULL UNIQUE,
    capacity INTEGER NOT NULL,
    hourly_rate NUMERIC(10, 2) NOT NULL
);

CREATE TABLE working_hours (
    day_of_week TEXT PRIMARY KEY,      -- 'Monday', 'Tuesday', ...
    open_time TIME NOT NULL,
    close_time TIME NOT NULL
);

CREATE TABLE availability (
    id SERIAL PRIMARY KEY,
    space_id INTEGER NOT NULL REFERENCES spaces(id),
    date DATE NOT NULL,
    start_time TIME NOT NULL,
    end_time TIME NOT NULL,
    is_available BOOLEAN NOT NULL DEFAULT TRUE,
    CHECK (end_time > start_time),
    UNIQUE (space_id, date, start_time, end_time)
);

CREATE TABLE reservations (
    id SERIAL PRIMARY KEY,
    space_id INTEGER NOT NULL REFERENCES spaces(id),
    customer_name TEXT NOT NULL,
    customer_contact TEXT NOT NULL,
    car_number TEXT NOT NULL,
    date DATE NOT NULL,
    start_time TIME NOT NULL,
    end_time TIME NOT NULL,
    party_size INTEGER NOT NULL CHECK (party_size > 0),
    approval_status TEXT NOT NULL DEFAULT 'PENDING'
        CHECK (approval_status IN ('PENDING', 'APPROVED', 'REFUSED')),
    created_at TIMESTAMP NOT NULL DEFAULT NOW(),
    CHECK (end_time > start_time)
);

CREATE TABLE approval_requests (
    id SERIAL PRIMARY KEY,
    reservation_id INTEGER NOT NULL UNIQUE REFERENCES reservations(id),
    status TEXT NOT NULL DEFAULT 'PENDING'
        CHECK (status IN ('PENDING', 'APPROVED', 'REFUSED')),
    decision_note TEXT,
    decided_at TIMESTAMP,
    decided_by TEXT
);

-- Join between an approval request and the LangGraph conversation thread that
-- is paused waiting for the administrator decision on it.
CREATE TABLE approval_threads (
    approval_request_id INTEGER PRIMARY KEY REFERENCES approval_requests(id) ON DELETE CASCADE,
    thread_id TEXT NOT NULL,
    created_at TIMESTAMP NOT NULL DEFAULT NOW()
);
