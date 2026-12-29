CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE jobs(
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    status TEXT DEFAULT 'queued' NOT NULL,
    attempts INT DEFAULT 0 NOT NULL,
    created_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP, 
    locked_at TIMESTAMPTZ,
    lease_token UUID,
    file_name TEXT NOT NULL,
    content BYTEA NOT NULL,
    stage TEXT DEFAULT 'queued',
    error TEXT
);

ALTER TABLE jobs ADD COLUMN IF NOT EXISTS lease_token UUID;

CREATE TABLE documents(
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(), 
    name TEXT UNIQUE NOT NULL, 
    version INT, 
    content_hash TEXT
);

CREATE TABLE chunks(
    id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    document_id UUID NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    version INT NOT NULL,
    chunk_index INT NOT NULL,
    page INT,
    text TEXT NOT NULL,
    embedding vector(384) NOT NULL,
    UNIQUE(document_id, chunk_index),
    tsv tsvector GENERATED ALWAYS AS (to_tsvector('english', text)) STORED
);

CREATE INDEX ON chunks USING GIN (tsv);
CREATE INDEX IF NOT EXISTS chunks_embedding_hnsw_idx
    ON chunks USING hnsw (embedding vector_cosine_ops);