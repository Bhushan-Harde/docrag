-- Runs automatically the first time the Postgres container starts.
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS chunks (
    id          SERIAL PRIMARY KEY,
    doc_name    TEXT NOT NULL,          -- file name, e.g. exam_rules.pdf
    page        INTEGER NOT NULL,       -- 1-based page number, used in citations
    chunk_index INTEGER NOT NULL,       -- position of the chunk inside the document
    content     TEXT NOT NULL,
    embedding   vector(768) NOT NULL,   -- nomic-embed-text returns 768 numbers
    -- keyword index for Week 2 hybrid search; Postgres keeps it updated itself
    tsv         tsvector GENERATED ALWAYS AS (to_tsvector('english', content)) STORED,
    UNIQUE (doc_name, chunk_index)
);

-- HNSW = approximate nearest-neighbour index, makes vector search fast
CREATE INDEX IF NOT EXISTS chunks_embedding_idx
    ON chunks USING hnsw (embedding vector_cosine_ops);

-- GIN index for full-text (keyword) search
CREATE INDEX IF NOT EXISTS chunks_tsv_idx ON chunks USING gin (tsv);
