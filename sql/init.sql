CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS documents (
    id           bigserial PRIMARY KEY,
    doc_code     text        NOT NULL,
    edition      int         NOT NULL,
    title        text        NOT NULL,
    department   text        NOT NULL,
    source_path  text        NOT NULL,
    source_format text       NOT NULL,
    sha256       char(64)    NOT NULL UNIQUE,
    pages        int,
    chars        int,
    valid_from   date        NOT NULL,
    valid_to     date,
    is_current   boolean     NOT NULL DEFAULT true,
    ingested_at  timestamptz NOT NULL DEFAULT now(),
    UNIQUE (doc_code, edition)
);

CREATE TABLE IF NOT EXISTS chunks (
    id           bigserial PRIMARY KEY,
    document_id  bigint  NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    ord          int     NOT NULL,
    section_no   text    NOT NULL,
    heading      text    NOT NULL,
    body         text    NOT NULL,
    tokens_est   int     NOT NULL,
    embedding    vector(1024),
    tsv          tsvector GENERATED ALWAYS AS (
                   setweight(to_tsvector('russian', heading), 'A') ||
                   setweight(to_tsvector('russian', body), 'B')) STORED
);

CREATE INDEX IF NOT EXISTS chunks_embedding_hnsw
    ON chunks USING hnsw (embedding vector_cosine_ops) WITH (m = 16, ef_construction = 64);
CREATE INDEX IF NOT EXISTS chunks_tsv_gin ON chunks USING gin (tsv);
CREATE INDEX IF NOT EXISTS chunks_document ON chunks (document_id);
CREATE INDEX IF NOT EXISTS documents_current ON documents (is_current, department);

CREATE TABLE IF NOT EXISTS ingest_log (
    id          bigserial PRIMARY KEY,
    run_at      timestamptz NOT NULL DEFAULT now(),
    source_path text NOT NULL,
    status      text NOT NULL,
    message     text
);
