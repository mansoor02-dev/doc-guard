# DocGuard design note

## Ingestion and chunking

Uploads are stored as queued jobs and processed by a separate worker. The worker
extracts PDF text in layout mode and decodes Markdown/text as UTF-8. Layout-mode
PDF extraction and unchanged Markdown retain text-based tables; scanned images
are not OCR'd. Each page is split independently with a 1,000-character chunk
target and 200-character overlap, preserving its 1-based page number. BGE
small-en-v1.5 produces normalized 384-dimensional vectors.

The worker hashes the original bytes. Re-uploading the same name and content
keeps the existing chunks; changed content increments the document version and
replaces its chunks in one transaction. Old versions are not kept. A crash
before commit leaves the prior version searchable.

## Retrieval

Keyword search uses PostgreSQL English full-text search, vector search uses
pgvector cosine distance, and hybrid search combines their ranks using
reciprocal-rank fusion. This keeps ranking logic explicit and avoids a
ready-made RAG chain.

## At 100,000 documents

The HNSW vector index and GIN text index avoid full-table scans for the two
search methods. For larger ingestion volume, batch embedding and inserts,
partitioning, query-plan monitoring, and a durable external queue would be
needed. The current single worker and full-document BYTEA job payload are
intentionally simple and should be load-tested before scaling.
