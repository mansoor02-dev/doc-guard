# Design note

## Ingestion and chunking

Uploads become queued jobs in PostgreSQL; the default Compose stack starts one
worker, and that worker parses, chunks, embeds, and indexes jobs. PDF
extraction uses layout mode; Markdown and TXT are decoded as UTF-8.
Scanned-image OCR is not supported. The worker uses local
`BAAI/bge-small-en-v1.5` embeddings and stores normalized 384-dimensional
vectors.

Pages are split independently with a 1,000-character target and 200-character
overlap. Keeping chunks within a page makes citations straightforward; overlap
preserves nearby context at the cost of repeating text and embedding/storage
work. Character-based boundaries do not guarantee semantic boundaries. The
worker replaces changed content under the same filename transactionally; it
does not preserve prior versions.

## Retrieval and answer generation

Keyword search uses PostgreSQL English full-text search; vector search uses
pgvector cosine distance. Hybrid search fuses their ranks with reciprocal rank
fusion. Vector results below `VECTOR_MIN_SIMILARITY` (default `0.35`) are
filtered before fusion. The API currently defaults to hybrid, while the
synthetic-corpus evaluation selects vector retrieval using its
citation-correctness-first rule. Do not treat the default threshold or the
evaluation winner as a calibrated production relevance boundary.

The selected Gemini or OpenRouter provider receives retrieved evidence only.
Answers are checked for valid JSON and citations to retrieved passages;
conflicts require citations from distinct documents. With no evidence, the
service abstains without an LLM call.

## Deferred scope and limits

The MVP deliberately cuts scanned-image OCR, document-specific search filters,
user/tenant isolation, and historical document versions. The queue is a
PostgreSQL table in the default Compose stack with one worker, and uploaded
bytes are stored in each job row. The API lists all documents without
pagination. These choices keep the MVP small but are not a production scaling
strategy.

Jobs are not globally serialized with respect to completion order. Re-uploading
a filename creates another job and replaces the indexed content when processed;
if jobs overlap, including if the worker count is expanded, an older queued
version can finish after a newer version. The present Compose configuration
does not add worker replicas, so callers should rely on the document version
and status endpoints rather than treating queue order as a completion guarantee.

## At 100,000 documents

There is no measured capacity claim for 100,000 documents in this repository.
The effect depends on document sizes, resulting chunk count, hardware, and query
load. At that scale, the global chunk indexes and their HNSW/GIN maintenance,
the unpaginated document listing, and a single worker processing full job
payloads are likely pressure points. Measure ingestion throughput, query plans,
index size, memory, and retrieval quality against a representative corpus
before setting capacity targets. Likely follow-up work includes pagination,
ingestion batching or more workers, and database/index tuning; no numerical
capacity or latency is asserted here.
