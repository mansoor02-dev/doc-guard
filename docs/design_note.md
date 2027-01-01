# Design note

## Ingestion and chunking

Uploads become queued jobs in PostgreSQL; the default Compose stack starts one
worker, which claims jobs from the queue and parses, chunks, embeds, and indexes
them. Claims use renewable five-minute leases, and jobs are retried up to three
attempts before failing. The worker can claim jobs with database locking, but
the default Compose stack does not configure or benchmark multiple workers.
PDF extraction uses layout mode; Markdown and TXT are decoded as UTF-8.
Scanned-image OCR is not supported. The worker uses local
`BAAI/bge-small-en-v1.5` embeddings and stores normalized 384-dimensional
vectors.

Only `.pdf`, `.md`, and `.txt` files are accepted, with a 10 MiB upload limit.
Pages are split independently with a 512-character chunk size and
100-character overlap. Keeping chunks within a page makes citations
straightforward; overlap preserves nearby context at the cost of repeating text
and embedding/storage work. Character-based boundaries do not guarantee
semantic boundaries. Re-uploading unchanged content under the same filename is
a duplicate. The worker replaces changed content under the same filename
transactionally and increments its version; it does not preserve prior versions.

## Retrieval and answer generation

Keyword search uses PostgreSQL English full-text search; vector search uses
pgvector cosine distance. Hybrid search fuses their ranks with reciprocal rank
fusion. Vector results below `VECTOR_MIN_SIMILARITY` (default `0.35`) are
filtered before fusion. The API defaults to hybrid, with five passages
retrieved by default and a configurable limit of up to 20. The checked-in
evaluation report records a historical result, not a current recommendation.
Do not treat the default threshold or historical result as a calibrated
production relevance boundary.

The selected Gemini or OpenRouter provider receives retrieved evidence only.
Answers are checked for valid JSON, unique citations to retrieved passage IDs,
and required answer/citation fields. A reported conflict must cite passages
from at least two distinct documents. An abstention must have no citations and
no conflict. If retrieval returns no passages, the service abstains without an
LLM call; otherwise the model may abstain when the passages do not answer the
question.

The `/ask` request validates questions at 1 to 4000 characters and `top_k` at
1 to 20 passages. Provider selection can override the configured default.
Without retrieved evidence, the answer service does not construct or call an
LLM provider.

### Hybrid retrieval pipeline

Hybrid retrieval keeps the existing keyword and vector searches independent:
keyword ranks use PostgreSQL full-text scores, vector ranks use cosine similarity,
and vector results remain filtered by `VECTOR_MIN_SIMILARITY`. It queries a
candidate pool for both methods, fuses ranks with reciprocal rank fusion (RRF),
and then applies MMR to the fused passages for the requested top-k. MMR uses
query cosine relevance and candidate diversity, controlled by `MMR_LAMBDA`
(default `0.7`). After selection, immediate neighbouring chunks are added for
context. They are returned with their own passage IDs and may be cited; evaluation
hits exclude neighbours and measure only MMR-selected passages.

New settings are `RETRIEVAL_CANDIDATE_POOL` (default `20`),
`MMR_LAMBDA` (default `0.7`), and `CONTEXT_MAX_CHARS` (default `6000`).
Neighbour expansion is bounded by this character budget and is skipped without
chunk metadata. Limitations include fixed chunk boundaries, whole-neighbour
fits only, no neighbour-aware ranking, and no guarantee that expanded context
changes answer quality or that a neighbour exists for every selected passage.

## Deferred scope and limits

The MVP deliberately cuts scanned-image OCR, document-specific search filters,
user/tenant isolation, and historical document versions. The queue is a
PostgreSQL table in the default Compose stack with one worker, and uploaded
bytes are stored in each job row. The API lists all documents without
pagination. The worker uses leases and database locking to claim jobs, but
multiple-worker deployment and throughput are not configured or benchmarked.
These choices keep the MVP small but are not a production scaling strategy.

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
