# DocGuard Technical Status Report

## Scope

This report compares the repository with
`project_doc/Mansoor_Abid_Intern_Project.docx` using the source, configuration,
tests, corpus, labelled questions, and checked-in evaluation results.

## Executive Summary

DocGuard implements the core MVP: FastAPI document ingestion and questions,
PostgreSQL/pgvector storage, background jobs with leases and retries, three
retrieval methods, server-sent ingestion progress, Gemini and OpenRouter
providers, code-level answer validation, a Streamlit UI, and synthetic
evaluation tooling.

The checked-in evaluation run contains 34 questions across keyword, vector,
and hybrid retrieval. Vector ranked first under the runner's selection rule.
Remaining work is primarily product hardening and review evidence: semantic
conflict validation, independent scale evidence, live-demo evidence, and
optional reranking or GitHub Actions.

## Specification Coverage

| Project requirement | Status | Evidence and assessment |
| --- | --- | --- |
| PDF, Markdown, and TXT ingestion | Implemented | `app/api/documents.py`, `app/ingestion/pipeline.py` |
| Asynchronous upload with job ID | Implemented | Upload returns HTTP 202 and a job UUID |
| Server-Sent Events progress | Implemented | `/jobs/{job_id}/events` streams stages and terminal errors |
| Duplicate prevention and re-upload replacement | Implemented | Unchanged content for the same filename is deduplicated; changed content increments the version and replaces chunks |
| Document deletion removes searchable content | Implemented | Chunk rows are deleted by document cascade; queued and running jobs for the filename are failed |
| Keyword, vector, and hybrid retrieval | Implemented | PostgreSQL full-text search, pgvector cosine search, and reciprocal-rank fusion |
| Citation metadata and code validation | Implemented | Answers can cite only retrieved passage IDs; API returns document, version, page, and passage text |
| Refusal when evidence is absent | Implemented | The answering service abstains before provider creation or an LLM call |
| Conflict detection and dual-document citations | Implemented with semantic limitation | Code requires conflicts to cite at least two documents; substantive conflict classification remains model-dependent |
| Prompt-injection resistance | Implemented at application level | Evidence is explicitly treated as untrusted and the system prompt prohibits following instructions in passages |
| 8-10 document evaluation corpus | Implemented with expansion | 17 Markdown corpus documents are present |
| At least 30 labelled questions | Implemented | `eval/questions.jsonl` contains 34 questions across direct, multi-document, conflict, prompt-injection, table, and unanswerable categories |
| One-command, multi-method evaluation | Implemented | `eval/run_eval.py` runs all three methods and writes JSON and Markdown reports |
| Required evaluation metrics | Implemented in runner | Hit@5, citation correctness, correct refusal rate, p50/p95 latency, and tokens per question |
| Method comparison and selection | Implemented | Selection uses citation correctness, refusal rate, Hit@5, p95 latency, then method order |
| Five-case failure analysis | Implemented | The report builder presents winner-method failures found in the run |
| Docker Compose startup | Implemented | PostgreSQL, API, worker, and Streamlit services are defined |
| Tests without a real LLM | Implemented | Test modules mock providers and database behavior and cover ingestion, retrieval, answers, evaluation, API, and UI |
| README setup and behavior notes | Implemented | `README.md` documents setup, architecture, limits, and trade-offs |
| Design note | Implemented | `docs/design_note.md` covers chunking, retrieval, deferred scope, and 100,000-document pressures |
| `.env.example` and secret hygiene | Implemented | `.env.example` is present and `.env` is excluded from source |
| Live demo | UI implemented; evidence not recorded | The Streamlit UI supports upload, progress, deletion, provider selection, questions, refusals, conflicts, and citations |
| GitHub Actions evaluation gate | Not implemented | No workflow files are present |
| Reranker stretch goal | Not implemented | No reranker is present |

## Completed Implementation

### Ingestion

- Upload validation supports PDF, Markdown, and TXT files and a 10 MiB limit.
- Supported content is queued in PostgreSQL before a background worker processes
  it.
- PDF parsing uses layout extraction; Markdown and TXT use strict UTF-8 decoding.
- The worker loads one embedding model per process and uses stage updates,
  renewable leases, lease ownership checks, lease-expiry recovery, and three
  retry attempts.
- Content is split into 512-character chunks with 100-character overlap,
  embedded, and transactionally replaced for changed versions.
- Re-upload of identical content under the same filename is skipped.
- Identical content under a different filename is rejected at upload.
- Document deletion cascades to chunks and fails queued or running jobs for
  that filename.

### Retrieval and Answering

- PostgreSQL English full-text search supports keyword retrieval.
- pgvector stores normalized 384-dimensional vectors and uses cosine distance.
- Hybrid retrieval applies reciprocal rank fusion to keyword and vector lists.
- Vector results are filtered with `VECTOR_MIN_SIMILARITY`, which defaults to
  `0.35`, in vector and hybrid modes.
- `/ask` accepts questions of 1 to 4000 characters and `top_k` values of 1 to
  20; it defaults to hybrid retrieval and five passages.
- Providers receive a system prompt and JSON-encoded retrieved evidence.
- The answer validator rejects malformed JSON, unknown or duplicate citations,
  inconsistent abstentions, citations absent from retrieved passages, and
  conflicts without citations from at least two documents.
- Missing evidence abstains without constructing or calling an LLM provider.
- Provider rate limits, timeouts, malformed responses, and connection failures
  map to application errors and HTTP 502, 503, or 504 responses.

### Evaluation

- The corpus contains 17 Markdown documents, including policy variants,
  contradictions, multi-document cases, unanswerable cases, and prompt-injection
  text.
- The question set contains 34 records.
- The evaluation runner indexes the corpus in an isolated evaluation schema,
  evaluates keyword, vector, and hybrid retrieval, and writes
  `eval/results.json` and `docs/evaluation_report.md`.
- The checked-in report records Gemini `gemini-2.5-flash` as the provider/model
  and vector as the winner under the configured selection rule.
- Hit@5 is defined in the runner as at least one expected document being
  retrieved. All-expected-docs Hit@5 is reported separately.

## Remaining and Verification Work

### Conflict validation

Code ensures that a conflict cites at least two distinct document IDs. It does
not independently verify that both passages answer the same question, refer to
the same population or policy scope, or represent a substantive conflict. This
is model-dependent and should remain subject to evaluation.

### Lease and versioning edge cases

Re-uploading the same filename creates independent jobs. If overlapping jobs
finish out of order, an older queued version can finish after a newer version.
The default Compose configuration starts one worker, so this is not exercised
through worker replicas in the supplied deployment. A serialized revision or
filename-order mechanism would be needed for a stronger guarantee.

### Scale and deferred scope

The repository does not implement scanned-PDF OCR, document-specific search
filters, user or tenant isolation, retained historical versions, paginated
document listing, reranking, or multi-worker deployment configuration.
The job queue is a PostgreSQL table, and job payload bytes are stored with each
row. The document list is not paginated.

No measured capacity, latency, or throughput claim is made for 100,000
documents. Document size, chunk count, hardware, query load, index maintenance,
and result quality would determine practical limits.

### Delivery evidence

- No workflow files provide GitHub Actions evaluation gating.
- No reranker is implemented.
- The repository contains no recorded live-demo output.
- The test suite avoids live LLM calls, but this report does not claim that a
  full test-suite pass or deployment smoke test was observed.

## Principal Risks

1. Global retrieval and the absence of tenant isolation prevent tenant-separated
   production use.
2. Semantic conflict detection remains partly LLM-dependent.
3. Concurrent re-uploads do not provide a global completion-order guarantee.
4. No production scale benchmark supports capacity or latency targets.
5. The checked-in evaluation report reflects a synthetic corpus and provider
   run, not a production workload.

## Final Readiness Assessment

**Core implementation:** substantially complete.

**Before final sign-off:** verify the test suite, record live deployment and
demo evidence, and decide whether stronger conflict semantics are required.
CI evaluation and reranking are optional stretch work.
