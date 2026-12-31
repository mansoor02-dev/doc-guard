# DocGuard Technical Status Report

## Scope

This report compares the complete repository against `project_doc/Mansoor_Abid_Intern_Project.docx`. It is based on source, configuration, tests, corpus, and question labels.

The currently running `eval/run_eval.py` process was not used to assess progress. `eval/results.json` and `docs/evaluation_report.md` were excluded from the evaluation of remaining work.

## Executive Summary

DocGuard has implemented a substantial MVP. The repository contains a FastAPI API, PostgreSQL/pgvector ingestion and search, background workers with leases and retries, three retrieval methods, server-sent ingestion progress, Gemini and OpenRouter providers, citation and refusal validation, a Streamlit UI, synthetic evaluation tooling, and tests that do not call a real LLM.

The remaining core project work is principally verification and consistency: the live evaluation is not yet treated as a completed deliverable here, the documented chunking constants differ from implementation constants, and the report/deployment/demo evidence should be finalized. Stretch work such as reranking and GitHub Actions CI is not present, but is not required before the core is complete.

## Specification Coverage

| Project requirement | Status | Evidence and assessment |
| --- | --- | --- |
| PDF, Markdown, and TXT ingestion | Implemented | `app/api/documents.py`, `app/ingestion/pipeline.py` |
| Asynchronous upload with job ID | Implemented | Upload returns HTTP 202 and a UUID job ID |
| Server-Sent Events progress | Implemented | `/jobs/{job_id}/events` streams stages and terminal errors |
| Duplicate prevention and re-upload replacement | Implemented | Same-name unchanged content is deduplicated; changed content increments the version and replaces chunks |
| Document deletion removes searchable content | Implemented | Chunk rows are deleted by document cascade; running and queued jobs for the filename are failed |
| Keyword, vector, and hybrid retrieval | Implemented | PostgreSQL full-text search, pgvector cosine search, and reciprocal-rank fusion |
| Citation metadata and code validation | Implemented | Answers can return only passage IDs present in the retrieved evidence; API returns document, version, page, and passage text |
| Refusal when evidence is absent | Implemented | Answering abstains before provider creation or an LLM call |
| Conflict detection and dual-document citations | Partially implemented | The provider may mark conflict, and code requires citations from at least two documents; it does not independently determine that the passages describe the same group or semantically conflict |
| Prompt-injection resistance | Implemented at application level | A protected system prompt and evidence JSON are used, and document text is explicitly treated as untrusted data |
| 8-10 document evaluation corpus | Implemented with expansion | 17 Markdown corpus documents are present, exceeding the minimum/suggested 8-10 scope |
| At least 30 labelled questions | Implemented | `eval/questions.jsonl` contains 34 questions across direct, multi-document, conflict, prompt-injection, table, and unanswerable categories |
| One-command, multi-method evaluation | Implemented | `eval/run_eval.py` runs all three methods and writes metrics and report output |
| Required evaluation metrics | Implemented in runner | Hit@5, citation correctness, correct refusal rate, p50/p95 latency, and tokens per question |
| Method comparison and selection | Implemented | A deterministic order is used: citation correctness, refusal rate, Hit@5, then p95 latency |
| Five-case failure analysis | Mechanism present; live report excluded | The report builder extracts five winner-method cases, but the actual live outcome is not assessed here |
| Docker Compose startup | Implemented | PostgreSQL, API, worker, and Streamlit services are defined |
| Tests without a real LLM | Implemented | Five focused test modules mock providers, database behavior, retrieval, and ingestion |
| README setup and behavior notes | Implemented | `README.md` documents setup, architecture, limits, and trade-offs |
| Design note | Implemented | `docs/design_note.md` covers chunking, retrieval, deferred scope, and 100,000-document pressures |
| `.env.example` and secret hygiene | Implemented | Environment template is present and `.env` is ignored |
| Live demo | UI is ready; demo evidence is not present | The Streamlit UI supports upload, progress, delete, provider selection, questions, refusals, conflicts, and citations |
| GitHub Actions evaluation gate | Not implemented | No workflow files are present |
| Reranker stretch goal | Not implemented | No reranker is present; it remains optional stretch work |

## Completed Implementation

### Ingestion

- Upload validation supports PDF, Markdown, and TXT files and a 10 MB limit.
- Supported text is queued in PostgreSQL before the background worker processes it.
- PDF parsing uses layout extraction; Markdown and TXT use strict UTF-8 decoding.
- The worker uses an embedding model loaded once, stage updates, lease renewal, lease ownership checks, lease expiry recovery, and three retry attempts.
- Content is parsed, chunked, embedded, and transactionally replaced for changed versions.
- Re-upload of identical content under the same filename is skipped.
- Identical content under a different filename is rejected at upload to prevent duplicate corpus content.
- Deleted documents are removed with cascading chunk deletion, while active jobs for the document name are failed.

### Retrieval and Answering

- PostgreSQL English full-text search supports keyword retrieval.
- pgvector stores normalized 384-dimensional vectors and uses cosine distance for vector retrieval.
- Hybrid retrieval applies reciprocal rank fusion to the keyword and vector result lists.
- Vector results in hybrid and vector modes are filtered by `VECTOR_MIN_SIMILARITY`.
- Providers receive only a system prompt and JSON-encoded retrieved evidence.
- The answer validator rejects malformed JSON, unknown citation IDs, duplicate citations, inconsistent abstentions, citations absent from retrieved passages, and conflicts not supported by at least two documents.
- Missing evidence abstains without provider construction or an LLM call.
- Rate-limit, timeout, malformed-response, and provider connection failures are mapped to typed application errors and HTTP 503/504/502 responses.

### Evaluation

- The corpus covers current and superseded policy variants, contradictions, multi-document questions, unanswerable questions, and prompt-injection text.
- The question set contains 34 records, including at least four marked conflict cases.
- The evaluation runner indexes the corpus without real provider calls until the answer phase, measures each retrieval method, and writes results incrementally.
- Tests cover the evaluation question count, conflict labels, metric selection, provider behavior, retrieval behavior, ingestion, API validation, and deletion.

## Remaining and Verification Work

### Core consistency item: chunk size documentation

The implementation defaults to a `512`-character chunk size and `100`-character overlap in `app/ingestion/pipeline.py`.

`README.md`, `docs/design_note.md`, and the runtime behavior described in them state a `1000`-character target and `200`-character overlap.

The code and documentation must be reconciled. Until that is decided, a reader cannot reliably infer the production chunking behavior from all repository documentation.

### Live evaluation deliverable

The evaluation runner and question/corpus scaffolding are complete, but no live-score conclusion is made in this report because the evaluation process was still running and its report and result files were excluded.

Before final sign-off, the final run should confirm:

1. All 34 questions are evaluated for keyword, vector, and hybrid retrieval.
2. The report contains a real method comparison and a non-synthetic winner.
3. The five-case section contains representative failures or a clear statement that fewer than five failures occurred.
4. Provider, model, latency, token, and error data match the completed run.
5. The chosen winner is still defensible under the stated selection rule.

### Conflict validation can be stronger

The current conflict check proves that a result marked as conflict cites at least two documents. It does not independently verify:

- that both passages answer the same question;
- that they refer to the same population or policy scope; or
- whether the conflict is substantive or a legitimate exception.

The provider prompt expresses this rule, but semantic conflict correctness remains model-dependent. This is a central answer-correctness risk and should be treated as an evaluation and prompt-quality concern.

### Evaluation metric precision

The current Hit@5 metric is an intersection between retrieved documents and expected documents, while citation correctness requires an exact expected-citation-document set for answerable questions and abstention for unanswerable questions.

This is clearly differentiated and useful, but the final report should explicitly define that Hit@5 is at least one expected document. The builder currently fills the five-case section with additional passing records if fewer than five actual failures exist; the report should avoid presenting a passed hard case as a failure analysis unless fewer than five failures are available and this is disclosed.

### Lease and versioning edge cases

The implementation includes strong job ownership checks, but re-uploading the same filename creates independent jobs and there is no global completion ordering. If overlapping jobs are processed by multiple workers or an old job finishes late, an older version can replace a newer version.

The Compose stack currently starts one worker, so this is not active in the default deployment. It becomes relevant if worker replicas or concurrent recovery are introduced.

The README and design note describe this limitation; a production implementation would need filename-ordered or revision-based job serialization.

### Scope explicitly deferred

The repository does not implement document-specific search filters, user/tenant isolation, retained historical versions, paginated document listing, OCR for scanned PDFs, or multi-worker ingestion. These were not required as core MVP behavior and are disclosed in the README/design note.

Deletion of a document also does not retain historical versions; this matches the stated MVP cut.

### Stretch items

- Add reranking only after implementing a baseline, because it requires a measured latency and answer-quality comparison.
- Add GitHub Actions only after the evaluation is stable and has a controlled API-key/provider setup.
- Add a scripted 15-minute demo and a concise demo checklist if one is required as review evidence.

## Test and Validation Assessment

The test suite is focused and appropriately avoids live LLM calls. It covers the major boundaries: upload validation, duplicate handling, version replacement, lease deletion ownership, retrieval modes and thresholds, citation/abstention/conflict validation, provider error mapping, and evaluation labels/report selection.

No test run was performed as part of this status analysis. The live evaluation was intentionally not started or interrupted, and no source or evaluation files were changed.

## Principal Risks

1. **Evaluation is not yet complete from a verified-report perspective.** The final measured scores, winner, and five failure cases are unavailable to this analysis.
2. **Semantic conflict detection is partly LLM-dependent.** Code prevents some malformed conflict outputs but cannot independently prove a real conflict.
3. **Chunking documentation is inconsistent with code.** This affects reproducibility, benchmark interpretation, and page-passage design.
4. **Global search and no tenant isolation** make the current service unsuitable for tenant-separated production use.
5. **Version completion ordering is not guaranteed** under concurrent workers or overlapping recoveries.
6. **No production evidence of measured scale** exists at 100,000 documents; the design note correctly marks capacity claims as deferred.

## Final Readiness Assessment

**Core implementation:** substantially complete.

**Current missing or unresolved items:**

- reconcile the chunk-size constants and documentation;
- complete and verify the active evaluation run, including five meaningful failure cases;
- strengthen independent conflict semantics or document their model-dependent limitation;
- clarify the exact Hit@5 definition in the final report;
- provide explicit live-demo evidence;
- optionally add CI and reranking as stretch deliverables.

No source changes or fixes were made during this analysis.
