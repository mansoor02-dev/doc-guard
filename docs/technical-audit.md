# DocGuard Technical Audit

**Review date:** 2026-12-29

**Scope:** Repository implementation, configuration, SQL schema, tests, evaluation
runner/data, and design/evaluation documentation. This is a static
implementation review; no live provider evaluation or database-backed test run
was performed.

## Executive summary

DocGuard is a synchronous FastAPI service backed by PostgreSQL/pgvector. Uploads
are persisted as database jobs; a separate polling worker parses and chunks
documents, generates local embeddings, and indexes them. Questions use keyword,
vector, or reciprocal-rank-fusion retrieval, followed by one of two remote LLM
providers and structural citation checks.

The implementation has useful foundations: SQL values are parameterized,
document replacement and chunk replacement happen transactionally, citations
are restricted to retrieved passage IDs, and missing retrieved passages cause a
fixed abstention. The main correctness risk is that vector retrieval always
returns its nearest rows, without a relevance floor, so “no matching evidence”
does not reliably mean “no retrieval.” Operational risks include unbounded
upload/job payload retention and worker leases that are not renewed. Version
numbers are maintained, but prior versions are not retained.

### Architecture observed

- **API:** `[app/main.py](../app/main.py)` registers document and answer routes.
  `[app/api/documents.py](../app/api/documents.py)` accepts uploads, lists and
  deletes indexed documents, and polls job state for SSE. `[app/api/answers.py](../app/api/answers.py)`
  validates question parameters and maps provider failures to HTTP responses.
- **Ingestion/worker:** `[app/worker.py](../app/worker.py)` claims queued jobs
  using `FOR UPDATE SKIP LOCKED`, then invokes parser, chunker, and local
  embedder from `[app/ingestion/pipeline.py](../app/ingestion/pipeline.py)`.
- **Storage:** `[sql/schema.sql](../sql/schema.sql)` stores job file bytes,
  unique-name document metadata, current chunks, generated English tsvector
  values, and GIN/HNSW indexes. `[app/db.py](../app/db.py)` owns the shared
  psycopg pool.
- **Retrieval/answering:** `[app/retrieval/search.py](../app/retrieval/search.py)`
  provides PostgreSQL full-text search, pgvector cosine search, and reciprocal
  rank fusion. `[app/answering/service.py](../app/answering/service.py)`
  constructs the prompt and validates the model's JSON and citation IDs.
- **Providers:** `[app/llm/client.py](../app/llm/client.py)` implements both
  provider requests and response parsing in one module, using Python's
  `urllib.request`.
- **Evaluation:** `[eval/run_eval.py](../eval/run_eval.py)` indexes the
  synthetic corpus, calls the real configured provider for each question and
  retrieval method, and writes aggregate metrics and review cases.

## Provider and network audit

The repository-wide search found no `httpx.post`, `httpx.AsyncClient`,
`requests.post`, or provider SDK use in the application. Provider HTTP requests
are made with `urllib.request.urlopen` in `app/llm/client.py`; the two provider
URLs, request payload formats, auth handling, and response parsers are in that
same module. Provider selection and API keys are read from Pydantic settings,
and Docker Compose passes the keys through environment variables.

Model identifiers (`gemini-2.5-flash` and
`perplexity/pplx-decider-flash-v1.3:free`) and provider URLs are constants in
source, not environment settings. The embedding model identifier is also a
source constant in `app/ingestion/pipeline.py`. No provider interface, separate
provider implementations, provider factory, or injected provider dependency
exists: `answering.service` imports and calls `generate` directly.

No literal LLM API credential was found in the tracked source/configuration.
`.env` is ignored and not tracked; its values were not inspected or reproduced.
The Compose development database does, however, use a literal `postgres`
password and publishes the database port without a localhost-only bind.

## Findings

### A-01 — Vector retrieval has no evidence relevance cutoff

- **Severity:** HIGH
- **File path:** `[app/retrieval/search.py](../app/retrieval/search.py)` —
  `_vector_search`, `search`; `[app/answering/service.py](../app/answering/service.py)` —
  `answer_question`
- **Existing implementation:** Vector search orders all chunks by cosine
  distance and returns up to `limit`. Hybrid search fuses those rows with
  keyword results. `answer_question` abstains only when the resulting list is
  empty.
- **Problem:** With any indexed documents, vector search can return unrelated
  nearest neighbors for an unanswerable question. Hybrid mode then has evidence
  to send to the model, despite there being no meaningful match. The existing
  no-evidence test stubs search to return an empty list and does not exercise
  this retrieval behavior.
- **Recommended solution:** Define and calibrate an evidence acceptance policy
  (for example a validated similarity/relevance threshold or a separate
  answerability gate). Preserve abstention when candidates fail that policy;
  do not rely on the prompt alone to infer that arbitrary top-k passages are
  irrelevant.
- **Tests needed:** Vector and hybrid cases where the database contains
  unrelated documents; relevant low-score and irrelevant high-score boundary
  cases; an end-to-end question that must abstain despite nonempty nearest
  neighbors.

### A-02 — Worker claim lease is not renewed during processing

- **Severity:** HIGH
- **File path:** `[app/worker.py](../app/worker.py)` — `claim_job`, `process`,
  `main`
- **Existing implementation:** A running job is eligible for another claim
  after `locked_at` is more than five minutes old. Processing updates `stage`
  but never renews `locked_at`.
- **Problem:** A long parse/model-load/embed/index operation can exceed the
  lease. If another worker is running, it can reclaim and process the same job
  concurrently. This can waste work and make competing changed-content jobs
  commit in an order unrelated to upload order.
- **Recommended solution:** Renew the lease while work is active or use a
  lease duration derived from bounded operation timeouts. Ensure a worker only
  updates/completes a job while it still owns the claim, and make retries
  observable and bounded with backoff.
- **Tests needed:** Two workers with a deliberately slow job; verify it is not
  reclaimed while its lease is renewed, and verify a crashed/stale owner can
  still be recovered without overwriting a newer successful result.

### A-03 — Provider boundary is not isolated or injected

- **Severity:** MEDIUM
- **File path:** `[app/llm/client.py](../app/llm/client.py)` — `generate`,
  `_post_json`, provider response parsers; `[app/answering/service.py](../app/answering/service.py)` —
  direct `generate` import; `[app/config.py](../app/config.py)`
- **Existing implementation:** One `generate` function branches on the
  provider and constructs Gemini and OpenRouter requests, URLs, credentials,
  and response handling. `answer_question` calls this function directly.
  `LLM_PROVIDER` and API keys are environment-configured, but model names and
  URLs are hardcoded.
- **Problem:** Provider-specific transport and business-facing behavior are
  coupled. Adding a provider or changing model configuration touches the
  combined client; business-service tests patch a concrete module function
  rather than supplying a provider boundary. This does not meet the requested
  interface/implementations/factory/dependency-injection expectation.
- **Recommended solution:** Introduce a small generation protocol, one
  implementation per provider, and a factory driven by validated settings.
  Inject the selected interface into the answering service. Put model
  identifiers in configuration if runtime configurability is required.
- **Tests needed:** Provider factory selection and invalid configuration;
  request/response contract tests per provider; answering-service tests using
  a fake interface; confirm provider keys never enter prompts or returned
  errors.

### A-04 — Gemini API key is placed in the request URL

- **Severity:** MEDIUM
- **File path:** `[app/llm/client.py](../app/llm/client.py)` — `generate`
- **Existing implementation:** The Gemini key is URL-encoded as the `key`
  query parameter in the `generateContent` URL.
- **Problem:** Query strings can be recorded by HTTP instrumentation, proxies,
  or diagnostics more readily than authorization headers, increasing the
  chance of credential exposure.
- **Recommended solution:** Use the provider's supported authentication
  header or a provider SDK that keeps credentials out of URLs. Ensure
  exception and request logging redact credentials.
- **Tests needed:** Assert the key is absent from the URL and appears only in
  the expected auth mechanism; cover error handling/logging with a sentinel
  test credential.

### A-05 — Upload size and queued-job payload retention are unbounded

- **Severity:** MEDIUM
- **File path:** `[app/api/documents.py](../app/api/documents.py)` —
  `upload_document`; `[sql/schema.sql](../sql/schema.sql)` — `jobs.content`
- **Existing implementation:** The endpoint reads the entire uploaded file
  into memory. The worker stores the complete bytes in a `BYTEA` job row; no
  cleanup or payload-retention policy is present after job completion.
- **Problem:** A large upload can consume API memory and database storage.
  Completed and failed job rows retain document contents indefinitely,
  including after document deletion.
- **Recommended solution:** Enforce a configured upload limit while reading
  the request; bound parsing resources; establish a terminal-job retention
  policy that removes or securely expires payload bytes and errors. Consider
  storing large payloads outside the jobs table if size warrants it.
- **Tests needed:** Oversized upload rejection before queue insertion; terminal
  job cleanup and retention behavior; verify deleted documents do not leave
  unintended retained content.

### A-06 — Document version counter does not preserve prior versions

- **Severity:** MEDIUM
- **File path:** `[app/worker.py](../app/worker.py)` — `process`;
  `[sql/schema.sql](../sql/schema.sql)` — `documents`, `chunks`
- **Existing implementation:** Changed content increments `documents.version`
  and deletes all existing chunks before inserting chunks for the new version.
  `[docs/design_note.md](design_note.md)` explicitly describes this as current
  behavior.
- **Problem:** The system reports a version number in citations but cannot
  retrieve or cite historical content after replacement. This is current-state
  replacement, not retained document version history.
- **Recommended solution:** If historical version access is required, model
  immutable document versions and associate chunks with a version record. If
  only the latest version is intended, state that contract clearly in the API
  and user-facing documentation and avoid implying that older versions remain
  available.
- **Tests needed:** Replace a document, then verify both old and current
  versions can be retrieved/cited when history is supported; otherwise verify
  the API clearly exposes current-only semantics.

### A-07 — Deleting a document does not cancel queued or running ingestion

- **Severity:** MEDIUM
- **File path:** `[app/api/documents.py](../app/api/documents.py)` —
  `delete_document`; `[app/worker.py](../app/worker.py)` — `process`;
  `[sql/schema.sql](../sql/schema.sql)` — `jobs`
- **Existing implementation:** Deletion removes the document row and cascades
  to chunks. Jobs are not linked to document IDs and are neither cancelled nor
  checked for cancellation before indexing.
- **Problem:** A previously queued or active upload with the same filename
  can finish after deletion and recreate the document. The deletion endpoint
  does not establish a durable “deleted” state against in-flight work.
- **Recommended solution:** Associate jobs with a stable document identity
  and define cancellation/deletion semantics. Before commit, ensure a
  cancelled/deleted target cannot be recreated by stale work.
- **Tests needed:** Delete while a same-name job is queued and while it is
  processing; verify the document remains absent and chunks are not recreated.

### A-08 — Prompt-injection handling relies on model instructions alone

- **Severity:** MEDIUM
- **File path:** `[app/answering/service.py](../app/answering/service.py)` —
  `SYSTEM_PROMPT`, `_user_prompt`, `_validate_answer`; `[eval/corpus/prompt_injection_example.md](../eval/corpus/prompt_injection_example.md)`
- **Existing implementation:** The prompt labels the question and JSON
  evidence as untrusted and instructs the model to ignore embedded
  instructions. The response is structurally validated and citations must
  reference retrieved IDs.
- **Problem:** Prompt wording is not an enforcement boundary. A malicious
  passage or question can still influence generated content; structural
  citation checks prove only that IDs were retrieved, not that cited passages
  support the answer. The injection scenario is included in evaluation data,
  but no test verifies its behavior without making a real provider call.
- **Recommended solution:** Keep the model without tools or access to secrets,
  retain strict output/citation validation, and add adversarial tests for
  unsupported claims and injected directions. Use a deterministic or
  independently evaluated grounding check where the risk requires stronger
  assurance; treat prompt defenses as one layer, not a guarantee.
- **Tests needed:** Mocked injection responses that try to override policy,
  fabricate content, or cite unrelated evidence; a provider-independent
  security regression test for the expected refusal/grounded behavior.

### A-09 — Conflict flag is asserted by the model, not verified

- **Severity:** MEDIUM
- **File path:** `[app/answering/service.py](../app/answering/service.py)` —
  `_validate_answer`; `[eval/run_eval.py](../eval/run_eval.py)` —
  `_evaluate_question`
- **Existing implementation:** Validation rejects `conflict=true` unless the
  citations span at least two documents. It accepts `conflict=false` without
  checking for contradictory evidence. The evaluation set has one explicit
  conflict question.
- **Problem:** The check verifies the shape of a claimed conflict, not whether
  the evidence actually conflicts. A model can miss a contradiction or report
  one for unrelated sources.
- **Recommended solution:** Define conflict semantics and add evidence-level
  contradiction checks or an explicit conflict adjudication stage. Keep the
  two-document citation constraint as a structural check, not as conflict
  detection.
- **Tests needed:** Conflicting and non-conflicting multi-document evidence;
  false-negative and false-positive model outputs; cases where two documents
  discuss different but compatible facts.

### A-10 — Evaluation and tests do not establish end-to-end answer quality

- **Severity:** MEDIUM
- **File path:** `[eval/run_eval.py](../eval/run_eval.py)` — `_evaluate_question`,
  `_metrics`, `build_report`; `[tests/test_eval.py](../tests/test_eval.py)`;
  `[tests/test_retrieval.py](../tests/test_retrieval.py)`
- **Existing implementation:** Evaluation compares retrieved/cited document
  names to labels and checks answerability/conflict flags. Tests verify label
  shape, report strings, and mocked rank fusion; they do not assess answer
  factuality or actual PostgreSQL keyword/vector ranking. The live evaluation
  invokes a real provider by design.
- **Problem:** A fluent but factually unsupported answer with the expected
  document citation can count as correct. The current unit tests cannot detect
  retrieval quality regressions in SQL/vector behavior or factual errors in
  generated answers.
- **Recommended solution:** Add curated expected-answer/claim checks or
  blinded human review for answer correctness, track retrieval recall and
  conflict/refusal metrics independently, and test ranking against a controlled
  PostgreSQL/pgvector corpus. Continue keeping the ordinary test suite
  provider-mocked.
- **Tests needed:** Metric-level tests for `_evaluate_question` and `_metrics`;
  deterministic integration tests for keyword/vector/hybrid retrieval;
  answer-support and refusal cases that do not call a live LLM.

### A-11 — Database-backed tests use the configured database without isolation

- **Severity:** LOW
- **File path:** `[tests/test_db.py](../tests/test_db.py)`,
  `[tests/test_documents.py](../tests/test_documents.py)`,
  `[tests/test_worker.py](../tests/test_worker.py)`
- **Existing implementation:** These tests connect to `settings.database_url`
  and insert/delete rows directly. The README instructs users to set
  `DATABASE_URL` to the Compose database, but the tests do not verify that the
  target is a disposable test database.
- **Problem:** Running tests with an incorrectly configured URL can mutate a
  non-test database. Worker tests also leave job rows behind while cleaning
  the document row.
- **Recommended solution:** Require an explicit test database configuration,
  use fixtures that isolate and clean all inserted data, and fail fast when
  the target is not identified as a test database.
- **Tests needed:** Guard tests for missing/unsafe test configuration and
  fixture teardown checks for jobs, documents, and chunks.

### A-12 — Compose exposes a weak default database credential

- **Severity:** LOW
- **File path:** `[docker-compose.yml](../docker-compose.yml)` — `postgres`
- **Existing implementation:** Compose sets both PostgreSQL user and password
  to `postgres` and maps port `5442` without restricting the host interface.
- **Problem:** This is a weak credential if the development configuration is
  reused or the host port is reachable beyond the developer machine.
- **Recommended solution:** Clearly scope these values to local development,
  bind the published port to localhost, and require a non-default secret for
  any shared or deployed environment.
- **Tests needed:** Configuration check that deployment settings do not reuse
  the local default; compose validation for localhost-only development
  exposure.

## Functional and test audit notes

- **Duplicate prevention:** Identical bytes under the same filename are
  skipped using SHA-256 comparison. A unique constraint on `documents.name`
  provides a final database guard. Distinct filenames with identical content
  are not treated as duplicates. The worker test covers sequential duplicate
  upload and changed-content replacement, not simultaneous same-name claims.
- **Versioning:** A version counter increments, but old chunks are deleted;
  see A-06.
- **Deletion:** The FK cascade removes chunks. It does not remove job payloads
  or prevent pending ingestion from recreating the document; see A-05/A-07.
- **Background jobs:** `FOR UPDATE SKIP LOCKED` supports concurrent claimers,
  and attempts are bounded. Recovery is based on a fixed stale-lock timeout
  without lease renewal; see A-02. Worker process restart policy is not set in
  Compose.
- **SSE:** The endpoint polls the database once per second and emits changed
  stage strings through terminal status. Existing tests verify stage-change
  suppression and unknown-job 404. There are no tests for disconnects,
  prolonged jobs, transient database failures, or intermediary buffering.
- **Retrieval:** PostgreSQL English full-text search, cosine distance, and RRF
  are implemented; only RRF ordering is unit-tested. Vector search has no
  relevance cutoff; see A-01.
- **Citation validation:** JSON types, duplicate IDs, out-of-result IDs, empty
  non-abstention, and minimum distinct documents for claimed conflicts are
  checked. These checks do not prove semantic support; see A-08/A-09.
- **Unanswerable questions:** A fixed abstention is returned when retrieval
  produces no rows. The no-evidence unit test mocks that condition; it does not
  test whether actual retrieval rejects irrelevant rows; see A-01.
- **Provider tests:** `tests/test_llm.py` patches `urlopen`; tests do not make
  real LLM calls. The live `eval.run_eval` command does make provider calls and
  is separate from tests. Timeout, malformed response, and multiple provider
  error cases are not covered comprehensively.
- **Integration/security gaps:** PostgreSQL-backed tests exist but use the
  configured database directly. There is no complete API-upload → worker →
  retrieval integration test, no concurrent-worker/recovery test, and no
  automated prompt-injection or upload-resource-limit test.
- **Root `main.py`:** This is a separate in-memory job-loop example, not the
  FastAPI entry point documented by the README (`app.main:app`); its presence
  may confuse manual startup attempts.

## Prioritized remediation plan

1. **P0 — Correctness and recovery:** Add an evidence relevance/abstention
   policy and tests (A-01); renew worker leases and validate ownership during
   completion (A-02).
2. **P1 — Provider and data boundaries:** Separate provider interface,
   implementations, factory, and injection; move Gemini credentials out of
   query strings (A-03/A-04). Bound upload size and expire stored job payloads
   (A-05).
3. **P1 — Define lifecycle semantics:** Decide whether version history is
   required and implement/publish that contract; prevent in-flight jobs from
   undoing deletion (A-06/A-07).
4. **P2 — Improve grounded-answer assurance:** Expand injection and
   contradiction tests, and strengthen evaluation with answer-support checks
   and real retrieval integration cases (A-08/A-10/A-09).
5. **P2 — Test and deployment safety:** Isolate database tests and clean up all
   test records (A-11); restrict Compose database exposure and avoid reuse of
   its default password (A-12).

## Validation performed

The isolated, provider-mocked test selection passed: **33 passed, 1
deselected**. It excluded tests that connect to PostgreSQL, including the
database smoke test, worker integration test, and document deletion integration
test. No real LLM request was made. No source, test, or configuration file was
changed for this audit.
