# DocGuard

DocGuard is a document question-answering API. It ingests PDF, Markdown, and
plain-text documents in the background, then answers questions using retrieved
passages with document, version, and page citations.

## Repository structure

```text
.
├── app/
│   ├── answering/       # Grounded answer generation and citation validation
│   ├── api/             # FastAPI document, job-event, and ask endpoints
│   ├── ingestion/       # Text parsing, page-aware chunking, and embeddings
│   ├── llm/             # Gemini and OpenRouter provider clients
│   ├── retrieval/       # PostgreSQL keyword, vector, and hybrid search
│   ├── config.py        # Settings loaded from environment and .env
│   ├── db.py            # Psycopg connection pool
│   ├── main.py          # FastAPI application and lifespan
│   └── worker.py        # Background ingestion worker
├── docs/                # Design notes and evaluation report
├── eval/
│   ├── corpus/          # Synthetic documents for evaluation
│   ├── questions.jsonl  # Labeled evaluation questions
│   └── run_eval.py      # Evaluation runner
├── sql/
│   └── schema.sql       # PostgreSQL and pgvector schema and indexes
├── tests/               # API, ingestion, retrieval, worker, and eval tests
├── .env.example         # Environment variable template
├── docker-compose.yml   # PostgreSQL, API, and worker services
├── Dockerfile
├── pyproject.toml
├── uv.lock
└── README.md
```

## Architecture

The FastAPI service accepts uploads and questions. PostgreSQL stores queued jobs,
document metadata, and text chunks with their page numbers and normalized
embeddings. A separate worker claims queued jobs and performs ingestion; the API
and worker share the database.

```mermaid
flowchart LR
    Client -->|POST /documents| API[FastAPI API]
    API -->|save file as queued job| DB[(PostgreSQL + pgvector)]
    Worker[Background worker] -->|claim job and update stages| DB
    Worker --> Parse[Parse PDF, MD, or TXT]
    Parse --> Chunk[Page-aware chunking]
    Chunk --> Embed[BAAI/bge-small-en-v1.5 embeddings]
    Embed -->|store document and chunks| DB
    Client -->|GET job events| API
    API -->|stream stage updates| Client
```

For a question, DocGuard searches the indexed chunks, supplies the retrieved
evidence to the selected language model, and validates the model's cited passage
IDs before returning an answer.

```mermaid
flowchart LR
    Client -->|POST /ask| API[FastAPI API]
    API --> Search[Keyword, vector, or hybrid search]
    Search <--> DB[(PostgreSQL + pgvector)]
    Search --> Evidence[Retrieved passages]
    Evidence --> LLM{Selected provider}
    LLM --> Validate[Citation and response validation]
    Validate -->|answer, citations, conflict or abstention| Client
    LLM -.-> Gemini[Gemini 2.5 Flash]
    LLM -.-> OpenRouter[Perplexity PPLX Decider Flash 1.3 Free]
```

The embedding model runs locally. The language model is called only when a
question has retrieved evidence; questions with no matching evidence are
answered with a fixed abstention. See [docs/design_note.md](docs/design_note.md)
for implementation trade-offs.

## Current MVP behavior

- Accepts PDF, Markdown, and TXT uploads as background jobs. PDF page numbers
  are preserved; Markdown and TXT are treated as page 1.
- Stores document metadata and searchable chunks in PostgreSQL with pgvector.
  Uploading the same filename and content reuses the existing document;
  uploading changed content under that filename replaces its chunks and
  increments its version.
- Streams job stages through Server-Sent Events (SSE), including a readable
  error event when ingestion fails.
- Supports PostgreSQL keyword, pgvector cosine-similarity, and hybrid
  reciprocal-rank-fusion retrieval. Vector candidates below
  `VECTOR_MIN_SIMILARITY` are rejected before hybrid fusion; the default
  threshold is provisional and should not be treated as a calibrated
  relevance guarantee.
- Returns validated citations with document, version, page, and passage
  details. It abstains without calling the LLM when retrieval returns no
  acceptable evidence.
- Supports Gemini and OpenRouter through the configured provider clients.

Scanned-image OCR is not supported. The first document processed may take
longer while the worker downloads and loads the local embedding model.

## Page-aware chunking

The parser represents extracted text as pages with a 1-based page number. PDFs
are extracted one physical page at a time; each Markdown or TXT file is treated
as a single page (page 1). The chunker then runs the text splitter separately
for each page, using a 1,000-character target and 200-character overlap. A
chunk never spans a page boundary, and each resulting chunk keeps its source
page number. The worker stores that value in `chunks.page`, which is returned
with citations.

## Quick start

Requirements: Python 3.13 or newer, [uv](https://docs.astral.sh/uv/), and
Docker Compose.

1. If you do not already have a `.env` file, create one from the template:

   ```powershell
   Copy-Item .env.example .env
   ```

2. Set `LLM_PROVIDER` to `gemini` or `openrouter` and provide the matching API
   key in `.env`. Set `GEMINI_MODEL` and `OPENROUTER_MODEL` to override the
   defaults:

   - Gemini: `gemini-2.5-flash` (`GEMINI_MODEL`, `GEMINI_API_KEY`)
   - OpenRouter: `perplexity/pplx-decider-flash-v1.3:free`
     (`OPENROUTER_MODEL`, `OPENROUTER_API_KEY`)

   For Docker Compose, the API and worker receive the database URL for the
   Compose PostgreSQL service automatically.

   `VECTOR_MIN_SIMILARITY` sets the minimum cosine similarity for accepting a
   vector-retrieved passage (default `0.35`, valid range `-1` to `1`). It is
   applied before hybrid rank fusion; keyword matches are not scored on this
   scale. Treat the default as a starting point, not a calibrated relevance
   guarantee. See [docs/design_note.md](docs/design_note.md) for calibration
   guidance.

3. Install the project dependencies and start the full stack:

   ```powershell
   uv sync
   docker compose up --build
   ```

   On the first start with a fresh database volume, Compose initializes the
   schema from `sql/schema.sql`. The API listens on
   `http://localhost:8000`; interactive API documentation is at
   `http://localhost:8000/docs`.

The worker downloads/loads the local embedding model when it first processes a
document. Keep this terminal open while using the API from a second PowerShell
terminal. Stop the services with `Ctrl+C` or `docker compose down`.

## Local development

For host-based development, run only PostgreSQL in Docker and run FastAPI and
the worker locally. This uses the same database schema and services as the
full Compose workflow; Compose's API and worker continue using their existing
`postgres:5432` connection inside Docker.

To start the complete local setup from PowerShell, run:

```powershell
python docguard_local.py
```

The launcher creates `.env` from the example if needed, syncs dependencies,
starts PostgreSQL, waits for it to be ready, and opens four terminal tabs or
windows for PostgreSQL logs, FastAPI, the worker, and the Streamlit dashboard.
Set an LLM API key in `.env` before asking questions. To start the services
manually instead, use these steps:

1. Copy the environment template and configure an LLM API key if you want to
   test question answering:

   ```powershell
   Copy-Item .env.example .env
   ```

   The template sets `DATABASE_URL` to the host-mapped PostgreSQL port,
   `localhost:5442`.

2. Install dependencies and start PostgreSQL:

   ```powershell
   uv sync
   docker compose up -d postgres
   ```

   On first startup, Compose initializes the database from `sql/schema.sql`.

3. In a terminal, start the FastAPI development server:

   ```powershell
   uv run uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
   ```

4. In a second terminal, start the existing background worker:

   ```powershell
   uv run python -m app.worker
   ```

   The API is available at `http://localhost:8000` and its interactive docs at
   `http://localhost:8000/docs`. Stop the local processes with `Ctrl+C`; stop
   PostgreSQL with `docker compose stop postgres`.

The full containerized workflow remains available with `docker compose up
--build`.

## Streamlit dashboard

With the API and worker running as above, start the DocGuard dashboard in a
separate terminal:

```powershell
uv sync
uv run streamlit run streamlit_app.py
```

The dashboard connects to `http://localhost:8000` by default. Set
`DOCGUARD_API_URL` to use a different API URL. Upload PDF, Markdown, and TXT
files, monitor ingestion, and ask questions with cited answers. The current
`/ask` API searches across all indexed documents and does not provide
document-specific filtering.

## Live demo (PowerShell)

Before starting, configure a valid `GEMINI_API_KEY` (the default provider) or
set `LLM_PROVIDER=openrouter` and configure `OPENROUTER_API_KEY` in `.env`.
The upload and retrieval steps do not need an LLM key, but answering a question
with evidence does. These commands use `curl.exe`, available on current Windows
versions, and the bundled travel-policy sample.

### 1. Upload and get a job ID

Use a unique uploaded filename so the demo won't overwrite an existing
`travel_policy.md` document in your database:

```powershell
$demoName = "travel-policy-demo-$([guid]::NewGuid().ToString('N')).md"
$upload = curl.exe -sS -F "file=@.\eval\corpus\travel_policy.md;filename=$demoName" http://localhost:8000/documents
$upload
$jobId = ($upload | ConvertFrom-Json).job_id
$jobId
```

Uploads of `.pdf`, `.md`, and `.txt` return immediately with a `job_id`. The
worker extracts text, chunks it, generates local embeddings, and stores the
document and chunks in PostgreSQL.

### 2. Watch ingestion progress

```powershell
curl.exe -N "http://localhost:8000/jobs/$jobId/events"
```

The SSE stream emits `data:` events as the job changes stage and ends when the
job finishes. If ingestion fails, it also emits an `ingestion-error` event with
a JSON `error` message. On a first run, embedding-model download can make this
step take longer; worker activity is also visible with
`docker compose logs -f worker`.

### 3. Confirm the document is indexed

```powershell
curl.exe -sS http://localhost:8000/documents | ConvertFrom-Json | ConvertTo-Json -Depth 4
```

Find the entry whose `name` matches `$demoName`; note its `id` and `version`.

### 4. Ask an answerable question

This asks about a fact in the uploaded sample. The configured provider is used
when `provider` is omitted, and `hybrid` is the default retrieval method:

```powershell
curl.exe -sS -X POST http://localhost:8000/ask `
  -H "Content-Type: application/json" `
  -d '{"question":"What is the general daily meal limit for approved business travel?","retrieval":"hybrid","top_k":5}'
```

The response should answer that the limit is $60 per day and include a citation
to `$demoName`, version 1, page 1. The response includes the cited passage,
conflict and abstention flags, provider and retrieval method, and token usage.

### 5. Confirm abstention for an unrelated question

With no supporting passage, DocGuard returns its fixed abstention response,
`"abstained": true`, and an empty `citations` list:

```powershell
curl.exe -sS -X POST http://localhost:8000/ask `
  -H "Content-Type: application/json" `
  -d '{"question":"What hotel address does DocGuard have on Mars?","retrieval":"hybrid"}'
```

### 6. Delete the demo document

Resolve the unique document ID and delete it; deletion also removes its chunks:

```powershell
$demoDocument = (curl.exe -sS http://localhost:8000/documents | ConvertFrom-Json) |
  Where-Object { $_.name -eq $demoName }
$documentId = $demoDocument.id
curl.exe -i -X DELETE "http://localhost:8000/documents/$documentId"
```

The delete request should return `204 No Content`. Check that the demo document
is gone:

```powershell
(curl.exe -sS http://localhost:8000/documents | ConvertFrom-Json) |
  Where-Object { $_.name -eq $demoName }
```

No output means the document is no longer listed. The interactive API reference
at `http://localhost:8000/docs` also describes the available endpoints.

## Tests

Run the test suite with:

```powershell
$env:DATABASE_URL = "postgresql://postgres:postgres@localhost:5442/postgres"
uv run pytest
```

The PostgreSQL integration tests require the Compose database to be running and
initialized. Provider tests use mocks and do not make real LLM requests.

## Evaluation

With the database running and a provider key configured, run:

```powershell
uv run python -m eval.run_eval --provider gemini
# or
uv run python -m eval.run_eval --provider openrouter
```

The script indexes the synthetic corpus, evaluates 30 questions against all
three retrieval methods, and writes measured metrics and five review cases to
`docs/evaluation_report.md`. It requires the local embedding model and makes
real requests to the selected provider.

## Supported document content

Ingestion currently extracts text only. Layout-mode PDF extraction and
Markdown/text preserve text-based tables, but scanned images are not OCR'd.
Image/OCR ingestion is intentionally deferred.
