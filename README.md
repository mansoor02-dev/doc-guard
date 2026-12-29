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
document. Stop the services with `Ctrl+C` or `docker compose down`.

## How to use

The following examples use `curl.exe`, which is available in current Windows
versions. Replace the sample filenames and IDs with your own.

### 1. Upload a document

Only `.pdf`, `.md`, and `.txt` files are accepted. Uploads are queued and return
immediately with a `job_id`:

```powershell
curl.exe -sS -F "file=@.\eval\corpus\travel_policy.md" http://localhost:8000/documents
```

### 2. Follow ingestion progress

Use the returned job ID to receive Server-Sent Events as the worker changes the
job stage. The stream ends when the job is done or has failed. Existing stage
messages remain `data:` events; a failed job also emits an `ingestion-error`
event with a JSON `error` message:

```powershell
curl.exe -N "http://localhost:8000/jobs/<job_id>/events"
```

### 3. List indexed documents

```powershell
curl.exe -sS http://localhost:8000/documents
```

### 4. Ask a question

Choose `gemini` or `openrouter` per request; if omitted, the configured
`LLM_PROVIDER` is used. Retrieval can be `keyword`, `vector`, or `hybrid`
(default). `top_k` is optional and ranges from 1 to 20.

```powershell
curl.exe -sS -X POST http://localhost:8000/ask `
  -H "Content-Type: application/json" `
  -d '{"question":"What is the annual travel budget?","provider":"gemini","retrieval":"hybrid","top_k":5}'
```

The response contains the answer, cited passages (including document name,
version, and page), conflict/abstention flags, selected provider and retrieval
method, and token usage.

### 5. Delete a document

Deleting a document also deletes its chunks:

```powershell
curl.exe -X DELETE "http://localhost:8000/documents/<document_id>"
```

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
