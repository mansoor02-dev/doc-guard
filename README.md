# DocGuard

DocGuard is a FastAPI document Q&A service. It accepts PDF, Markdown, and TXT
files up to 10 MB, ingests them in a background worker, and answers questions
with citations from retrieved passages. PostgreSQL and pgvector store jobs,
documents, chunks, and embeddings.

## Architecture

```mermaid
flowchart LR
    User --> UI[Streamlit UI]
    UI --> API[FastAPI]
    Client[API client] --> API
    API -->|upload as queued job| DB[(PostgreSQL + pgvector)]
    Worker[Ingestion worker] -->|claim job, save status| DB
    Worker --> Parse[Parse PDF, MD, TXT]
    Parse --> Chunk[Page-aware chunking]
    Chunk --> Embed[Local BGE embeddings]
    Embed -->|documents, chunks, vectors| DB
    UI -->|SSE job progress| API
    API -->|keyword, vector, hybrid search| DB
    API -->|retrieved evidence| LLM[Gemini or OpenRouter]
    LLM --> Validate[Validate response and citations]
    Validate --> API
    API --> User
```

### Components

- **Streamlit UI** uploads files, displays ingestion progress and citations,
  and sends questions to the API. In the Compose stack, open
  `http://localhost:8501`; the UI calls the API at `http://api:8000` inside
  Compose and at `http://localhost:8000` when run on the host.
- **FastAPI** accepts uploads, exposes job-stage events, lists/deletes
  documents, and serves `/ask`.
- **Worker** claims queued jobs, parses supported files, chunks each page,
  computes local embeddings, and indexes them. Changed content under the same
  filename replaces the prior chunks and increments the version.
- **Compose worker count** the stack starts one ingestion worker process.
- **PostgreSQL + pgvector** stores job payloads/status, document metadata,
  searchable text, and vectors. Keyword search uses PostgreSQL full-text
  search; vector search uses cosine distance; hybrid combines ranks.
- **Answering service** passes retrieved evidence to Gemini or OpenRouter,
  validates citations against retrieved passage IDs, and abstains when no
  evidence is found.

## Setup

Requires Python 3.13+, [uv](https://docs.astral.sh/uv/), Docker Compose, and a
Gemini or OpenRouter API key for answer generation.

1. Copy `.env.example` to `.env` and set `GEMINI_API_KEY` or
   `OPENROUTER_API_KEY`. The default provider is Gemini.
2. Install dependencies and start the services:

   ```powershell
   uv sync
   docker compose up --build
   ```

   On a new database volume, Compose initializes the schema from
   `sql/schema.sql`. The API is at `http://localhost:8000`; API docs are at
   `http://localhost:8000/docs`.


Open `http://localhost:8501`. It connects to `http://localhost:8000` by
default; set `DOCGUARD_API_URL` if the API runs at another URL.

To run API and worker on the host instead, start PostgreSQL with
`docker compose up -d postgres`, then run:

```powershell
uv run uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
uv run python -m app.worker
```

Run the evaluation with a healthy database and configured provider key:

```powershell
uv run python -m eval.run_eval --provider gemini
```

Start the Streamlit UI in another terminal:

```powershell
uv run streamlit run streamlit_app.py
```


## Behavior and limits

- Ingestion extracts PDF text (not scanned-image OCR); Markdown and TXT are
  UTF-8. Re-uploading unchanged content under the same filename is a duplicate;
  changed content replaces chunks and increments the version. Previous versions
  are not retained.
- Chunks are split per page at a 1,000-character target with 200-character
  overlap. This retains page citations and avoids crossing page boundaries;
  overlap repeats context and increases stored chunks, while fixed character
  sizes can split semantic units.
- Search supports PostgreSQL keyword, pgvector vector, and hybrid retrieval.
  The API currently defaults to hybrid. The measured
  `docs/evaluation_report.md` selects vector retrieval by its stated
  citation-correctness-first rule.
- Answers without retrieved evidence abstain without calling the LLM. Citations
  are validated against retrieved passage IDs. Search spans all documents;
  document-specific filters and user/tenant isolation are not implemented.
- Re-uploading the same filename is a separate queued ingestion job, not a
  transactional sequence guarantee across overlapping workers. There is no
  cross-job completion ordering: an older queued version can finish after a
  newer one.
- This MVP cuts scanned-image OCR, document-specific search filters,
  user/tenant isolation, retained historical document versions, paginated
  document listing, and multi-worker ingestion. The default Compose stack also
  stores uploaded bytes and queued job state in PostgreSQL, so the queue is not
  separated from the database.

See [docs/design_note.md](docs/design_note.md) for retrieval trade-offs, deferred
scope, and scale considerations.
