# DocGuard

DocGuard is a FastAPI document Q&A service. It accepts PDF, Markdown, and TXT
files up to 10 MB, ingests them in a background worker, and answers questions
with citations from retrieved passages. PostgreSQL and pgvector store jobs,
documents, chunks, and embeddings.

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
  The API defaults to hybrid. `docs/evaluation_report.md` currently contains no
  measured comparison or winning method, so it does not establish a
  benchmark-selected method.
- Answers without retrieved evidence abstain without calling the LLM. Citations
  are validated against retrieved passage IDs. Search spans all documents;
  document-specific filters and user/tenant isolation are not implemented.

See [docs/design_note.md](docs/design_note.md) for retrieval trade-offs, deferred
scope, and scale considerations.
