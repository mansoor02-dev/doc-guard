# DocGuard

## Setup

Copy `.env.example` to `.env`, set `DATABASE_URL`, and add at least one free-tier
provider key. The provider can be selected in `.env` or per `/ask` request:

- Gemini: `GEMINI_API_KEY`, model `gemini-2.5-flash`
- OpenRouter: `OPENROUTER_API_KEY`, model `perplexity/pplx-decider-flash-v1.3:free`

Install dependencies and run the complete local stack:

```powershell
uv sync
docker compose up --build
```

On a fresh PostgreSQL volume, Compose initializes the schema from
`sql/schema.sql`. The API is available at `http://localhost:8000`; uploads are
queued and the worker processes them in the background.

### API

- `POST /documents`: multipart upload (`.pdf`, `.md`, `.txt`), returns a job ID.
- `GET /jobs/{job_id}/events`: Server-Sent Events for ingestion stages.
- `GET /documents` and `DELETE /documents/{document_id}`: list/remove indexed
  documents (deletion cascades to chunks).
- `POST /ask`: pass `question`, optional `provider` (`gemini` or `openrouter`),
  optional `retrieval` (`keyword`, `vector`, or `hybrid`), and optional `top_k`.
  Responses include validated document/version/page citations.

Example:

```json
{
  "question": "How long are audit logs retained?",
  "provider": "openrouter",
  "retrieval": "hybrid"
}
```

Run tests with `uv run pytest`. They mock both LLM providers and never require
real API calls. PostgreSQL integration tests require the Compose database and
the schema to be initialized.

### Evaluation

Run `uv run python -m eval.run_eval --provider gemini` or
`uv run python -m eval.run_eval --provider openrouter`. The script indexes the
synthetic corpus, runs 30 questions against all three retrieval methods, and
writes the measured metrics and five review cases to
`docs/evaluation_report.md`. It requires the database, the local embedding
model, and a configured free-tier API key.

Ingestion currently extracts text only. Text-based tables are retained as
document text; scanned images and image OCR are intentionally deferred.
