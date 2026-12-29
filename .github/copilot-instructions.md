Python 3.13, uv, FastAPI, Pydantic, psycopg 3, PostgreSQL with pgvector.
No ORM. No ready-made RAG chains. The schema is in sql/schema.sql.
Tests must never call a real LLM. Never hardcode secrets.
Keep code small. Only do the task asked.