
# syntax=docker/dockerfile:1.7

# --------------------------------------------------
# Build stage
# --------------------------------------------------
FROM python:3.13-slim AS builder

COPY --from=ghcr.io/astral-sh/uv:0.9.17 /uv /uvx /bin/

WORKDIR /app

ENV UV_COMPILE_BYTECODE=0 \
    UV_LINK_MODE=copy \
    UV_CACHE_DIR=/root/.cache/uv \
    UV_HTTP_TIMEOUT=120 \
    UV_PYTHON_DOWNLOADS=never \
    PYTHONDONTWRITEBYTECODE=1

# Copy dependency files separately to maximize layer caching
COPY pyproject.toml uv.lock ./

# Install production dependencies using persistent BuildKit cache
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync \
    --frozen \
    --no-dev \
    --no-install-project

# Copy application only after dependencies are installed
COPY app ./app
COPY sql ./sql
COPY eval ./eval


# --------------------------------------------------
# Runtime stage
# --------------------------------------------------
FROM python:3.13-slim AS runtime

WORKDIR /app

ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

# Copy only the virtual environment and application
COPY --from=builder /app/.venv /app/.venv
COPY --from=builder /app/app ./app
COPY --from=builder /app/sql ./sql
COPY --from=builder /app/eval ./eval
COPY streamlit_app.py ./

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
