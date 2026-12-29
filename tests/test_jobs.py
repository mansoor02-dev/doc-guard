from contextlib import contextmanager
from uuid import UUID

import pytest
from fastapi.testclient import TestClient
from psycopg import connect
from psycopg_pool import ConnectionPool

from app import db
from app.api import documents
from app.config import settings
from app.main import app
from app import worker


JOB_ID = UUID("00000000-0000-0000-0000-000000000001")


class FakeConnection:
    def __init__(
        self,
        states: list[tuple[str | None, str, str | None] | None],
    ) -> None:
        self.states = iter(states)

    def execute(
        self,
        query: str,
        parameters: tuple[UUID],
    ) -> "FakeConnection":
        assert "SELECT stage, status, error FROM jobs" in query
        assert parameters == (JOB_ID,)
        return self

    def fetchone(self) -> tuple[str | None, str, str | None] | None:
        return next(self.states, None)


class FakePool:
    def __init__(
        self,
        states: list[tuple[str | None, str, str | None] | None],
    ) -> None:
        self.connection_instance = FakeConnection(states)

    def open(self) -> None:
        pass

    def close(self) -> None:
        pass

    @contextmanager
    def connection(self):
        yield self.connection_instance


@pytest.mark.parametrize(
    ("terminal_status", "terminal_stage", "error"),
    [
        ("done", "complete", None),
        ("failed", "error", "The uploaded document contains no text."),
    ],
)
def test_job_events_emit_changed_stages_until_terminal(
    monkeypatch: pytest.MonkeyPatch,
    terminal_status: str,
    terminal_stage: str,
    error: str | None,
) -> None:
    monkeypatch.setattr(
        db,
        "pool",
        FakePool(
            [
                ("queued", "queued", None),
                ("extracting", "running", None),
                ("extracting", "running", None),
                (terminal_stage, terminal_status, error),
            ]
        ),
    )
    monkeypatch.setattr(documents.time, "sleep", lambda _seconds: None)

    with TestClient(app) as client:
        response = client.get(f"/jobs/{JOB_ID}/events")

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    expected = (
        "data: queued\n\n"
        "data: extracting\n\n"
        f"data: {terminal_stage}\n\n"
    )
    if error is not None:
        expected += (
            'event: ingestion-error\n'
            f'data: {{"error": "{error}"}}\n\n'
        )
    assert response.text == expected


def test_job_events_exposes_fallback_error_for_failed_job_without_detail(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        db,
        "pool",
        FakePool([("failed", "failed", None)]),
    )

    with TestClient(app) as client:
        response = client.get(f"/jobs/{JOB_ID}/events")

    assert response.status_code == 200
    assert response.text == (
        "data: failed\n\n"
        'event: ingestion-error\ndata: {"error": "Document ingestion failed."}\n\n'
    )


def test_job_events_exposes_persisted_worker_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    job_id = None
    test_pool = ConnectionPool(conninfo=settings.database_url, open=False)
    monkeypatch.setattr(db, "pool", test_pool)
    monkeypatch.setattr(worker, "pool", test_pool)
    try:
        with connect(settings.database_url) as connection:
            connection.execute(
                "ALTER TABLE jobs ADD COLUMN IF NOT EXISTS lease_token UUID"
            )
            job_id = connection.execute(
                """
                INSERT INTO jobs (file_name, content, status, stage)
                VALUES (%s, %s, 'queued', 'queued')
                RETURNING id
                """,
                ("failed-job-test.txt", b""),
            ).fetchone()[0]

        with TestClient(app) as client:
            job = worker._claim_job(job_id)
            assert job is not None
            worker.set_status(
                job_id,
                "failed",
                "Document contains no text.",
                job["lease_token"],
            )
            response = client.get(f"/jobs/{job_id}/events")

        assert response.status_code == 200
        assert response.text == (
            "data: failed\n\n"
            'event: ingestion-error\n'
            'data: {"error": "Document contains no text."}\n\n'
        )
    finally:
        if job_id is not None:
            with connect(settings.database_url) as connection:
                connection.execute("DELETE FROM jobs WHERE id = %s", (job_id,))
        test_pool.close()


def test_job_events_returns_404_for_unknown_job(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(db, "pool", FakePool([None]))

    with TestClient(app) as client:
        response = client.get(f"/jobs/{JOB_ID}/events")

    assert response.status_code == 404
