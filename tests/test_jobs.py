from contextlib import contextmanager
from uuid import UUID

import pytest
from fastapi.testclient import TestClient

from app import db
from app.api import documents
from app.main import app


JOB_ID = UUID("00000000-0000-0000-0000-000000000001")


class FakeConnection:
    def __init__(
        self,
        states: list[tuple[str | None, str] | None],
    ) -> None:
        self.states = iter(states)

    def execute(
        self,
        query: str,
        parameters: tuple[UUID],
    ) -> "FakeConnection":
        assert "SELECT stage, status FROM jobs" in query
        assert parameters == (JOB_ID,)
        return self

    def fetchone(self) -> tuple[str | None, str] | None:
        return next(self.states, None)


class FakePool:
    def __init__(
        self,
        states: list[tuple[str | None, str] | None],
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
    ("terminal_status", "terminal_stage"),
    [("done", "complete"), ("failed", "error")],
)
def test_job_events_emit_changed_stages_until_terminal(
    monkeypatch: pytest.MonkeyPatch,
    terminal_status: str,
    terminal_stage: str,
) -> None:
    monkeypatch.setattr(
        db,
        "pool",
        FakePool(
            [
                ("queued", "queued"),
                ("extracting", "running"),
                ("extracting", "running"),
                (terminal_stage, terminal_status),
            ]
        ),
    )
    monkeypatch.setattr(documents.time, "sleep", lambda _seconds: None)

    with TestClient(app) as client:
        response = client.get(f"/jobs/{JOB_ID}/events")

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    assert response.text == (
        "data: queued\n\n"
        "data: extracting\n\n"
        f"data: {terminal_stage}\n\n"
    )


def test_job_events_returns_404_for_unknown_job(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(db, "pool", FakePool([None]))

    with TestClient(app) as client:
        response = client.get(f"/jobs/{JOB_ID}/events")

    assert response.status_code == 404
