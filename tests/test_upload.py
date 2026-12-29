from contextlib import contextmanager
from uuid import UUID

import pytest
from fastapi.testclient import TestClient

from app import db
from app.main import app


class FakeConnection:
    def __init__(self) -> None:
        self.query: str | None = None
        self.parameters: tuple[str, bytes] | None = None

    def execute(self, query: str, parameters: tuple[str, bytes]) -> "FakeConnection":
        self.query = query
        self.parameters = parameters
        return self

    def fetchone(self) -> tuple[UUID]:
        return (UUID("00000000-0000-0000-0000-000000000001"),)


class FakePool:
    def __init__(self) -> None:
        self.connection_instance = FakeConnection()
        self.opened = False
        self.closed = False

    def open(self) -> None:
        self.opened = True

    def close(self) -> None:
        self.closed = True

    @contextmanager
    def connection(self):
        yield self.connection_instance


@pytest.mark.parametrize("filename", ["document.pdf", "notes.md", "plain.txt"])
def test_upload_queues_supported_file(
    monkeypatch: pytest.MonkeyPatch,
    filename: str,
) -> None:
    fake_pool = FakePool()
    monkeypatch.setattr(db, "pool", fake_pool)

    with TestClient(app) as client:
        response = client.post(
            "/documents",
            files={"file": (filename, b"raw file content")},
        )

    assert response.status_code == 202
    assert response.json() == {"job_id": "00000000-0000-0000-0000-000000000001"}
    assert fake_pool.connection_instance.parameters == (filename, b"raw file content")
    assert "'queued'" in fake_pool.connection_instance.query
    assert fake_pool.opened
    assert fake_pool.closed


def test_upload_rejects_unsupported_file(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_pool = FakePool()
    monkeypatch.setattr(db, "pool", fake_pool)

    with TestClient(app) as client:
        response = client.post(
            "/documents",
            files={"file": ("document.docx", b"raw file content")},
        )

    assert response.status_code == 415
    assert fake_pool.connection_instance.query is None
