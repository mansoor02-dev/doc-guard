from contextlib import contextmanager
from uuid import UUID, uuid4

import pytest
from fastapi.testclient import TestClient
from psycopg import connect

from app import db
from app.config import settings
from app.main import app


class FakeConnection:
    def execute(self, query: str):
        assert "FROM documents" in query
        return self

    def fetchall(self) -> list[tuple[UUID, str, int, str]]:
        return [
            (
                UUID("00000000-0000-0000-0000-000000000001"),
                "example.txt",
                1,
                "hash",
            )
        ]


class FakePool:
    def __init__(self) -> None:
        self.connection_instance = FakeConnection()

    def open(self) -> None:
        pass

    def close(self) -> None:
        pass

    @contextmanager
    def connection(self):
        yield self.connection_instance


def test_get_documents_returns_document_metadata(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(db, "pool", FakePool())

    with TestClient(app) as client:
        response = client.get("/documents")

    assert response.status_code == 200
    assert response.json() == [
        {
            "id": "00000000-0000-0000-0000-000000000001",
            "name": "example.txt",
            "version": 1,
            "content_hash": "hash",
        }
    ]


def test_delete_document_removes_its_chunks() -> None:
    document_id: UUID | None = None
    embedding = "[" + ",".join(["0"] * 384) + "]"

    try:
        with connect(settings.database_url) as connection:
            document_id = connection.execute(
                """
                INSERT INTO documents (name, version, content_hash)
                VALUES (%s, 1, %s)
                RETURNING id
                """,
                (f"delete-test-{uuid4()}.txt", "test-hash"),
            ).fetchone()[0]
            connection.execute(
                """
                INSERT INTO chunks
                    (document_id, version, chunk_index, text, embedding)
                VALUES (%s, 1, 0, 'test chunk', %s::vector)
                """,
                (document_id, embedding),
            )

        with TestClient(app) as client:
            response = client.delete(f"/documents/{document_id}")

        assert response.status_code == 204

        with connect(settings.database_url) as connection:
            chunk_count = connection.execute(
                "SELECT count(*) FROM chunks WHERE document_id = %s",
                (document_id,),
            ).fetchone()[0]

        assert chunk_count == 0
    finally:
        if document_id is not None:
            with connect(settings.database_url) as connection:
                connection.execute(
                    "DELETE FROM documents WHERE id = %s",
                    (document_id,),
                )
