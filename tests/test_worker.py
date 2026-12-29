from importlib import import_module
from uuid import uuid4

import pytest
from psycopg import connect
from psycopg_pool import ConnectionPool

from app import db
from app.config import settings
from app import worker


def test_process_deduplicates_and_replaces_document_version(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    retrieval = import_module("app.retrieval.search")
    file_name = f"worker-test-{uuid4()}.md"
    first_content = b"Retention policy: keep records for 90 days."
    updated_content = b"Retention policy: keep records for 30 days."
    embedded_texts: list[list[str]] = []

    def fake_embed(texts: list[str]) -> list[list[float]]:
        embedded_texts.append(texts)
        return [[1.0] + [0.0] * 383 for _ in texts]

    monkeypatch.setattr(worker, "embed", fake_embed)
    test_pool = ConnectionPool(conninfo=settings.database_url, open=False)
    monkeypatch.setattr(db, "pool", test_pool)
    monkeypatch.setattr(worker, "pool", test_pool)
    monkeypatch.setattr(
        retrieval,
        "embed",
        lambda texts: [[1.0] + [0.0] * 383 for _ in texts],
    )

    test_pool.open()
    try:
        worker.process(
            {"id": uuid4(), "file_name": file_name, "content": first_content}
        )
        worker.process(
            {"id": uuid4(), "file_name": file_name, "content": first_content}
        )
        worker.process(
            {"id": uuid4(), "file_name": file_name, "content": updated_content}
        )

        for method in ("keyword", "vector", "hybrid"):
            results = retrieval.search("retention records 30 days", method, 5)
            assert any(item.document_name == file_name for item in results)

        with connect(settings.database_url) as connection:
            document = connection.execute(
                "SELECT id, version, content_hash FROM documents WHERE name = %s",
                (file_name,),
            ).fetchone()
            chunks = connection.execute(
                """
                SELECT version, page, text
                FROM chunks
                WHERE document_id = %s
                """,
                (document[0],),
            ).fetchall()

        assert document[1] == 2
        assert len(chunks) == 1
        assert chunks[0] == (2, 1, "Retention policy: keep records for 30 days.")
        assert len(embedded_texts) == 2
    finally:
        with connect(settings.database_url) as connection:
            connection.execute("DELETE FROM documents WHERE name = %s", (file_name,))
        test_pool.close()
