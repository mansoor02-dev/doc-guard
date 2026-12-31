from contextlib import contextmanager
from hashlib import sha256
from types import SimpleNamespace
from uuid import UUID

import pytest
from fastapi.testclient import TestClient

from app import db
from app.api import documents as documents_api
from app.answering import service
from app.main import app


@pytest.fixture(autouse=True)
def stub_embedding_model(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("app.main.load_model", lambda: None)


JOB_ID = UUID("00000000-0000-0000-0000-000000000001")
DOCUMENT_ID = UUID("00000000-0000-0000-0000-000000000002")


class UploadConnection:
    def __init__(self, duplicate_name: str | None = None) -> None:
        self.duplicate_name = duplicate_name
        self.query = ""
        self.parameters = ()
        self.queries: list[str] = []

    def execute(self, query: str, parameters: tuple) -> "UploadConnection":
        self.query = query
        self.parameters = parameters
        self.queries.append(query)
        return self

    def fetchone(self) -> tuple[UUID] | tuple[str] | None:
        if "SELECT name" in self.query:
            return (self.duplicate_name,) if self.duplicate_name is not None else None
        return (JOB_ID,)


class FakePool:
    def __init__(self) -> None:
        self.connection_instance = UploadConnection()

    def open(self) -> None:
        pass

    def close(self) -> None:
        pass

    @contextmanager
    def connection(self):
        yield self.connection_instance


def test_upload_returns_job_id(monkeypatch: pytest.MonkeyPatch) -> None:
    pool = FakePool()
    monkeypatch.setattr(db, "pool", pool)

    with TestClient(app) as client:
        response = client.post(
            "/documents",
            files={"file": ("policy.txt", b"Retention is 30 days.")},
        )

    assert response.status_code == 202
    assert response.json() == {"job_id": str(JOB_ID)}
    assert "VALUES (%s, %s, 'queued')" in pool.connection_instance.query
    assert pool.connection_instance.parameters == (
        "policy.txt",
        b"Retention is 30 days.",
    )


@pytest.mark.parametrize(
    ("states", "expected_events"),
    [
        (
            [
                ("queued", "queued", None),
                ("parsing", "running", None),
                ("indexing", "running", None),
                ("done", "done", None),
            ],
            ["data: queued", "data: parsing", "data: indexing", "data: done"],
        ),
        (
            [
                ("queued", "queued", None),
                ("parsing", "running", None),
                ("failed", "failed", "invalid PDF"),
            ],
            [
                "data: queued",
                "data: parsing",
                "data: failed",
                'event: ingestion-error\ndata: {"error": "invalid PDF"}',
            ],
        ),
    ],
)
def test_job_events_stream_stage_changes_and_terminal_state(
    monkeypatch: pytest.MonkeyPatch,
    states: list[tuple[str, str, str | None]],
    expected_events: list[str],
) -> None:
    pool = FakePool()
    monkeypatch.setattr(db, "pool", pool)
    state_iter = iter(states)
    monkeypatch.setattr(
        documents_api,
        "_get_job_state",
        lambda _job_id: next(state_iter, None),
    )
    monkeypatch.setattr(documents_api.time, "sleep", lambda _seconds: None)

    with TestClient(app) as client:
        response = client.get(f"/jobs/{JOB_ID}/events")

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    for event in expected_events:
        assert event in response.text


def test_job_events_returns_404_for_unknown_job(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(db, "pool", FakePool())
    monkeypatch.setattr(documents_api, "_get_job_state", lambda _job_id: None)

    with TestClient(app) as client:
        response = client.get(f"/jobs/{JOB_ID}/events")

    assert response.status_code == 404


def test_ask_returns_existing_fields_and_metrics(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class LifecyclePool:
        def open(self) -> None:
            pass

        def close(self) -> None:
            pass

    monkeypatch.setattr(db, "pool", LifecyclePool())
    monkeypatch.setattr(
        service,
        "answer_question",
        lambda *args, **kwargs: SimpleNamespace(
            answer="Retention is 30 days.",
            citations=[
                SimpleNamespace(
                    chunk_id=10,
                    document_name="policy.txt",
                    version=1,
                    page=2,
                    text="Retention is 30 days.",
                )
            ],
            conflict=False,
            abstained=False,
            provider="gemini",
            retrieval_method="hybrid",
            prompt_tokens=12,
            completion_tokens=8,
            retrieval_time_ms=1.5,
            generation_time_ms=2.5,
            total_time_ms=4.5,
            retrieved_passage_count=3,
            retrieved_document_count=2,
            citation_count=1,
            cited_document_count=1,
        ),
    )

    with TestClient(app) as client:
        response = client.post("/ask", json={"question": "How long is retention?"})

    assert response.status_code == 200
    assert response.json() == {
        "answer": "Retention is 30 days.",
        "citations": [
            {
                "passage_id": 10,
                "document": "policy.txt",
                "version": 1,
                "page": 2,
                "text": "Retention is 30 days.",
            }
        ],
        "conflict": False,
        "abstained": False,
        "provider": "gemini",
        "retrieval": "hybrid",
        "usage": {
            "prompt_tokens": 12,
            "completion_tokens": 8,
            "total_tokens": 20,
        },
        "metrics": {
            "retrieval_time_ms": 1.5,
            "generation_time_ms": 2.5,
            "total_time_ms": 4.5,
            "retrieved_passage_count": 3,
            "retrieved_document_count": 2,
            "citation_count": 1,
            "cited_document_count": 1,
        },
    }


def test_upload_rejects_identical_content_with_existing_name(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pool = FakePool()
    pool.connection_instance = UploadConnection("existing.txt")
    monkeypatch.setattr(db, "pool", pool)

    with TestClient(app) as client:
        response = client.post(
            "/documents",
            files={"file": ("copy.txt", b"same content")},
        )

    assert response.status_code == 409
    assert "existing.txt" in response.json()["detail"]
    assert not any(
        "INSERT INTO jobs" in query for query in pool.connection_instance.queries
    )
    assert pool.connection_instance.parameters == (
        sha256(b"same content").hexdigest(),
        "copy.txt",
    )


@pytest.mark.parametrize("filename", ["policy.docx", "policy.json", "policy.png"])
def test_upload_rejects_wrong_file_type(
    monkeypatch: pytest.MonkeyPatch,
    filename: str,
) -> None:
    pool = FakePool()
    monkeypatch.setattr(db, "pool", pool)

    with TestClient(app) as client:
        response = client.post(
            "/documents",
            files={"file": (filename, b"not supported")},
        )

    assert response.status_code == 415
    assert pool.connection_instance.query == ""


def test_upload_rejects_files_over_10_mb(monkeypatch: pytest.MonkeyPatch) -> None:
    pool = FakePool()
    monkeypatch.setattr(db, "pool", pool)

    with TestClient(app) as client:
        response = client.post(
            "/documents",
            files={"file": ("policy.txt", b"x" * (10 * 1024 * 1024 + 1))},
        )

    assert response.status_code == 413
    assert pool.connection_instance.query == ""


class DeleteConnection:
    def __init__(self, found: bool) -> None:
        self.found = found
        self.queries: list[str] = []
        self.parameters: list[tuple] = []

    def execute(self, query: str, parameters: tuple) -> "DeleteConnection":
        self.queries.append(query)
        self.parameters.append(parameters)
        return self

    def fetchone(self) -> tuple[UUID] | None:
        if "SELECT name" in self.queries[-1]:
            return ("policy.txt",) if self.found else None
        return None

    def transaction(self):
        return _NullContext()


class _NullContext:
    def __enter__(self) -> None:
        return None

    def __exit__(self, *_args: object) -> None:
        pass


def test_delete_document(monkeypatch: pytest.MonkeyPatch) -> None:
    pool = FakePool()
    pool.connection_instance = DeleteConnection(True)
    monkeypatch.setattr(db, "pool", pool)

    with TestClient(app) as client:
        response = client.delete(f"/documents/{DOCUMENT_ID}")

    assert response.status_code == 204
    queries = pool.connection_instance.queries
    jobs_update = next(i for i, query in enumerate(queries) if "UPDATE jobs" in query)
    document_delete = next(
        i for i, query in enumerate(queries) if "DELETE FROM documents" in query
    )
    assert jobs_update < document_delete
    assert not any("DELETE FROM jobs" in query for query in queries)
    assert "status IN ('queued', 'running')" in queries[jobs_update]
    assert "stage = 'failed'" in queries[jobs_update]
    assert "error = 'Document deleted'" in queries[jobs_update]
    assert "lease_token = NULL" in queries[jobs_update]
    assert pool.connection_instance.parameters[jobs_update] == ("policy.txt",)


def test_delete_unknown_document_returns_404(monkeypatch: pytest.MonkeyPatch) -> None:
    pool = FakePool()
    pool.connection_instance = DeleteConnection(False)
    monkeypatch.setattr(db, "pool", pool)

    with TestClient(app) as client:
        response = client.delete(f"/documents/{DOCUMENT_ID}")

    assert response.status_code == 404
