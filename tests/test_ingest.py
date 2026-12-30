import sys
from contextlib import contextmanager
from hashlib import sha256
from types import SimpleNamespace
from uuid import UUID

import pytest

from app import worker
from app.ingestion import pipeline


JOB_ID = UUID("00000000-0000-0000-0000-000000000001")
DOCUMENT_ID = UUID("00000000-0000-0000-0000-000000000002")
LEASE = UUID("00000000-0000-0000-0000-000000000003")


def test_load_model_passes_hf_token_and_uses_cache(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[str, str | None]] = []

    def fake_sentence_transformer(
        model_name: str,
        *,
        token: str | None,
    ) -> object:
        calls.append((model_name, token))
        return object()

    pipeline._load_embedding_model.cache_clear()
    monkeypatch.setattr(pipeline.settings, "hf_token", "test-token")
    monkeypatch.setitem(
        sys.modules,
        "sentence_transformers",
        SimpleNamespace(SentenceTransformer=fake_sentence_transformer),
    )
    try:
        pipeline.load_model()
        pipeline.load_model()
    finally:
        pipeline._load_embedding_model.cache_clear()

    assert calls == [(pipeline.EMBEDDING_MODEL, "test-token")]


class RenewedLease:
    def ensure_owned(self) -> None:
        pass


def test_duplicate_upload_is_not_reprocessed(monkeypatch: pytest.MonkeyPatch) -> None:
    job = {
        "id": JOB_ID,
        "file_name": "policy.txt",
        "content": b"same content",
        "lease_token": LEASE,
    }
    monkeypatch.setattr(worker, "_is_duplicate", lambda _name, _hash: True)
    monkeypatch.setattr(worker, "set_stage", lambda *_args: True)
    monkeypatch.setattr(
        worker,
        "embed",
        lambda _texts: pytest.fail("Duplicate upload must not be embedded"),
    )

    worker._process_owned(job, RenewedLease())


class FakeCursor:
    def __init__(self, connection: "FakeConnection") -> None:
        self.connection = connection

    def __enter__(self) -> "FakeCursor":
        return self

    def __exit__(self, *_args: object) -> None:
        pass

    def executemany(self, _query: str, parameters: list[tuple]) -> None:
        self.connection.executed_chunks = parameters


class FakeConnection:
    def __init__(self) -> None:
        self.existing_hash = sha256(b"old content").hexdigest()
        self.duplicate_hash = False
        self.owner_exists = True
        self.queries: list[str] = []
        self.executed_chunks: list[tuple] = []
        self.updates: list[tuple] = []

    def transaction(self):
        return _NullContext()

    def cursor(self) -> FakeCursor:
        return FakeCursor(self)

    def execute(self, query: str, parameters: tuple):
        self.queries.append(query)
        if "FROM jobs" in query:
            result = (JOB_ID,) if self.owner_exists else None
            return SimpleNamespace(fetchone=lambda: result)
        if "pg_advisory_xact_lock" in query:
            return SimpleNamespace(fetchone=lambda: None)
        if "content_hash = %s AND name <>" in query:
            result = (DOCUMENT_ID,) if self.duplicate_hash else None
            return SimpleNamespace(fetchone=lambda: result)
        if "FROM documents" in query:
            return SimpleNamespace(
                fetchone=lambda: (
                    DOCUMENT_ID,
                    1,
                    self.existing_hash,
                )
            )
        if "UPDATE documents" in query:
            self.updates.append(parameters)
        return SimpleNamespace(fetchone=lambda: None)


class _NullContext:
    def __enter__(self) -> None:
        return None

    def __exit__(self, *_args: object) -> None:
        pass


class FakePool:
    def __init__(self) -> None:
        self.connection_instance = FakeConnection()

    @contextmanager
    def connection(self):
        yield self.connection_instance


def test_new_version_replaces_document_and_chunks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pool = FakePool()
    new_content = b"new content"
    job = {
        "id": JOB_ID,
        "file_name": "policy.txt",
        "content": new_content,
        "lease_token": LEASE,
    }
    monkeypatch.setattr(worker, "pool", pool)
    monkeypatch.setattr(worker, "set_stage", lambda *_args: True)
    monkeypatch.setattr(worker, "_is_duplicate", lambda _name, _hash: False)
    monkeypatch.setattr(
        worker,
        "parse",
        lambda _name, _content: [SimpleNamespace(text="new content", page_number=1)],
    )
    monkeypatch.setattr(
        worker,
        "chunk",
        lambda _pages: [SimpleNamespace(text="new content", page_number=1)],
    )
    monkeypatch.setattr(
        worker,
        "embed",
        lambda _texts: [[1.0] + [0.0] * 383],
    )

    worker._process_owned(job, RenewedLease())

    assert pool.connection_instance.updates
    assert pool.connection_instance.updates[0][0] == 2
    assert pool.connection_instance.updates[0][1] == sha256(new_content).hexdigest()
    assert pool.connection_instance.executed_chunks[0][0] == DOCUMENT_ID
    assert pool.connection_instance.executed_chunks[0][1] == 2


def _process_with_stubs(
    monkeypatch: pytest.MonkeyPatch,
    pool: FakePool,
) -> dict[str, object]:
    content = b"new content"
    job = {
        "id": JOB_ID,
        "file_name": "policy.txt",
        "content": content,
        "lease_token": LEASE,
    }
    monkeypatch.setattr(worker, "pool", pool)
    monkeypatch.setattr(worker, "set_stage", lambda *_args: True)
    monkeypatch.setattr(worker, "_is_duplicate", lambda _name, _hash: False)
    monkeypatch.setattr(
        worker,
        "parse",
        lambda _name, _content: [SimpleNamespace(text="new content", page_number=1)],
    )
    monkeypatch.setattr(
        worker,
        "chunk",
        lambda _pages: [SimpleNamespace(text="new content", page_number=1)],
    )
    monkeypatch.setattr(
        worker,
        "embed",
        lambda _texts: [[1.0] + [0.0] * 383],
    )
    return job


def test_indexing_skips_content_already_stored_under_another_name(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pool = FakePool()
    pool.connection_instance.duplicate_hash = True
    job = _process_with_stubs(monkeypatch, pool)

    worker._process_owned(job, RenewedLease())

    queries = pool.connection_instance.queries
    advisory_lock = next(
        i for i, query in enumerate(queries) if "pg_advisory_xact_lock" in query
    )
    duplicate_check = next(
        i for i, query in enumerate(queries) if "content_hash = %s AND name <>" in query
    )
    assert advisory_lock < duplicate_check
    assert pool.connection_instance.updates == []
    assert pool.connection_instance.executed_chunks == []


def test_deleted_job_ownership_prevents_indexing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pool = FakePool()
    pool.connection_instance.owner_exists = False
    job = _process_with_stubs(monkeypatch, pool)

    with pytest.raises(worker.LostLeaseError):
        worker._process_owned(job, RenewedLease())

    assert not any(
        "pg_advisory_xact_lock" in query
        for query in pool.connection_instance.queries
    )
    assert pool.connection_instance.executed_chunks == []
