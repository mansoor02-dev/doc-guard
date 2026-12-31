import sys
from contextlib import contextmanager
from hashlib import sha256
from io import BytesIO
from types import SimpleNamespace
from uuid import UUID

import pytest
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

from app import worker
from app.ingestion import pipeline


JOB_ID = UUID("00000000-0000-0000-0000-000000000001")
DOCUMENT_ID = UUID("00000000-0000-0000-0000-000000000002")
LEASE = UUID("00000000-0000-0000-0000-000000000003")


def _pdf_with_text(text: str) -> bytes:
    writer = PdfWriter()
    page = writer.add_blank_page(width=612, height=792)
    font = DictionaryObject(
        {
            NameObject("/Type"): NameObject("/Font"),
            NameObject("/Subtype"): NameObject("/Type1"),
            NameObject("/BaseFont"): NameObject("/Helvetica"),
        }
    )
    page[NameObject("/Resources")] = DictionaryObject(
        {
            NameObject("/Font"): DictionaryObject(
                {NameObject("/F1"): writer._add_object(font)}
            )
        }
    )
    stream = DecodedStreamObject()
    stream.set_data(f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET".encode())
    page[NameObject("/Contents")] = writer._add_object(stream)
    output = BytesIO()
    writer.write(output)
    return output.getvalue()


@pytest.mark.parametrize(
    ("file_name", "content", "expected_text"),
    [
        (
            "policy.md",
            b"# Policy\nKeep records for 30 days.",
            "# Policy\nKeep records for 30 days.",
        ),
        ("policy.txt", b"Keep records for 30 days.", "Keep records for 30 days."),
        (
            "policy.pdf",
            _pdf_with_text("Keep records for 30 days."),
            "Keep records for 30 days.",
        ),
    ],
)
def test_parse_supported_document_formats(
    file_name: str,
    content: bytes,
    expected_text: str,
) -> None:
    pages = pipeline.parse(file_name, content)

    assert len(pages) == 1
    assert pages[0].page_number == 1
    assert expected_text in pages[0].text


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
    assert any(
        "DELETE FROM chunks WHERE document_id = %s" in query
        for query in pool.connection_instance.queries
    )
    assert pool.connection_instance.executed_chunks[0][0] == DOCUMENT_ID
    assert pool.connection_instance.executed_chunks[0][1] == 2


@pytest.mark.parametrize("should_fail", [False, True])
def test_process_records_terminal_job_status(
    monkeypatch: pytest.MonkeyPatch,
    should_fail: bool,
) -> None:
    job = {"id": JOB_ID, "lease_token": LEASE}
    statuses: list[tuple[str, str | None, UUID | None]] = []

    class ContextLease:
        def __enter__(self) -> "ContextLease":
            return self

        def __exit__(self, *_args: object) -> None:
            pass

        def ensure_owned(self) -> None:
            pass

    def process_owned(_job: dict[str, object], _lease: object) -> None:
        if should_fail:
            raise ValueError("parse failed")

    def record_status(
        _job_id: UUID,
        status: str,
        error: str | None = None,
        lease_token: UUID | None = None,
    ) -> bool:
        statuses.append((status, error, lease_token))
        return True

    monkeypatch.setattr(worker, "_claim_job", lambda _job_id: job)
    monkeypatch.setattr(worker, "_LeaseRenewer", lambda *_args: ContextLease())
    monkeypatch.setattr(worker, "_process_owned", process_owned)
    monkeypatch.setattr(worker, "set_status", record_status)

    if should_fail:
        with pytest.raises(ValueError, match="parse failed"):
            worker.process({"id": JOB_ID})
    else:
        worker.process({"id": JOB_ID})

    assert statuses == [
        (
            "failed" if should_fail else "done",
            "parse failed" if should_fail else None,
            LEASE,
        )
    ]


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
