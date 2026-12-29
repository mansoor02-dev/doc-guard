from concurrent.futures import ThreadPoolExecutor
from importlib import import_module
from threading import Barrier
from time import sleep
from uuid import UUID, uuid4

import pytest
from psycopg import connect
from psycopg_pool import ConnectionPool

from app import db, worker
from app.config import settings


@pytest.fixture
def worker_pool(monkeypatch: pytest.MonkeyPatch):
    test_pool = ConnectionPool(conninfo=settings.database_url, open=False)
    monkeypatch.setattr(db, "pool", test_pool)
    monkeypatch.setattr(worker, "pool", test_pool)
    test_pool.open()
    worker.ensure_lease_schema()
    try:
        yield test_pool
    finally:
        test_pool.close()


def _insert_job(
    pool: ConnectionPool,
    file_name: str,
    content: bytes,
) -> UUID:
    with pool.connection() as connection:
        return connection.execute(
            """
            INSERT INTO jobs (file_name, content)
            VALUES (%s, %s)
            RETURNING id
            """,
            (file_name, content),
        ).fetchone()[0]


def _job_state(pool: ConnectionPool, job_id: UUID) -> tuple:
    with pool.connection() as connection:
        return connection.execute(
            """
            SELECT status, stage, attempts, locked_at, lease_token
            FROM jobs
            WHERE id = %s
            """,
            (job_id,),
        ).fetchone()


def test_process_deduplicates_and_replaces_document_version(
    monkeypatch: pytest.MonkeyPatch,
    worker_pool: ConnectionPool,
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
    monkeypatch.setattr(
        retrieval,
        "embed",
        lambda texts: [[1.0] + [0.0] * 383 for _ in texts],
    )

    jobs = [
        (first_content, _insert_job(worker_pool, file_name, first_content)),
        (first_content, _insert_job(worker_pool, file_name, first_content)),
        (updated_content, _insert_job(worker_pool, file_name, updated_content)),
    ]
    try:
        for content, job_id in jobs:
            worker.process(
                {"id": job_id, "file_name": file_name, "content": content}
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
        assert all(
            _job_state(worker_pool, job_id)[0] == "done"
            for _, job_id in jobs
        )
    finally:
        with connect(settings.database_url) as connection:
            connection.execute(
                "DELETE FROM jobs WHERE id = ANY(%s)",
                ([job_id for _, job_id in jobs],),
            )
            connection.execute("DELETE FROM documents WHERE name = %s", (file_name,))


def test_claim_and_complete_normal_job(worker_pool: ConnectionPool) -> None:
    job_id = _insert_job(
        worker_pool,
        f"worker-normal-{uuid4()}.txt",
        b"Normal worker test.",
    )
    try:
        job = worker._claim_job(job_id)
        assert job is not None
        assert job["attempts"] == 1
        assert job["lease_token"] is not None
        assert worker.set_status(job_id, "done", lease_token=job["lease_token"])
        assert _job_state(worker_pool, job_id)[:3] == ("done", "done", 1)
    finally:
        with worker_pool.connection() as connection:
            connection.execute("DELETE FROM jobs WHERE id = %s", (job_id,))


def test_claim_recovers_expired_job_with_new_lease(worker_pool: ConnectionPool) -> None:
    job_id = _insert_job(
        worker_pool,
        f"worker-expired-{uuid4()}.txt",
        b"Expired lease test.",
    )
    old_token = uuid4()
    try:
        with worker_pool.connection() as connection:
            connection.execute(
                """
                UPDATE jobs
                SET status = 'running',
                    stage = 'embedding',
                    attempts = 1,
                    locked_at = clock_timestamp() - interval '10 minutes',
                    lease_token = %s
                WHERE id = %s
                """,
                (old_token, job_id),
            )

        recovered = worker._claim_job(job_id)
        assert recovered is not None
        assert recovered["attempts"] == 2
        assert recovered["lease_token"] != old_token
        assert recovered["stage"] == "recovering"
        assert worker.set_status(
            job_id,
            "done",
            lease_token=recovered["lease_token"],
        )
    finally:
        with worker_pool.connection() as connection:
            connection.execute("DELETE FROM jobs WHERE id = %s", (job_id,))


def test_two_workers_cannot_claim_same_job(worker_pool: ConnectionPool) -> None:
    job_id = _insert_job(
        worker_pool,
        f"worker-race-{uuid4()}.txt",
        b"Competing claim test.",
    )
    barrier = Barrier(2)

    def try_claim():
        barrier.wait()
        return worker._claim_job(job_id)

    try:
        with ThreadPoolExecutor(max_workers=2) as executor:
            claims = list(executor.map(lambda _: try_claim(), range(2)))

        assert sum(claim is not None for claim in claims) == 1
        assert _job_state(worker_pool, job_id)[2] == 1
    finally:
        with worker_pool.connection() as connection:
            connection.execute("DELETE FROM jobs WHERE id = %s", (job_id,))


def test_lease_is_renewed_during_long_processing(
    monkeypatch: pytest.MonkeyPatch,
    worker_pool: ConnectionPool,
) -> None:
    monkeypatch.setattr(worker, "LEASE_DURATION_SECONDS", 1)
    monkeypatch.setattr(worker, "LEASE_RENEW_INTERVAL_SECONDS", 0.02)
    file_name = f"worker-renew-{uuid4()}.txt"
    job_id = _insert_job(
        worker_pool,
        file_name,
        b"Long processing lease renewal test.",
    )
    job = worker._claim_job(job_id)
    assert job is not None
    heartbeat_seen = False

    def slow_embed(texts: list[str]) -> list[list[float]]:
        nonlocal heartbeat_seen
        before = _job_state(worker_pool, job_id)[3]
        sleep(0.1)
        after = _job_state(worker_pool, job_id)[3]
        heartbeat_seen = after > before
        return [[1.0] + [0.0] * 383 for _ in texts]

    monkeypatch.setattr(worker, "embed", slow_embed)
    try:
        worker.process(job)
        assert heartbeat_seen
        assert worker.set_status(job_id, "done", lease_token=job["lease_token"])
    finally:
        with worker_pool.connection() as connection:
            connection.execute("DELETE FROM jobs WHERE id = %s", (job_id,))
            connection.execute("DELETE FROM documents WHERE name = %s", (file_name,))


def test_stale_worker_cannot_complete_or_overwrite_successful_job(
    monkeypatch: pytest.MonkeyPatch,
    worker_pool: ConnectionPool,
) -> None:
    retrieval = import_module("app.retrieval.search")
    file_name = f"worker-stale-{uuid4()}.txt"
    content = b"New worker result must remain current."
    job_id = _insert_job(worker_pool, file_name, content)
    old_worker = worker._claim_job(job_id)
    assert old_worker is not None

    with worker_pool.connection() as connection:
        connection.execute(
            """
            UPDATE jobs
            SET locked_at = clock_timestamp() - interval '10 minutes'
            WHERE id = %s
            """,
            (job_id,),
        )
    new_worker = worker._claim_job(job_id)
    assert new_worker is not None
    assert new_worker["lease_token"] != old_worker["lease_token"]
    monkeypatch.setattr(
        worker,
        "embed",
        lambda texts: [[1.0] + [0.0] * 383 for _ in texts],
    )
    monkeypatch.setattr(
        retrieval,
        "embed",
        lambda texts: [[1.0] + [0.0] * 383 for _ in texts],
    )

    try:
        worker.process(new_worker)
        assert worker.set_status(
            job_id,
            "done",
            lease_token=new_worker["lease_token"],
        )
        assert not worker.set_status(
            job_id,
            "failed",
            "stale failure",
            old_worker["lease_token"],
        )
        old_worker["content"] = b"Stale content must not replace the new result."
        with pytest.raises(worker.LostLeaseError):
            worker.process(old_worker)

        with connect(settings.database_url) as connection:
            document = connection.execute(
                "SELECT id, version FROM documents WHERE name = %s",
                (file_name,),
            ).fetchone()
            chunk = connection.execute(
                "SELECT text FROM chunks WHERE document_id = %s",
                (document[0],),
            ).fetchone()

        assert _job_state(worker_pool, job_id)[:3] == ("done", "done", 2)
        assert document[1] == 1
        assert chunk == (content.decode(),)
    finally:
        with worker_pool.connection() as connection:
            connection.execute("DELETE FROM jobs WHERE id = %s", (job_id,))
            connection.execute("DELETE FROM documents WHERE name = %s", (file_name,))


def test_retry_limit_is_three_claims(worker_pool: ConnectionPool) -> None:
    job_id = _insert_job(
        worker_pool,
        f"worker-retries-{uuid4()}.txt",
        b"Retry limit test.",
    )
    try:
        for attempt in range(1, worker.MAX_ATTEMPTS + 1):
            job = worker._claim_job(job_id)
            assert job is not None
            assert job["attempts"] == attempt
            if attempt < worker.MAX_ATTEMPTS:
                assert worker.set_status(
                    job_id,
                    "queued",
                    lease_token=job["lease_token"],
                )
            else:
                assert not worker.set_status(
                    job_id,
                    "queued",
                    lease_token=job["lease_token"],
                )
                with worker_pool.connection() as connection:
                    connection.execute(
                        """
                        UPDATE jobs
                        SET locked_at = clock_timestamp() - interval '10 minutes'
                        WHERE id = %s
                        """,
                        (job_id,),
                    )
        assert worker._claim_job(job_id) is None
        assert _job_state(worker_pool, job_id)[:3] == (
            "failed",
            "failed",
            worker.MAX_ATTEMPTS,
        )
    finally:
        with worker_pool.connection() as connection:
            connection.execute("DELETE FROM jobs WHERE id = %s", (job_id,))
