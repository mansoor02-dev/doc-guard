import hashlib
import logging
import time
from threading import Event, Thread
from typing import Any
from uuid import UUID, uuid4

from psycopg.rows import dict_row

from app.db import pool
from app.ingestion import chunk, embed, load_model, parse


LEASE_DURATION_SECONDS = 300
LEASE_RENEW_INTERVAL_SECONDS = 60
MAX_ATTEMPTS = 3
_lease_schema_ready = False


class LostLeaseError(RuntimeError):
    pass


def ensure_lease_schema() -> None:
    global _lease_schema_ready
    if _lease_schema_ready:
        return
    with pool.connection() as connection:
        connection.execute(
            "ALTER TABLE jobs ADD COLUMN IF NOT EXISTS lease_token UUID"
        )
    _lease_schema_ready = True


def _claim_job(job_id: UUID | None = None) -> dict[str, Any] | None:
    ensure_lease_schema()
    lease_token = uuid4()
    with pool.connection() as connection:
        connection.execute(
            """
            UPDATE jobs
            SET status = 'failed',
                stage = 'failed',
                error = COALESCE(error, 'Worker lease expired after maximum attempts.'),
                locked_at = NULL,
                lease_token = NULL
            WHERE attempts >= %s
              AND (
                    status = 'queued'
                    OR (
                        status = 'running'
                        AND (
                            locked_at IS NULL
                            OR locked_at <= clock_timestamp() - (%s * interval '1 second')
                        )
                    )
              )
            """,
            (MAX_ATTEMPTS, LEASE_DURATION_SECONDS),
        )
        cursor = connection.cursor(row_factory=dict_row)
        return cursor.execute(
            """
            WITH candidate AS (
                SELECT id
                FROM jobs
                WHERE attempts < %s
                  AND (
                        status = 'queued'
                        OR (
                            status = 'running'
                            AND (
                                locked_at IS NULL
                                OR locked_at <= clock_timestamp()
                                    - (%s * interval '1 second')
                            )
                        )
                  )
                  AND (%s::uuid IS NULL OR id = %s)
                ORDER BY created_at, id
                FOR UPDATE SKIP LOCKED
                LIMIT 1
            )
            UPDATE jobs AS job
            SET status = 'running',
                stage = CASE WHEN job.status = 'running' THEN 'recovering' ELSE job.stage END,
                locked_at = clock_timestamp(),
                lease_token = %s,
                attempts = job.attempts + 1,
                error = NULL
            FROM candidate
            WHERE job.id = candidate.id
            RETURNING *
            """,
            (
                MAX_ATTEMPTS,
                LEASE_DURATION_SECONDS,
                job_id,
                job_id,
                lease_token,
            ),
        ).fetchone()


def claim_job() -> dict[str, Any] | None:
    return _claim_job()


def _owned_update(
    job_id: Any,
    lease_token: UUID,
    *,
    stage: str | None = None,
    status: str | None = None,
    error: str | None = None,
) -> bool:
    if status is not None:
        query = """
            UPDATE jobs
            SET status = %s,
                stage = %s,
                error = %s,
                locked_at = NULL,
                lease_token = NULL
            WHERE id = %s
              AND status = 'running'
              AND lease_token = %s
              AND locked_at > clock_timestamp() - (%s * interval '1 second')
              AND (%s <> 'queued' OR attempts < %s)
        """
        parameters = (
            status,
            status,
            error,
            job_id,
            lease_token,
            LEASE_DURATION_SECONDS,
            status,
            MAX_ATTEMPTS,
        )
    else:
        query = """
            UPDATE jobs
            SET stage = %s, locked_at = clock_timestamp()
            WHERE id = %s
              AND status = 'running'
              AND lease_token = %s
              AND locked_at > clock_timestamp() - (%s * interval '1 second')
        """
        parameters = (stage, job_id, lease_token, LEASE_DURATION_SECONDS)

    with pool.connection() as connection:
        result = connection.execute(query, parameters)
    return result.rowcount == 1


def set_status(
    job_id: Any,
    status: str,
    error: str | None = None,
    lease_token: UUID | None = None,
) -> bool:
    if lease_token is None:
        return False
    if status not in {"queued", "done", "failed"}:
        raise ValueError(f"Invalid terminal job status: {status}")
    return _owned_update(
        job_id,
        lease_token,
        status=status,
        error=error,
    )


def set_stage(job_id: Any, stage: str, lease_token: UUID) -> bool:
    return _owned_update(job_id, lease_token, stage=stage)


def renew_lease(job_id: Any, lease_token: UUID) -> bool:
    with pool.connection() as connection:
        result = connection.execute(
            """
            UPDATE jobs
            SET locked_at = clock_timestamp()
            WHERE id = %s
              AND status = 'running'
              AND lease_token = %s
              AND locked_at > clock_timestamp() - (%s * interval '1 second')
            """,
            (job_id, lease_token, LEASE_DURATION_SECONDS),
        )
    return result.rowcount == 1


class _LeaseRenewer:
    def __init__(self, job_id: Any, lease_token: UUID) -> None:
        self.job_id = job_id
        self.lease_token = lease_token
        self._stop = Event()
        self._lost = Event()
        self._thread = Thread(target=self._run, daemon=True)

    def __enter__(self) -> "_LeaseRenewer":
        self._thread.start()
        return self

    def __exit__(self, *_: object) -> None:
        self._stop.set()
        self._thread.join()

    def _run(self) -> None:
        while not self._stop.wait(LEASE_RENEW_INTERVAL_SECONDS):
            try:
                if not renew_lease(self.job_id, self.lease_token):
                    self._lost.set()
                    return
            except Exception:
                logging.exception("Could not renew lease for job %s", self.job_id)

    def ensure_owned(self) -> None:
        if self._lost.is_set():
            raise LostLeaseError(f"Lease for job {self.job_id} is no longer active")


def _vector_text(values: list[float]) -> str:
    if len(values) != 384:
        raise ValueError(f"Expected 384 embedding dimensions, received {len(values)}")
    return "[" + ",".join(str(value) for value in values) + "]"


def _is_duplicate(file_name: str, content_hash: str) -> bool:
    with pool.connection() as connection:
        row = connection.execute(
            "SELECT content_hash FROM documents WHERE name = %s",
            (file_name,),
        ).fetchone()
    return row is not None and row[0] == content_hash


def process(job: dict[str, Any]) -> None:
    managed_here = "lease_token" not in job or job["lease_token"] is None
    if managed_here:
        claimed_job = _claim_job(job["id"])
        if claimed_job is None:
            raise LostLeaseError(f"Job {job['id']} could not be claimed")
        job = claimed_job

    lease_token = job["lease_token"]
    try:
        with _LeaseRenewer(job["id"], lease_token) as renewer:
            _process_owned(job, renewer)
            renewer.ensure_owned()
    except Exception as error:
        if managed_here:
            set_status(job["id"], "failed", str(error), lease_token)
        raise

    if managed_here and not set_status(job["id"], "done", lease_token=lease_token):
        raise LostLeaseError(f"Lease for job {job['id']} was lost before completion")


def _process_owned(job: dict[str, Any], renewer: _LeaseRenewer) -> None:
    job_id = job["id"]
    file_name = job["file_name"]
    content = job["content"]
    content_hash = hashlib.sha256(content).hexdigest()
    lease_token = job["lease_token"]

    renewer.ensure_owned()
    if not set_stage(job_id, "deduplicating", lease_token):
        raise LostLeaseError(f"Lease for job {job_id} is no longer active")
    if _is_duplicate(file_name, content_hash):
        return

    if not set_stage(job_id, "parsing", lease_token):
        raise LostLeaseError(f"Lease for job {job_id} is no longer active")
    pages = parse(file_name, content)

    if not set_stage(job_id, "chunking", lease_token):
        raise LostLeaseError(f"Lease for job {job_id} is no longer active")
    chunks = chunk(pages)
    if not chunks:
        raise ValueError("Document produced no searchable text")

    if not set_stage(job_id, "embedding", lease_token):
        raise LostLeaseError(f"Lease for job {job_id} is no longer active")
    embeddings = embed([item.text for item in chunks])
    renewer.ensure_owned()
    if len(embeddings) != len(chunks):
        raise ValueError("Embedding count does not match chunk count")

    if not set_stage(job_id, "indexing", lease_token):
        raise LostLeaseError(f"Lease for job {job_id} is no longer active")
    with pool.connection() as connection:
        with connection.transaction():
            owner = connection.execute(
                """
                SELECT id
                FROM jobs
                WHERE id = %s
                  AND status = 'running'
                  AND lease_token = %s
                  AND locked_at > clock_timestamp() - (%s * interval '1 second')
                FOR UPDATE
                """,
                (job_id, lease_token, LEASE_DURATION_SECONDS),
            ).fetchone()
            if owner is None:
                raise LostLeaseError(f"Lease for job {job_id} is no longer active")

            connection.execute(
                "SELECT pg_advisory_xact_lock(hashtext(%s)::bigint)",
                (content_hash,),
            )
            duplicate = connection.execute(
                """
                SELECT id
                FROM documents
                WHERE content_hash = %s AND name <> %s
                """,
                (content_hash, file_name),
            ).fetchone()
            if duplicate is not None:
                return

            existing = connection.execute(
                """
                SELECT id, version, content_hash
                FROM documents
                WHERE name = %s
                FOR UPDATE
                """,
                (file_name,),
            ).fetchone()

            if existing is None:
                document_id, version = connection.execute(
                    """
                    INSERT INTO documents (name, version, content_hash)
                    VALUES (%s, 1, %s)
                    RETURNING id, version
                    """,
                    (file_name, content_hash),
                ).fetchone()
            else:
                document_id, current_version, existing_hash = existing
                if existing_hash == content_hash:
                    return

                version = (current_version or 0) + 1
                connection.execute(
                    """
                    UPDATE documents
                    SET version = %s, content_hash = %s
                    WHERE id = %s
                    """,
                    (version, content_hash, document_id),
                )
                connection.execute(
                    "DELETE FROM chunks WHERE document_id = %s",
                    (document_id,),
                )

            with connection.cursor() as cursor:
                cursor.executemany(
                    """
                    INSERT INTO chunks
                        (document_id, version, chunk_index, page, text, embedding)
                    VALUES (%s, %s, %s, %s, %s, %s::vector)
                    """,
                    [
                        (
                            document_id,
                            version,
                            index,
                            item.page_number,
                            item.text,
                            _vector_text(embeddings[index]),
                        )
                        for index, item in enumerate(chunks)
                    ],
                )


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    logging.info("worker started")
    logging.info("Loading embedding model")
    load_model()
    logging.info("Embedding model loaded")
    pool.open()
    try:
        ensure_lease_schema()
        while True:
            job = claim_job()
            if job is None:
                time.sleep(1)
                continue
            try:
                process(job)
                if not set_status(
                    job["id"],
                    "done",
                    lease_token=job["lease_token"],
                ):
                    logging.warning("Could not complete job %s: lease lost", job["id"])
            except LostLeaseError:
                logging.warning("Lost lease while processing job %s", job["id"])
            except Exception as error:
                logging.exception("job %s failed", job["id"])
                status = "queued" if job["attempts"] < MAX_ATTEMPTS else "failed"
                set_status(job["id"], status, str(error), job["lease_token"])
    finally:
        pool.close()


if __name__ == "__main__":
    main()