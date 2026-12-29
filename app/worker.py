import hashlib
import logging
import time
from typing import Any

from psycopg.rows import dict_row

from app.db import pool
from app.ingestion import chunk, embed, parse


def claim_job() -> dict[str, Any] | None:
    with pool.connection() as connection:
        cursor = connection.cursor(row_factory=dict_row)
        return cursor.execute(
            """
            UPDATE jobs
            SET status = 'running', locked_at = now(), attempts = attempts + 1
            WHERE id = (
                SELECT id FROM jobs
                WHERE status = 'queued'
                   OR (status = 'running' AND locked_at < now() - interval '5 minutes')
                ORDER BY created_at, id
                FOR UPDATE SKIP LOCKED
                LIMIT 1
            )
            RETURNING *
            """
        ).fetchone()


def set_status(job_id: Any, status: str, error: str | None = None) -> None:
    with pool.connection() as connection:
        connection.execute(
            """
            UPDATE jobs
            SET status = %s, stage = %s, error = %s
            WHERE id = %s
            """,
            (status, status, error, job_id),
        )


def set_stage(job_id: Any, stage: str) -> None:
    with pool.connection() as connection:
        connection.execute(
            "UPDATE jobs SET stage = %s WHERE id = %s",
            (stage, job_id),
        )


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
    job_id = job["id"]
    file_name = job["file_name"]
    content = job["content"]
    content_hash = hashlib.sha256(content).hexdigest()

    set_stage(job_id, "deduplicating")
    if _is_duplicate(file_name, content_hash):
        return

    set_stage(job_id, "parsing")
    pages = parse(file_name, content)

    set_stage(job_id, "chunking")
    chunks = chunk(pages)
    if not chunks:
        raise ValueError("Document produced no searchable text")

    set_stage(job_id, "embedding")
    embeddings = embed([item.text for item in chunks])
    if len(embeddings) != len(chunks):
        raise ValueError("Embedding count does not match chunk count")

    set_stage(job_id, "indexing")
    with pool.connection() as connection:
        with connection.transaction():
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
    pool.open()
    try:
        while True:
            job = claim_job()
            if job is None:
                time.sleep(1)
                continue
            try:
                process(job)
                set_status(job["id"], "done")
            except Exception as error:
                logging.exception("job %s failed", job["id"])
                status = "queued" if job["attempts"] < 3 else "failed"
                set_status(job["id"], status, str(error))
    finally:
        pool.close()


if __name__ == "__main__":
    main()