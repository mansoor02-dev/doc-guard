import hashlib
import json
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, File, HTTPException, UploadFile, status
from fastapi.responses import Response, StreamingResponse

from app import db


router = APIRouter()
SUPPORTED_EXTENSIONS = {".pdf", ".md", ".txt"}
POLL_INTERVAL_SECONDS = 1
MAX_UPLOAD_SIZE_BYTES = 10 * 1024 * 1024

@router.post("/documents", status_code=status.HTTP_202_ACCEPTED)
def upload_document(file: Annotated[UploadFile, File()]) -> dict[str, str]:
    file_name = file.filename
    if file_name is None or Path(file_name).suffix.lower() not in SUPPORTED_EXTENSIONS:
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail="Only .pdf, .md, and .txt files are supported",
        )

    content = file.file.read()
    if len(content) > MAX_UPLOAD_SIZE_BYTES:
        raise HTTPException(
            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
            detail="File size exceeds 10 MB",
        )
    
    with db.pool.connection() as connection:
        content_hash = hashlib.sha256(content).hexdigest()
        duplicate = connection.execute(
            """
            SELECT name
            FROM documents
            WHERE content_hash = %s AND name <> %s
            """,
            (content_hash, file_name),
        ).fetchone()
        if duplicate is not None:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=f"Identical content already exists as '{duplicate[0]}'",
            )

        row = connection.execute(
            """
            INSERT INTO jobs (file_name, content, status)
            VALUES (%s, %s, 'queued')
            RETURNING id
            """,
            (file_name, content),
        ).fetchone()

    return {"job_id": str(row[0])}


@router.get("/documents")
def list_documents() -> list[dict[str, str | int | None]]:
    with db.pool.connection() as connection:
        rows = connection.execute(
            """
            SELECT id, name, version, content_hash
            FROM documents
            ORDER BY id
            """
        ).fetchall()

    return [
        {
            "id": str(row[0]),
            "name": row[1],
            "version": row[2],
            "content_hash": row[3],
        }
        for row in rows
    ]


@router.delete(
    "/documents/{document_id}",
    status_code=status.HTTP_204_NO_CONTENT,
)
def delete_document(document_id: UUID) -> Response:
    with db.pool.connection() as connection:
        document = connection.execute(
            "SELECT name FROM documents WHERE id = %s",
            (document_id,),
        ).fetchone()

        if document is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Document not found",
            )

        with connection.transaction():
            connection.execute(
                """
                UPDATE jobs
                SET status = 'failed',
                    stage = 'failed',
                    error = 'Document deleted',
                    lease_token = NULL
                WHERE file_name = %s
                  AND status IN ('queued', 'running')
                """,
                (document[0],),
            )
            connection.execute(
                "DELETE FROM documents WHERE id = %s",
                (document_id,),
            )

    return Response(status_code=status.HTTP_204_NO_CONTENT)


def _get_job_state(job_id: UUID) -> tuple[str | None, str, str | None] | None:
    with db.pool.connection() as connection:
        return connection.execute(
            "SELECT stage, status, error FROM jobs WHERE id = %s",
            (job_id,),
        ).fetchone()


def _job_stage_events(
    job_id: UUID,
    initial_state: tuple[str | None, str, str | None],
) -> Iterator[str]:
    state: tuple[str | None, str, str | None] | None = initial_state
    last_stage: str | None = None
    has_emitted_stage = False

    while state is not None:
        stage, job_status, error = state
        if not has_emitted_stage or stage != last_stage:
            yield f"data: {stage or ''}\n\n"
            last_stage = stage
            has_emitted_stage = True

        if job_status in {"done", "failed"}:
            if job_status == "failed":
                payload = json.dumps(
                    {"error": error or "Document ingestion failed."},
                    ensure_ascii=False,
                )
                yield f"event: ingestion-error\ndata: {payload}\n\n"
            return

        time.sleep(POLL_INTERVAL_SECONDS)
        state = _get_job_state(job_id)


@router.get("/jobs/{job_id}/events")
def job_events(job_id: UUID) -> StreamingResponse:
    state = _get_job_state(job_id)
    if state is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Job not found",
        )

    return StreamingResponse(
        _job_stage_events(job_id, state),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache"},
    )
