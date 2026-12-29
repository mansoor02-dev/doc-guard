import time
from collections.abc import Iterator
from pathlib import Path
from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, File, HTTPException, UploadFile, status
from fastapi.responses import StreamingResponse

from app import db


router = APIRouter()
SUPPORTED_EXTENSIONS = {".pdf", ".md", ".txt"}
POLL_INTERVAL_SECONDS = 1


@router.post("/documents", status_code=status.HTTP_202_ACCEPTED)
def upload_document(file: Annotated[UploadFile, File()]) -> dict[str, str]:
    file_name = file.filename
    if file_name is None or Path(file_name).suffix.lower() not in SUPPORTED_EXTENSIONS:
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail="Only .pdf, .md, and .txt files are supported",
        )

    content = file.file.read()
    with db.pool.connection() as connection:
        row = connection.execute(
            """
            INSERT INTO jobs (file_name, content, status)
            VALUES (%s, %s, 'queued')
            RETURNING id
            """,
            (file_name, content),
        ).fetchone()

    return {"job_id": str(row[0])}


def _get_job_state(job_id: UUID) -> tuple[str | None, str] | None:
    with db.pool.connection() as connection:
        return connection.execute(
            "SELECT stage, status FROM jobs WHERE id = %s",
            (job_id,),
        ).fetchone()


def _job_stage_events(
    job_id: UUID,
    initial_state: tuple[str | None, str],
) -> Iterator[str]:
    state: tuple[str | None, str] | None = initial_state
    last_stage: str | None = None
    has_emitted_stage = False

    while state is not None:
        stage, job_status = state
        if not has_emitted_stage or stage != last_stage:
            yield f"data: {stage or ''}\n\n"
            last_stage = stage
            has_emitted_stage = True

        if job_status in {"done", "failed"}:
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
