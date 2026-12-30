#!/usr/bin/env python3
"""Small interactive CLI for the DocGuard API. Uses only the Python standard library."""

from __future__ import annotations

import json
import mimetypes
import os
import sys
import uuid
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


BASE_URL = os.getenv("DOCGUARD_URL", "http://localhost:8000").rstrip("/")
TIMEOUT_SECONDS = 3600


def request_json(method: str, path: str, payload: dict | None = None) -> object:
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    headers = {"Accept": "application/json"}
    if data is not None:
        headers["Content-Type"] = "application/json"

    request = Request(BASE_URL + path, data=data, headers=headers, method=method)
    try:
        with urlopen(request, timeout=TIMEOUT_SECONDS) as response:
            body = response.read()
            return json.loads(body.decode("utf-8")) if body else None
    except HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"API returned HTTP {exc.code}: {detail}") from exc
    except URLError as exc:
        raise RuntimeError(f"Cannot reach DocGuard at {BASE_URL}: {exc}") from exc


def upload_file(path: Path) -> str:
    boundary = uuid.uuid4().hex
    filename = path.name.replace('"', "_")
    content_type = mimetypes.guess_type(filename)[0] or "application/octet-stream"

    # Read once and send as multipart/form-data, matching POST /documents.
    content = path.read_bytes()
    body = (
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="file"; filename="{filename}"\r\n'
        f"Content-Type: {content_type}\r\n\r\n"
    ).encode("utf-8") + content + f"\r\n--{boundary}--\r\n".encode("ascii")

    request = Request(
        BASE_URL + "/documents",
        data=body,
        headers={
            "Content-Type": f"multipart/form-data; boundary={boundary}",
            "Accept": "application/json",
        },
        method="POST",
    )
    try:
        with urlopen(request, timeout=TIMEOUT_SECONDS) as response:
            result = json.loads(response.read().decode("utf-8"))
    except HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"Upload failed (HTTP {exc.code}): {detail}") from exc
    except URLError as exc:
        raise RuntimeError(f"Cannot reach DocGuard at {BASE_URL}: {exc}") from exc

    job_id = result.get("job_id") if isinstance(result, dict) else None
    if not job_id:
        raise RuntimeError(f"Upload response did not contain job_id: {result}")
    return str(job_id)


def wait_for_ingestion(job_id: str) -> None:
    print(f"\nWaiting for ingestion job {job_id} ...")
    request = Request(
        f"{BASE_URL}/jobs/{job_id}/events",
        headers={"Accept": "text/event-stream"},
    )

    event_name = "message"
    data_lines: list[str] = []
    failed_message: str | None = None

    try:
        with urlopen(request, timeout=TIMEOUT_SECONDS) as response:
            for raw_line in response:
                line = raw_line.decode("utf-8", errors="replace").rstrip("\r\n")

                if line.startswith("event:"):
                    event_name = line[6:].strip()
                elif line.startswith("data:"):
                    data_lines.append(line[5:].lstrip())
                elif line == "":
                    data = "\n".join(data_lines)
                    if event_name == "ingestion-error":
                        try:
                            failed_message = json.loads(data).get("error", data)
                        except json.JSONDecodeError:
                            failed_message = data
                    elif data:
                        print(f"  • {data}")

                    event_name = "message"
                    data_lines.clear()
    except HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"Could not monitor ingestion (HTTP {exc.code}): {detail}") from exc
    except URLError as exc:
        raise RuntimeError(f"Could not monitor ingestion: {exc}") from exc

    if failed_message:
        raise RuntimeError(f"Ingestion failed: {failed_message}")

    # The DocGuard SSE endpoint closes only when the job reaches done or failed.
    print("Ingestion job finished.")


def print_document_row(filename: str) -> None:
    documents = request_json("GET", "/documents")
    if not isinstance(documents, list):
        print("Unexpected /documents response:", documents)
        return

    matches = [row for row in documents if row.get("name") == filename]
    if not matches:
        print("Document was not found in the indexed document list.")
        return

    row = matches[-1]
    print("\nIndexed document row")
    print("-" * 72)
    print(f"{'ID':<16} {row.get('id')}")
    print(f"{'Name':<16} {row.get('name')}")
    print(f"{'Version':<16} {row.get('version')}")
    print(f"{'Content hash':<16} {row.get('content_hash')}")
    print("-" * 72)


def print_answer(result: object) -> None:
    if not isinstance(result, dict):
        print("Unexpected answer response:", result)
        return

    print("\nANSWER")
    print(result.get("answer", "(No answer field returned)"))
    print(f"\nAbstained: {result.get('abstained')}")
    print(f"Conflict:  {result.get('conflict')}")
    print(f"Provider:  {result.get('provider')}")
    print(f"Retrieval: {result.get('retrieval')}")

    usage = result.get("usage") or {}
    print(
        "Tokens:    "
        f"prompt={usage.get('prompt_tokens', 0)}, "
        f"completion={usage.get('completion_tokens', 0)}, "
        f"total={usage.get('total_tokens', 0)}"
    )

    citations = result.get("citations") or []
    print(f"\nCITATIONS ({len(citations)})")
    if not citations:
        print("No citations returned.")
        return

    for index, citation in enumerate(citations, start=1):
        print(
            f"\n[{index}] {citation.get('document')} | "
            f"version {citation.get('version')} | "
            f"page {citation.get('page')} | "
            f"passage {citation.get('passage_id')}"
        )
        text = str(citation.get("text", "")).replace("\n", " ").strip()
        print(f"    {text}")


def main() -> int:
    print("=" * 64)
    print("DOCGUARD — DOCUMENT UPLOAD AND Q&A")
    print(f"API: {BASE_URL}")
    print("=" * 64)

    raw_path = input("\nEnter document path (.pdf, .md, .txt): ").strip()
    raw_path = raw_path.strip('"').strip("'")
    path = Path(raw_path).expanduser()

    if not path.is_file():
        print(f"File not found: {path}", file=sys.stderr)
        return 1
    if path.suffix.lower() not in {".pdf", ".md", ".txt"}:
        print("Only PDF, Markdown (.md), and TXT files are supported.", file=sys.stderr)
        return 1

    try:
        print(f"\nUploading: {path.name} ({path.stat().st_size:,} bytes)")
        job_id = upload_file(path)
        print(f"Upload accepted. Job ID: {job_id}")

        wait_for_ingestion(job_id)
        print_document_row(path.name)

        print("\nDocument is ready. Ask questions; type 'exit' to quit.")
        retrieval = input("Retrieval method [hybrid/keyword/vector] (hybrid): ").strip().lower()
        if retrieval not in {"hybrid", "keyword", "vector"}:
            retrieval = "hybrid"

        top_k_text = input("Number of passages [5]: ").strip()
        try:
            top_k = int(top_k_text) if top_k_text else 5
            if not 1 <= top_k <= 20:
                raise ValueError
        except ValueError:
            print("Invalid top_k; using 5.")
            top_k = 5

        while True:
            question = input("\nQuestion (or 'exit'): ").strip()
            if question.lower() in {"exit", "quit"}:
                break
            if not question:
                continue

            result = request_json(
                "POST",
                "/ask",
                {
                    "question": question,
                    "retrieval": retrieval,
                    "top_k": top_k,
                },
            )
            print_answer(result)

        print("\nFinished. The document remains indexed in DocGuard.")
        print("Delete it through the API only if you no longer need it.")
        return 0

    except (OSError, RuntimeError, json.JSONDecodeError) as exc:
        print(f"\nERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
