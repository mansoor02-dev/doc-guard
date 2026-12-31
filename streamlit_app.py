import html
import json
import math
import mimetypes
import os
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request
from collections.abc import Iterator
from pathlib import Path
from typing import Any
from uuid import uuid4

import streamlit as st


API_URL = os.environ.get("DOCGUARD_API_URL", "http://localhost:8000").rstrip("/")
PROVIDER_LABELS = {"Gemini": "gemini", "OpenRouter": "openrouter"}
EVALUATION_METHODS = ("keyword", "vector", "hybrid")
STAGES = {
    "queued": ("Queued for processing", 5),
    "recovering": ("Resuming processing", 10),
    "deduplicating": ("Checking document version", 15),
    "parsing": ("Reading document", 30),
    "chunking": ("Preparing document passages", 50),
    "embedding": ("Creating search index", 75),
    "indexing": ("Saving to DocGuard", 90),
    "done": ("Processing complete", 100),
}


class ApiError(Exception):
    pass


def _request(
    path: str,
    *,
    data: bytes | None = None,
    headers: dict[str, str] | None = None,
    method: str | None = None,
) -> bytes:
    request = urllib.request.Request(
        f"{API_URL}{path}",
        data=data,
        headers=headers or {},
        method=method or ("POST" if data is not None else "GET"),
    )
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            return response.read()
    except urllib.error.HTTPError as error:
        message = error.read().decode("utf-8", errors="replace")
        try:
            payload = json.loads(message)
            message = str(payload.get("detail", message))
        except (json.JSONDecodeError, AttributeError):
            pass
        raise ApiError(f"API returned {error.code}: {message}") from error
    except urllib.error.URLError as error:
        raise ApiError(f"Could not connect to DocGuard API at {API_URL}: {error.reason}") from error


def _api_json(path: str, *, data: bytes | None = None, headers: dict[str, str] | None = None) -> Any:
    try:
        return json.loads(_request(path, data=data, headers=headers))
    except json.JSONDecodeError as error:
        raise ApiError("DocGuard API returned an invalid response.") from error


def list_documents() -> list[dict[str, Any]]:
    documents = _api_json("/documents")
    if not isinstance(documents, list):
        raise ApiError("DocGuard API returned an invalid documents list.")
    return documents


def delete_document(document_id: str) -> None:
    _request(f"/documents/{document_id}", method="DELETE")


def upload_document(name: str, content: bytes) -> str:
    boundary = f"DocGuard-{uuid4().hex}"
    safe_name = name.replace("\\", "_").replace('"', '\\"').replace("\r", "").replace("\n", "")
    media_type = mimetypes.guess_type(safe_name)[0] or "application/octet-stream"
    body = (
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="file"; filename="{safe_name}"\r\n'
        f"Content-Type: {media_type}\r\n\r\n"
    ).encode("utf-8") + content + f"\r\n--{boundary}--\r\n".encode("ascii")
    response = _api_json(
        "/documents",
        data=body,
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
    )
    job_id = response.get("job_id") if isinstance(response, dict) else None
    if not job_id:
        raise ApiError("DocGuard API did not return an upload job ID.")
    return str(job_id)


def ingestion_events(job_id: str) -> Iterator[tuple[str, str | None]]:
    request = urllib.request.Request(f"{API_URL}/jobs/{job_id}/events")
    try:
        with urllib.request.urlopen(request, timeout=3600) as response:
            event_name = "message"
            for raw_line in response:
                line = raw_line.decode("utf-8", errors="replace").strip()
                if line.startswith("event:"):
                    event_name = line[6:].strip()
                elif line.startswith("data:"):
                    yield event_name, line[5:].strip()
                    event_name = "message"
    except urllib.error.HTTPError as error:
        detail = error.read().decode("utf-8", errors="replace")
        raise ApiError(f"Could not track upload (API returned {error.code}): {detail}") from error
    except urllib.error.URLError as error:
        raise ApiError(f"Could not track upload: {error.reason}") from error


def _readable_file_size(size_bytes: int) -> str:
    if size_bytes >= 1024 * 1024:
        return f"{size_bytes / (1024 * 1024):.2f} MB"
    return f"{size_bytes / 1024:.2f} KB"


def _upload_diagnostic_record(
    upload: dict[str, Any],
    *,
    version: int | None = None,
) -> dict[str, Any]:
    size_bytes = len(upload["content"])
    return {
        "file_name": upload["file"].name,
        "size_bytes": size_bytes,
        "readable_size": _readable_file_size(size_bytes),
        "duration_seconds": upload["duration_seconds"],
        "status": upload["status"],
        "version": version,
    }


def _begin_upload(upload: dict[str, Any], seen_contents: set[bytes]) -> None:
    started_at = time.perf_counter()
    upload["started_at"] = started_at
    content = upload["content"]
    if content in seen_contents:
        upload["skipped"] = True
        upload["status"] = "skipped duplicate"
        upload["progress"].progress(
            100,
            text=f'{upload["file"].name}: Skipped: identical content',
        )
        upload["duration_seconds"] = time.perf_counter() - started_at
        return
    seen_contents.add(content)

    try:
        upload["job_id"] = upload_document(upload["file"].name, content)
        upload["progress"].progress(
            5,
            text=f'{upload["file"].name}: Queued for processing',
        )
    except ApiError as error:
        upload["error"] = str(error)
        upload["status"] = "failed"
        upload["progress"].progress(
            100,
            text=f'{upload["file"].name}: Upload failed',
        )
        upload["duration_seconds"] = time.perf_counter() - started_at
        return


def _finish_upload(upload: dict[str, Any]) -> None:
    last_stage = ""
    percentage = 0
    try:
        for event, data in ingestion_events(upload["job_id"]):
            if event == "ingestion-error":
                try:
                    payload = json.loads(data or "{}")
                    detail = (
                        payload.get("error", "Ingestion failed.")
                        if isinstance(payload, dict)
                        else "Ingestion failed."
                    )
                except json.JSONDecodeError:
                    detail = "Ingestion failed."
                raise ApiError(str(detail))
            if data and data != last_stage:
                last_stage = data
                label, percentage = STAGES.get(
                    data,
                    (
                        data.replace("_", " ").capitalize(),
                        min(percentage + 5, 95),
                    ),
                )
                upload["progress"].progress(
                    percentage,
                    text=f'{upload["file"].name}: {label}',
                )
                upload["completed"] = data == "done"
        if not upload["completed"]:
            raise ApiError(
                "The upload progress stream ended before processing completed."
            )
    except ApiError as error:
        upload["error"] = str(error)
        upload["progress"].progress(
            100,
            text=f'{upload["file"].name}: Processing failed',
        )

    upload["status"] = "failed" if upload["error"] else "success"
    upload["duration_seconds"] = (
        time.perf_counter() - upload["started_at"]
    )


def ask(question: str, provider: str) -> dict[str, Any]:
    body = json.dumps({"question": question, "provider": provider}).encode("utf-8")
    response = _api_json(
        "/ask",
        data=body,
        headers={"Content-Type": "application/json"},
    )
    if not isinstance(response, dict) or "answer" not in response:
        raise ApiError("DocGuard API returned an invalid answer.")
    return response


def _escape(value: Any) -> str:
    return html.escape(str(value), quote=True)


def _render_citations(citations: list[dict[str, Any]]) -> None:
    if not citations:
        return
    st.markdown("**Sources**")
    for citation in citations:
        document = _escape(citation.get("document", "Document"))
        version = _escape(citation.get("version", "—"))
        page = _escape(citation.get("page") or "—")
        passage = _escape(citation.get("text", ""))
        with st.expander(f"{document} · v{version} · page {page}"):
            st.markdown(passage)


def _answer_diagnostics(result: dict[str, Any]) -> dict[str, Any]:
    metrics = result.get("metrics")
    if not isinstance(metrics, dict):
        metrics = {}
    usage = result.get("usage")
    if not isinstance(usage, dict):
        usage = {}

    return {
        "Provider": result.get("provider", "Unavailable"),
        "Retrieval method": result.get("retrieval", "Unavailable"),
        "Retrieval time (ms)": metrics.get("retrieval_time_ms", "Unavailable"),
        "Generation time (ms)": metrics.get("generation_time_ms", "Unavailable"),
        "Total time (ms)": metrics.get("total_time_ms", "Unavailable"),
        "Retrieved passages": metrics.get("retrieved_passage_count", "Unavailable"),
        "Retrieved documents": metrics.get("retrieved_document_count", "Unavailable"),
        "Citations": metrics.get("citation_count", "Unavailable"),
        "Cited documents": metrics.get("cited_document_count", "Unavailable"),
        "Prompt tokens": usage.get("prompt_tokens", "Unavailable"),
        "Completion tokens": usage.get("completion_tokens", "Unavailable"),
        "Total tokens": usage.get("total_tokens", "Unavailable"),
        "Abstained": result.get("abstained", "Unavailable"),
        "Conflict": result.get("conflict", "Unavailable"),
    }


def _render_answer_diagnostics(result: dict[str, Any]) -> None:
    with st.expander("Answer diagnostics", expanded=False):
        for label, value in _answer_diagnostics(result).items():
            st.write(f"**{label}:** {value}")


def _load_evaluation_artifacts(
    results_path: Path | None = None,
    report_path: Path | None = None,
) -> tuple[Any, str] | None:
    root = Path(__file__).resolve().parent
    results_path = results_path or root / "eval" / "results.json"
    report_path = report_path or root / "docs" / "evaluation_report.md"
    try:
        results = json.loads(results_path.read_text(encoding="utf-8"))
        report = report_path.read_text(encoding="utf-8")
    except (OSError, json.JSONDecodeError):
        return None
    return results, report


def _evaluation_artifact_warning(results: Any, report: str) -> str | None:
    result_run_id = results.get("run_id") if isinstance(results, dict) else None
    result_timestamp = (
        results.get("run_timestamp") if isinstance(results, dict) else None
    )
    report_run_id = re.search(
        r"^Run ID:\s*`([^`]+)`\s*$",
        report,
        re.MULTILINE,
    )
    report_timestamp = re.search(
        r"^Run timestamp:\s*`([^`]+)`\s*$",
        report,
        re.MULTILINE,
    )

    if not all((
        isinstance(result_run_id, str),
        isinstance(result_timestamp, str),
        report_run_id is not None,
        report_timestamp is not None,
    )):
        return (
            "Evaluation JSON and report cannot be verified as the same run: "
            "a run ID or timestamp is missing. Run the evaluation again "
            "before comparing these artifacts."
        )

    mismatches = []
    if result_run_id != report_run_id.group(1):
        mismatches.append("run IDs differ")
    if result_timestamp != report_timestamp.group(1):
        mismatches.append("timestamps differ")
    if mismatches:
        return (
            "Evaluation JSON and report belong to different runs "
            f"({', '.join(mismatches)}). Run the evaluation again before "
            "comparing these artifacts."
        )
    return None


def _evaluation_records(results: Any) -> dict[str, list[dict[str, Any]]]:
    if isinstance(results, dict) and isinstance(results.get("results"), (dict, list)):
        results = results["results"]

    records = {method: [] for method in EVALUATION_METHODS}
    if isinstance(results, dict):
        for method in EVALUATION_METHODS:
            method_results = results.get(method)
            if isinstance(method_results, dict):
                method_results = next(
                    (
                        method_results.get(key)
                        for key in ("records", "results", "questions")
                        if isinstance(method_results.get(key), list)
                    ),
                    [],
                )
            if isinstance(method_results, list):
                records[method] = [
                    record for record in method_results if isinstance(record, dict)
                ]
    elif isinstance(results, list):
        for record in results:
            if not isinstance(record, dict):
                continue
            method = record.get(
                "retrieval",
                record.get("retrieval_method", record.get("method")),
            )
            if isinstance(method, str) and method in records:
                records[method].append(record)
    return records


def _evaluation_error(record: dict[str, Any]) -> Any:
    return record.get("error") or record.get("provider_error")


def _record_documents(record: dict[str, Any], *keys: str) -> set[str]:
    for key in keys:
        value = record.get(key)
        if isinstance(value, (list, tuple, set)):
            return {document for document in value if isinstance(document, str)}
    return set()


def _record_number(record: dict[str, Any], *keys: str) -> float | None:
    for key in keys:
        value = record.get(key)
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return float(value)
    return None


def _summarize_evaluation(records: list[dict[str, Any]]) -> dict[str, Any]:
    successful = [
        record
        for record in records
        if not _evaluation_error(record)
    ]
    labeled = [
        record
        for record in successful
        if _record_documents(record, "expected_docs", "expected_documents")
    ]
    hits = 0
    complete_hits = 0
    for record in labeled:
        expected = _record_documents(record, "expected_docs", "expected_documents")
        retrieved = _record_documents(record, "retrieved_docs", "retrieved_documents")
        hit = record.get("hit")
        if not isinstance(hit, bool):
            hit = bool(expected.intersection(retrieved))
        hits += hit
        complete_hits += expected.issubset(retrieved)

    citation_results = [
        record.get("citation_correct")
        for record in successful
        if isinstance(record.get("citation_correct"), bool)
    ]
    if not citation_results:
        citation_results = [
            record["citation_correctness"]
            for record in successful
            if isinstance(record.get("citation_correctness"), bool)
        ]
    refusals = [
        record
        for record in successful
        if record.get("answerable") is False
    ]
    refusal_results = [
        record.get("refusal_correct")
        for record in refusals
        if isinstance(record.get("refusal_correct"), bool)
    ]
    if not refusal_results:
        refusal_results = [
            record["correct_refusal"]
            for record in refusals
            if isinstance(record.get("correct_refusal"), bool)
        ]
    latencies = [
        value
        for record in successful
        if (value := _record_number(record, "latency_seconds", "latency")) is not None
    ]
    tokens = [
        value
        for record in successful
        if (value := _record_number(record, "tokens", "total_tokens")) is not None
    ]
    ordered_latencies = sorted(latencies)

    def percentile(fraction: float) -> float | None:
        if not ordered_latencies:
            return None
        index = max(0, math.ceil(fraction * len(ordered_latencies)) - 1)
        return ordered_latencies[index]

    total = len(records)
    return {
        "coverage": len(successful) / total if total else None,
        "error_count": total - len(successful),
        "hit_at_5": hits / len(labeled) if labeled else None,
        "all_expected_docs_hit_at_5": (
            complete_hits / len(labeled) if labeled else None
        ),
        "citation_correctness": (
            sum(citation_results) / len(citation_results)
            if citation_results
            else None
        ),
        "correct_refusal": (
            sum(refusal_results) / len(refusal_results)
            if refusal_results
            else None
        ),
        "p50": percentile(0.50),
        "p95": percentile(0.95),
        "tokens_per_question": sum(tokens) / len(tokens) if tokens else None,
    }


def _evaluation_failure_reasons(record: dict[str, Any]) -> list[str]:
    expected = _record_documents(record, "expected_docs", "expected_documents")
    retrieved = _record_documents(record, "retrieved_docs", "retrieved_documents")
    cited = _record_documents(record, "cited_docs", "cited_documents")
    reasons = []
    answerable = record.get("answerable")

    if expected and not expected.issubset(retrieved):
        reasons.append("retrieval miss")
    if (
        (answerable is True and expected != cited)
        or (answerable is False and cited)
        or record.get("citation_correct") is False
    ):
        reasons.append("citation error")
    if (
        isinstance(record.get("abstained"), bool)
        and isinstance(answerable, bool)
        and record["abstained"] != (not answerable)
    ):
        reasons.append("incorrect abstention")
    if (
        isinstance(record.get("conflict"), bool)
        and isinstance(record.get("expected_conflict"), bool)
        and record["conflict"] != record["expected_conflict"]
    ):
        reasons.append("incorrect conflict classification")
    return reasons


def _evaluation_metadata(report: str, results: Any) -> dict[str, str]:
    provider_model = re.search(
        r"^Provider:\s*`([^`]+)`\.\s*Model:\s*`([^`]+)`",
        report,
        re.MULTILINE,
    )
    selection = re.search(
        r"^Selection rule:\s*(.*?);\s*winner:\s*\*\*([^*]+)\*\*",
        report,
        re.MULTILINE,
    )
    report_run_id = re.search(
        r"^Run ID:\s*`([^`]+)`\s*$",
        report,
        re.MULTILINE,
    )
    report_timestamp = re.search(
        r"^Run timestamp:\s*`([^`]+)`\s*$",
        report,
        re.MULTILINE,
    )
    metadata = {
        "provider": provider_model.group(1) if provider_model else "Unavailable",
        "model": provider_model.group(2) if provider_model else "Unavailable",
        "winner": selection.group(2) if selection else "Unavailable",
        "selection_rule": selection.group(1) if selection else "Unavailable",
        "run_id": report_run_id.group(1) if report_run_id else "Unavailable",
        "run_timestamp": (
            report_timestamp.group(1) if report_timestamp else "Unavailable"
        ),
    }
    if isinstance(results, dict):
        metadata["provider"] = results.get("provider", metadata["provider"])
        metadata["model"] = results.get("model", metadata["model"])
        metadata["winner"] = results.get("winner", metadata["winner"])
        metadata["run_id"] = results.get("run_id", metadata["run_id"])
        metadata["run_timestamp"] = results.get(
            "run_timestamp",
            metadata["run_timestamp"],
        )
        metadata["selection_rule"] = results.get(
            "selection_rule",
            metadata["selection_rule"],
        )
    return metadata


def _evaluation_report_metrics(report: str) -> dict[str, dict[str, str]]:
    lines = report.splitlines()
    header_index = next(
        (
            index
            for index, line in enumerate(lines)
            if line.strip().startswith("|")
            and line.strip().strip("|").split("|", 1)[0].strip().lower()
            == "retrieval"
            and "coverage" in line.lower()
        ),
        None,
    )
    if header_index is None:
        return {}

    headers = [
        header.strip().lower()
        for header in lines[header_index].strip().strip("|").split("|")
    ]
    summaries = {}
    for line in lines[header_index + 2:]:
        if not line.strip().startswith("|"):
            break
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        if not cells or cells[0] not in EVALUATION_METHODS:
            continue
        row = dict(zip(headers, cells))
        summaries[cells[0]] = {
            "Coverage": row.get("coverage", "N/A"),
            "Errors": row.get("errored", row.get("errors", "N/A")),
            "Hit@5": next(
                (value for key, value in row.items() if key.startswith("hit@5")),
                "N/A",
            ),
            "All expected docs Hit@5": next(
                (
                    value
                    for key, value in row.items()
                    if key.startswith("all expected docs hit@5")
                ),
                "N/A",
            ),
            "Citation correctness": row.get("citation correctness", "N/A"),
            "Correct refusal": row.get("correct refusal", "N/A"),
            "p50 (s)": next(
                (value for key, value in row.items() if key.startswith("p50 latency")),
                "N/A",
            ),
            "p95 (s)": next(
                (value for key, value in row.items() if key.startswith("p95 latency")),
                "N/A",
            ),
            "Tokens/question": row.get("tokens/question", "N/A"),
        }
    return summaries


def _display_ratio(value: Any) -> str:
    return f"{value:.1%}" if isinstance(value, (int, float)) else "N/A"


def _display_decimal(value: Any) -> str:
    return f"{value:.2f}" if isinstance(value, (int, float)) else "N/A"


def _evaluation_command(provider: str) -> list[str]:
    if provider not in PROVIDER_LABELS.values():
        raise ValueError(f"Unsupported evaluation provider: {provider}")
    return [
        sys.executable,
        "-m",
        "eval.run_eval",
        "--provider",
        provider,
    ]


def _run_full_evaluation(
    provider: str,
    project_root: Path | None = None,
) -> str | None:
    root = project_root or Path(__file__).resolve().parent
    try:
        result = subprocess.run(
            _evaluation_command(provider),
            cwd=root,
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError as error:
        return f"Could not start the evaluation runner: {error}"

    if result.returncode != 0:
        output = "\n".join(
            value.strip()
            for value in (result.stderr, result.stdout)
            if value and value.strip()
        )
        if len(output) > 5000:
            output = output[-5000:]
        details = (
            f"\n\n{output}"
            if output
            else "\nThe runner produced no error output."
        )
        return f"Evaluation failed with exit code {result.returncode}.{details}"

    expected_outputs = (
        root / "eval" / "results.json",
        root / "docs" / "evaluation_report.md",
    )
    missing_outputs = [
        str(path.relative_to(root))
        for path in expected_outputs
        if not path.is_file()
    ]
    if missing_outputs:
        return (
            "Evaluation exited successfully but expected output files are missing: "
            + ", ".join(missing_outputs)
        )
    artifacts = _load_evaluation_artifacts(*expected_outputs)
    if artifacts is None:
        return "Evaluation exited successfully but its output files are unreadable."
    mismatch = _evaluation_artifact_warning(*artifacts)
    if mismatch:
        return mismatch
    return None


def _render_evaluation() -> None:
    provider_label = st.selectbox(
        "Evaluation provider",
        options=list(PROVIDER_LABELS),
        key="evaluation_provider",
    )
    st.warning(
        "The benchmark makes external LLM calls and may take several minutes."
    )
    feedback = st.session_state.pop("evaluation_feedback", None)
    if feedback:
        st.success(feedback)
    if st.button("Run full evaluation", key="run_full_evaluation"):
        with st.spinner("Running the full evaluation…"):
            error = _run_full_evaluation(PROVIDER_LABELS[provider_label])
        if error:
            st.error(error)
        else:
            st.session_state["evaluation_feedback"] = (
                "Full evaluation completed successfully."
            )
            st.rerun()

    artifacts = _load_evaluation_artifacts()
    if artifacts is None:
        st.info("Evaluation results are not available yet.")
        return

    raw_results, report = artifacts
    mismatch = _evaluation_artifact_warning(raw_results, report)
    if mismatch:
        st.warning(mismatch)
        return
    metadata = _evaluation_metadata(report, raw_results)
    st.write(f'**Provider:** {metadata["provider"]}  ·  **Model:** {metadata["model"]}')
    st.write(f'**Selected winner:** {metadata["winner"]}')
    st.write(f'**Selection rule:** {metadata["selection_rule"]}')
    st.caption(
        f"Run {metadata['run_id']} · {metadata['run_timestamp']}"
    )

    records = _evaluation_records(raw_results)
    report_metrics = _evaluation_report_metrics(report)
    summary_rows = []
    for method in EVALUATION_METHODS:
        summary = _summarize_evaluation(records[method])
        report_summary = report_metrics.get(method, {})
        summary_rows.append(
            {
                "Retrieval": method,
                "Coverage": report_summary.get(
                    "Coverage",
                    _display_ratio(summary["coverage"]),
                ),
                "Errors": report_summary.get("Errors", summary["error_count"]),
                "Hit@5": report_summary.get(
                    "Hit@5",
                    _display_ratio(summary["hit_at_5"]),
                ),
                "All expected docs Hit@5": report_summary.get(
                    "All expected docs Hit@5",
                    _display_ratio(summary["all_expected_docs_hit_at_5"]),
                ),
                "Citation correctness": report_summary.get(
                    "Citation correctness",
                    _display_ratio(summary["citation_correctness"]),
                ),
                "Correct refusal": report_summary.get(
                    "Correct refusal",
                    _display_ratio(summary["correct_refusal"]),
                ),
                "p50 (s)": report_summary.get(
                    "p50 (s)",
                    _display_decimal(summary["p50"]),
                ),
                "p95 (s)": report_summary.get(
                    "p95 (s)",
                    _display_decimal(summary["p95"]),
                ),
                "Tokens/question": report_summary.get(
                    "Tokens/question",
                    _display_decimal(summary["tokens_per_question"]),
                ),
            }
        )
    st.table(summary_rows)

    provider_errors = [
        (method, record)
        for method in EVALUATION_METHODS
        for record in records[method]
        if _evaluation_error(record)
    ]
    genuine_failures = [
        (method, record, _evaluation_failure_reasons(record))
        for method in EVALUATION_METHODS
        for record in records[method]
        if not _evaluation_error(record)
        and _evaluation_failure_reasons(record)
    ]

    st.subheader("Provider errors")
    if provider_errors:
        for method, record in provider_errors:
            question_id = record.get("question_id", record.get("id", "Unknown"))
            error = _evaluation_error(record)
            st.write(f"- **{method} · {question_id}:** {error}")
    else:
        st.caption("No provider errors recorded.")

    st.subheader("Genuine failure cases")
    if genuine_failures:
        for method, record, reasons in genuine_failures:
            question_id = record.get("question_id", record.get("id", "Unknown"))
            question = record.get("question", "")
            st.write(
                f"- **{method} · {question_id}:** {question} "
                f"({', '.join(reasons)})"
            )
    else:
        st.caption("No genuine failure cases recorded.")


def _render_chat() -> None:
    for turn in st.session_state.conversation:
        with st.chat_message("user"):
            st.markdown(turn["question"])
        with st.chat_message("assistant"):
            result = turn["result"]
            if result.get("abstained"):
                st.info("I couldn’t find enough information in the indexed documents to answer that.")
                st.markdown(result["answer"])
            else:
                if result.get("conflict"):
                    st.warning("Conflicting information was found across the cited documents.")
                st.markdown(result["answer"])
            _render_citations(result.get("citations", []))
            _render_answer_diagnostics(result)


def _inject_styles() -> None:
    st.markdown(
        """
        <style>
        :root { --ink:#17243a; --muted:#758198; --blue:#2563eb; --line:#e6eaf0; }
        .stApp { background:#f7f9fc; color:var(--ink); }
        [data-testid="stSidebar"] { width:min(30vw, 360px) !important; min-width:260px;
          background:#fff; border-right:1px solid var(--line); }
        [data-testid="stSidebar"] > div:first-child { padding-top:1.6rem; }
        .block-container { max-width:1100px; padding-top:2.4rem; padding-bottom:7rem; }
        .brand { color:var(--ink); font-size:1.32rem; font-weight:750; letter-spacing:-.04em; }
        .brand-mark { display:inline-grid; place-items:center; width:30px; height:30px;
          margin-right:9px; color:white; background:var(--blue); border-radius:9px; }
        .eyebrow { color:var(--blue); font-size:.75rem; font-weight:700; letter-spacing:.12em;
          text-transform:uppercase; }
        .hero-title { margin:.25rem 0 0; color:var(--ink); font-size:2.25rem;
          font-weight:750; letter-spacing:-.055em; }
        .hero-subtitle { margin:.25rem 0 1.5rem; color:var(--muted); font-size:1rem; }
        .doc-note { padding:.8rem 1rem; margin:.8rem 0; color:#65728a; font-size:.86rem;
          background:#fff; border:1px solid var(--line); border-radius:12px; }
        [data-testid="stChatMessage"] { border:1px solid var(--line); border-radius:16px;
          background:white; padding:1rem 1.15rem; }
        [data-testid="stChatInput"] { border-color:#cdd8ea; border-radius:15px; }
        [data-testid="stChatInput"]:focus-within { border-color:var(--blue); }
        [data-testid="stExpander"] { border-color:var(--line); border-radius:11px; }
        [data-testid="stFileUploader"] { padding:.5rem 0; }
        [data-testid="stSidebar"] [data-testid="stButton"] button {
          color:#fff; background:#f28b29; border:0; border-radius:11px; font-weight:650; }
        [data-testid="stSidebar"] [data-testid="stButton"] button:hover { background:#df7615; }
        @media (max-width: 700px) {
          .block-container { padding:1.2rem 1rem 6rem; }
          .hero-title { font-size:1.8rem; }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def main() -> None:
    st.set_page_config(page_title="DocGuard · Document Q&A", page_icon="🛡️", layout="wide")
    _inject_styles()
    st.session_state.setdefault("conversation", [])
    st.session_state.setdefault("upload_key", 0)
    st.session_state.setdefault("delete_confirmation_id", None)
    st.session_state.setdefault("upload_diagnostics", [])

    with st.sidebar:
        st.markdown(
            '<div class="brand"><span class="brand-mark">D</span>DocGuard</div>',
            unsafe_allow_html=True,
        )
        st.divider()
        st.subheader("Documents")
        upload_feedback = st.session_state.get("upload_feedback", [])
        if isinstance(upload_feedback, str):
            upload_feedback = [{"type": "success", "message": upload_feedback}]
        for feedback in upload_feedback:
            if feedback["type"] == "error":
                st.error(feedback["message"])
            elif feedback["type"] == "info":
                st.info(feedback["message"])
            else:
                st.success(feedback["message"])
        for index, diagnostic in enumerate(st.session_state.upload_diagnostics):
            with st.expander(
                f'Upload diagnostics · {diagnostic["file_name"]} · {index + 1}',
                expanded=False,
            ):
                st.write(
                    f'**File size:** {diagnostic["readable_size"]} '
                    f'({diagnostic["size_bytes"]:,} bytes)'
                )
                st.write(
                    f'**Upload + ingestion duration:** '
                    f'{diagnostic["duration_seconds"]:.2f} seconds'
                )
                st.write(f'**Final status:** {diagnostic["status"]}')
                if diagnostic["version"] is not None:
                    st.write(f'**Document version:** v{diagnostic["version"]}')
        delete_feedback = st.session_state.pop("delete_feedback", None)
        if delete_feedback:
            feedback_type, feedback_message = delete_feedback
            if feedback_type == "success":
                st.success(feedback_message)
            else:
                st.error(feedback_message)
        try:
            documents = list_documents()
            if documents:
                labels = {
                    document["id"]: (
                        f'{document["name"]}  ·  v{document["version"]}  ·  Ready'
                    )
                    for document in documents
                }
                if st.session_state.get("selected_document") not in labels:
                    st.session_state["selected_document"] = next(iter(labels))
                selected_id = st.radio(
                    "Select a document",
                    options=list(labels),
                    format_func=labels.__getitem__,
                    label_visibility="collapsed",
                    key="selected_document",
                )
                st.caption(f"{len(documents)} indexed document{'s' if len(documents) != 1 else ''}")
            else:
                selected_id = None
                st.info("No documents yet. Upload a PDF, Markdown, or TXT file to get started.")
        except ApiError as error:
            documents = []
            selected_id = None
            st.error(str(error))

        if st.session_state.delete_confirmation_id != selected_id:
            st.session_state.delete_confirmation_id = None
        if selected_id is not None:
            selected_document = next(
                (document for document in documents if document["id"] == selected_id),
                None,
            )
            if selected_document and st.button(
                "Delete selected document",
                use_container_width=True,
                key="delete_selected_document",
            ):
                st.session_state.delete_confirmation_id = selected_id
            if (
                selected_document
                and st.session_state.delete_confirmation_id == selected_id
            ):
                st.warning(f"Delete {selected_document['name']}? This cannot be undone.")
                confirm_column, cancel_column = st.columns(2)
                if confirm_column.button("Confirm delete", key="confirm_delete_document"):
                    try:
                        delete_document(selected_id)
                        st.session_state.delete_feedback = (
                            "success",
                            f"{selected_document['name']} was deleted.",
                        )
                    except ApiError as error:
                        st.session_state.delete_feedback = ("error", str(error))
                    st.session_state.delete_confirmation_id = None
                    st.rerun()
                if cancel_column.button("Cancel", key="cancel_delete_document"):
                    st.session_state.delete_confirmation_id = None
                    st.rerun()

        st.divider()
        provider_label = st.selectbox(
            "Answer provider",
            options=list(PROVIDER_LABELS),
            key="answer_provider",
        )
        provider = PROVIDER_LABELS[provider_label]
        st.caption("Choose Gemini or OpenRouter for answers.")

        st.divider()
        st.caption("Upload a document")
        uploaded_file = st.file_uploader(
            "Choose PDF, Markdown, or TXT files",
            type=["pdf", "md", "txt"],
            label_visibility="collapsed",
            key=f"upload_{st.session_state.upload_key}",
            accept_multiple_files=True,
        )
        if st.button("Upload document +", use_container_width=True, type="primary"):
            if not uploaded_file:
                st.warning("Choose at least one PDF, Markdown, or TXT file first.")
            else:
                uploads = [
                    {
                        "file": file,
                        "content": file.getvalue(),
                        "progress": st.progress(0, text=f"{file.name}: Waiting to submit"),
                        "job_id": None,
                        "error": None,
                        "skipped": False,
                        "completed": False,
                    }
                    for file in uploaded_file
                ]
                try:
                    documents_before_upload = list_documents()
                    baseline_error = None
                except ApiError as error:
                    documents_before_upload = None
                    baseline_error = error

                seen_contents: set[bytes] = set()
                for upload in uploads:
                    _begin_upload(upload, seen_contents)

                for upload in uploads:
                    if upload["skipped"] or upload["error"]:
                        continue
                    _finish_upload(upload)

                try:
                    documents_after_upload = list_documents()
                except ApiError as error:
                    documents_after_upload = None
                    after_upload_error = error
                else:
                    after_upload_error = None

                feedback = []
                upload_diagnostics = []
                for upload in uploads:
                    name = upload["file"].name
                    version = None
                    if upload["skipped"]:
                        feedback.append(
                            {"type": "info", "message": f"{name}: Skipped: identical content"}
                        )
                    elif upload["error"]:
                        feedback.append(
                            {"type": "error", "message": f"{name}: {upload['error']}"}
                        )
                    elif baseline_error or after_upload_error:
                        error = baseline_error or after_upload_error
                        feedback.append(
                            {
                                "type": "error",
                                "message": f"{name}: Could not compare document versions: {error}",
                            }
                        )
                    else:
                        previous_document = next(
                            (
                                document
                                for document in documents_before_upload
                                if document["name"] == name
                            ),
                            None,
                        )
                        uploaded_document = next(
                            (
                                document
                                for document in documents_after_upload
                                if document["name"] == name
                            ),
                            None,
                        )
                        if uploaded_document is None:
                            upload["status"] = "failed"
                            feedback.append(
                                {
                                    "type": "error",
                                    "message": f"{name}: Processed document was not found in the document list.",
                                }
                            )
                        elif previous_document is None:
                            version = uploaded_document["version"]
                            feedback.append(
                                {
                                    "type": "success",
                                    "message": f"{name}: Added as v{uploaded_document['version']}",
                                }
                            )
                        elif uploaded_document["version"] == previous_document["version"]:
                            version = uploaded_document["version"]
                            upload["status"] = "skipped duplicate"
                            feedback.append(
                                {
                                    "type": "info",
                                    "message": f"{name}: No changes, still v{uploaded_document['version']}",
                                }
                            )
                        else:
                            version = uploaded_document["version"]
                            feedback.append(
                                {
                                    "type": "success",
                                    "message": f"{name}: Updated to v{uploaded_document['version']}",
                                }
                            )
                    upload_diagnostics.append(
                        _upload_diagnostic_record(upload, version=version)
                    )

                st.session_state.upload_feedback = feedback
                st.session_state.upload_diagnostics.extend(upload_diagnostics)
                st.session_state.upload_key += 1
                st.rerun()

    st.markdown('<div class="eyebrow">Grounded answers from your files</div>', unsafe_allow_html=True)
    st.markdown('<h1 class="hero-title">DocGuard</h1>', unsafe_allow_html=True)
    st.markdown(
        '<p class="hero-subtitle">Ask a question and get a clear answer, backed by document citations.</p>',
        unsafe_allow_html=True,
    )

    chat_tab, evaluation_tab = st.tabs(["Chat", "Evaluation"])
    with chat_tab:
        if selected_id is not None:
            selected_document = next((doc for doc in documents if doc["id"] == selected_id), None)
            if selected_document:
                st.markdown(
                    f'<div class="doc-note">Selected document: <strong>{_escape(selected_document["name"])}</strong>'
                    f' · version {_escape(selected_document["version"])}</div>',
                    unsafe_allow_html=True,
                )
        if not documents:
            st.markdown(
                '<div class="doc-note">Upload a document from the left panel to begin your Q&amp;A.</div>',
                unsafe_allow_html=True,
            )
        else:
            st.caption("Questions are searched across all indexed documents; the current API does not support document-only filtering.")

        _render_chat()
        question = st.chat_input("Chat regarding document")
        if question:
            with st.chat_message("user"):
                st.markdown(question)
            with st.chat_message("assistant"):
                with st.spinner("Searching documents and preparing an answer…"):
                    try:
                        result = ask(question, provider)
                    except ApiError as error:
                        st.error(f"Could not get an answer: {error}")
                        return
                if result.get("abstained"):
                    st.info("I couldn’t find enough information in the indexed documents to answer that.")
                    st.markdown(result["answer"])
                else:
                    if result.get("conflict"):
                        st.warning("Conflicting information was found across the cited documents.")
                    st.markdown(result["answer"])
                _render_citations(result.get("citations", []))
                _render_answer_diagnostics(result)
            st.session_state.conversation.append({"question": question, "result": result})

    with evaluation_tab:
        _render_evaluation()


if __name__ == "__main__":
    main()
