import json
from types import SimpleNamespace
from unittest.mock import Mock

import streamlit_app


def test_chat_submission_appends_turn_and_reruns(monkeypatch) -> None:
    result = {
        "answer": "Retention is 30 days.",
        "abstained": False,
        "conflict": False,
        "citations": [],
        "metrics": {},
        "usage": {},
    }
    rerun = Mock()
    fake_st = SimpleNamespace(
        session_state=SimpleNamespace(conversation=[]),
        rerun=rerun,
        error=Mock(),
    )
    monkeypatch.setattr(streamlit_app, "st", fake_st)
    monkeypatch.setattr(streamlit_app, "ask", Mock(return_value=result))

    submitted = streamlit_app._submit_chat_question("How long?", "gemini")

    assert submitted is True
    assert fake_st.session_state.conversation == [
        {"question": "How long?", "result": result}
    ]
    rerun.assert_called_once_with()


def _upload_record(content: bytes = b"file data") -> dict:
    return {
        "file": SimpleNamespace(name="policy.txt"),
        "content": content,
        "progress": Mock(),
        "job_id": None,
        "error": None,
        "skipped": False,
        "completed": False,
    }


def test_answer_diagnostics_uses_answer_metrics_and_usage() -> None:
    result = {
        "provider": "gemini",
        "retrieval": "hybrid",
        "abstained": False,
        "conflict": True,
        "metrics": {
            "retrieval_time_ms": 1.5,
            "generation_time_ms": 2.5,
            "total_time_ms": 4.5,
            "retrieved_passage_count": 3,
            "retrieved_document_count": 2,
            "citation_count": 2,
            "cited_document_count": 2,
        },
        "usage": {
            "prompt_tokens": 12,
            "completion_tokens": 8,
            "total_tokens": 20,
        },
    }

    diagnostics = streamlit_app._answer_diagnostics(result)

    assert diagnostics["Provider"] == "gemini"
    assert diagnostics["Retrieval method"] == "hybrid"
    assert diagnostics["Retrieval time (ms)"] == 1.5
    assert diagnostics["Generation time (ms)"] == 2.5
    assert diagnostics["Total time (ms)"] == 4.5
    assert diagnostics["Retrieved passages"] == 3
    assert diagnostics["Retrieved documents"] == 2
    assert diagnostics["Citations"] == 2
    assert diagnostics["Cited documents"] == 2
    assert diagnostics["Prompt tokens"] == 12
    assert diagnostics["Completion tokens"] == 8
    assert diagnostics["Total tokens"] == 20
    assert diagnostics["Abstained"] is False
    assert diagnostics["Conflict"] is True


def test_answer_diagnostics_handles_legacy_results_without_metrics() -> None:
    diagnostics = streamlit_app._answer_diagnostics(
        {"answer": "Older answer", "provider": "gemini", "usage": {}}
    )

    assert diagnostics["Provider"] == "gemini"
    assert diagnostics["Retrieval time (ms)"] == "Unavailable"
    assert diagnostics["Retrieved passages"] == "Unavailable"
    assert diagnostics["Prompt tokens"] == "Unavailable"
    assert diagnostics["Abstained"] == "Unavailable"


def test_successful_upload_records_duration_size_and_version(
    monkeypatch,
) -> None:
    upload = _upload_record(b"x" * 2048)
    monkeypatch.setattr(
        streamlit_app,
        "time",
        SimpleNamespace(perf_counter=Mock(side_effect=[10.0, 12.5])),
    )
    upload_api = Mock(return_value="job-1")
    events = Mock(return_value=iter([("message", "queued"), ("message", "done")]))
    monkeypatch.setattr(streamlit_app, "upload_document", upload_api)
    monkeypatch.setattr(streamlit_app, "ingestion_events", events)

    streamlit_app._begin_upload(upload, set())
    streamlit_app._finish_upload(upload)
    record = streamlit_app._upload_diagnostic_record(upload, version=3)

    assert record == {
        "file_name": "policy.txt",
        "size_bytes": 2048,
        "readable_size": "2.00 KB",
        "duration_seconds": 2.5,
        "status": "success",
        "version": 3,
    }
    upload_api.assert_called_once_with("policy.txt", b"x" * 2048)
    events.assert_called_once_with("job-1")
    assert streamlit_app._readable_file_size(2 * 1024 * 1024) == "2.00 MB"


def test_duplicate_upload_records_skipped_status_without_api_calls(
    monkeypatch,
) -> None:
    upload = _upload_record()
    monkeypatch.setattr(
        streamlit_app,
        "time",
        SimpleNamespace(perf_counter=Mock(side_effect=[20.0, 20.25])),
    )
    upload_api = Mock(side_effect=AssertionError("duplicate must not be uploaded"))
    events = Mock(side_effect=AssertionError("duplicate has no ingestion events"))
    monkeypatch.setattr(streamlit_app, "upload_document", upload_api)
    monkeypatch.setattr(streamlit_app, "ingestion_events", events)

    streamlit_app._begin_upload(upload, {upload["content"]})
    record = streamlit_app._upload_diagnostic_record(upload)

    assert record["status"] == "skipped duplicate"
    assert record["duration_seconds"] == 0.25
    upload_api.assert_not_called()
    events.assert_not_called()


def test_failed_ingestion_records_failed_status(
    monkeypatch,
) -> None:
    upload = _upload_record(b"bad")
    monkeypatch.setattr(
        streamlit_app,
        "time",
        SimpleNamespace(perf_counter=Mock(side_effect=[30.0, 31.0])),
    )
    upload_api = Mock(return_value="job-2")
    events = Mock(
        return_value=iter([("ingestion-error", '{"error":"Ingestion failed"}')])
    )
    monkeypatch.setattr(streamlit_app, "upload_document", upload_api)
    monkeypatch.setattr(streamlit_app, "ingestion_events", events)

    streamlit_app._begin_upload(upload, set())
    streamlit_app._finish_upload(upload)
    record = streamlit_app._upload_diagnostic_record(upload)

    assert record["size_bytes"] == 3
    assert record["duration_seconds"] == 1.0
    assert record["status"] == "failed"
    assert upload["error"] == "Ingestion failed"
    events.assert_called_once_with("job-2")


def test_missing_evaluation_artifacts_are_reported_as_unavailable(
    tmp_path,
) -> None:
    artifacts = streamlit_app._load_evaluation_artifacts(
        tmp_path / "missing-results.json",
        tmp_path / "missing-report.md",
    )

    assert artifacts is None


def test_evaluation_artifacts_with_matching_run_metadata_are_accepted() -> None:
    results = {
        "run_id": "run-123",
        "run_timestamp": "2026-12-31T10:00:00.123456Z",
        "results": {},
    }
    report = (
        "Run ID: `run-123`\n"
        "Run timestamp: `2026-12-31T10:00:00.123456Z`\n"
    )

    assert streamlit_app._evaluation_artifact_warning(results, report) is None


def test_legacy_evaluation_artifacts_without_run_metadata_are_not_combined() -> None:
    warning = streamlit_app._evaluation_artifact_warning(
        {"keyword": []},
        "Legacy evaluation report",
    )

    assert warning is not None
    assert "cannot be verified as the same run" in warning


def test_evaluation_artifacts_with_different_run_ids_are_rejected() -> None:
    results = {
        "run_id": "run-json",
        "run_timestamp": "2026-12-31T10:00:00.123456Z",
    }
    report = (
        "Run ID: `run-markdown`\n"
        "Run timestamp: `2026-12-31T10:00:00.123456Z`\n"
    )

    warning = streamlit_app._evaluation_artifact_warning(results, report)

    assert warning is not None
    assert "run IDs differ" in warning


def test_evaluation_artifacts_with_different_timestamps_are_rejected() -> None:
    results = {
        "run_id": "run-123",
        "run_timestamp": "2026-12-31T10:00:00.123456Z",
    }
    report = (
        "Run ID: `run-123`\n"
        "Run timestamp: `2026-12-31T10:01:00.123456Z`\n"
    )

    warning = streamlit_app._evaluation_artifact_warning(results, report)

    assert warning is not None
    assert "timestamps differ" in warning


def test_evaluation_ui_warns_and_skips_mismatched_artifacts(
    monkeypatch,
) -> None:
    results = {
        "run_id": "run-json",
        "run_timestamp": "2026-12-31T10:00:00.123456Z",
        "results": {},
    }
    report = (
        "Run ID: `run-markdown`\n"
        "Run timestamp: `2026-12-31T10:00:00.123456Z`\n"
    )
    fake_st = SimpleNamespace(
        selectbox=Mock(return_value="Gemini"),
        warning=Mock(),
        session_state={},
        button=Mock(return_value=False),
    )
    monkeypatch.setattr(streamlit_app, "st", fake_st)
    monkeypatch.setattr(
        streamlit_app,
        "_load_evaluation_artifacts",
        lambda: (results, report),
    )

    streamlit_app._render_evaluation()

    assert fake_st.warning.call_count == 2
    assert "run IDs differ" in fake_st.warning.call_args.args[0]


def test_evaluation_command_uses_current_python_and_provider() -> None:
    assert streamlit_app._evaluation_command("openrouter") == [
        streamlit_app.sys.executable,
        "-m",
        "eval.run_eval",
        "--provider",
        "openrouter",
    ]


def test_failed_evaluation_reports_exit_code_and_process_output(
    monkeypatch,
    tmp_path,
) -> None:
    run = Mock(
        return_value=SimpleNamespace(
            returncode=2,
            stderr="provider request failed",
            stdout="runner output",
        )
    )
    monkeypatch.setattr(streamlit_app.subprocess, "run", run)

    error = streamlit_app._run_full_evaluation("gemini", tmp_path)

    assert error is not None
    assert "exit code 2" in error
    assert "provider request failed" in error
    assert "runner output" in error
    run.assert_called_once_with(
        [
            streamlit_app.sys.executable,
            "-m",
            "eval.run_eval",
            "--provider",
            "gemini",
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )


def test_evaluation_success_requires_both_output_files(
    monkeypatch,
    tmp_path,
) -> None:
    monkeypatch.setattr(
        streamlit_app.subprocess,
        "run",
        Mock(return_value=SimpleNamespace(returncode=0, stderr="", stdout="")),
    )

    error = streamlit_app._run_full_evaluation("gemini", tmp_path)

    assert error is not None
    normalized_error = error.replace("\\", "/")
    assert "eval/results.json" in normalized_error
    assert "docs/evaluation_report.md" in normalized_error


def test_evaluation_succeeds_when_both_output_files_exist(
    monkeypatch,
    tmp_path,
) -> None:
    (tmp_path / "eval").mkdir()
    (tmp_path / "eval" / "results.json").write_text(
        json.dumps({
            "run_id": "run-123",
            "run_timestamp": "2026-12-31T10:00:00.123456Z",
            "results": {},
        }),
        encoding="utf-8",
    )
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "evaluation_report.md").write_text(
        "Run ID: `run-123`\n"
        "Run timestamp: `2026-12-31T10:00:00.123456Z`\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(
        streamlit_app.subprocess,
        "run",
        Mock(return_value=SimpleNamespace(returncode=0, stderr="", stdout="")),
    )

    assert streamlit_app._run_full_evaluation("gemini", tmp_path) is None


def test_evaluation_handles_older_flat_result_rows() -> None:
    old_results = [
        {
            "method": "keyword",
            "expected_documents": ["policy.md"],
            "retrieved_documents": ["policy.md"],
            "cited_documents": ["policy.md"],
            "answerable": True,
            "citation_correct": True,
            "latency": 2.0,
            "total_tokens": 12,
            "error": "",
        }
    ]

    records = streamlit_app._evaluation_records(old_results)
    summary = streamlit_app._summarize_evaluation(records["keyword"])

    assert len(records["keyword"]) == 1
    assert summary["coverage"] == 1.0
    assert summary["hit_at_5"] == 1.0
    assert summary["all_expected_docs_hit_at_5"] == 1.0
    assert summary["citation_correctness"] == 1.0
    assert summary["correct_refusal"] is None
    assert summary["p50"] == 2.0
    assert summary["p95"] == 2.0
    assert summary["tokens_per_question"] == 12.0
    assert streamlit_app._evaluation_metadata("", old_results)["winner"] == "Unavailable"
