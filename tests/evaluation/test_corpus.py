from contextlib import contextmanager, nullcontext
from types import SimpleNamespace
import json
from pathlib import Path

import pytest

from eval import run_eval




class _IndexConnection:
    def __init__(self) -> None:
        self.queries: list[str] = []
        self.insert_count = 0

    def transaction(self):
        return nullcontext()

    def execute(self, query: str, _parameters: tuple = ()):
        self.queries.append(query)
        if "INSERT INTO jobs" in query:
            self.insert_count += 1
            return SimpleNamespace(
                fetchone=lambda: (self.insert_count,),
            )
        return SimpleNamespace(fetchone=lambda: None)


class _IndexPool:
    def __init__(self) -> None:
        self.connection_instance = _IndexConnection()

    @contextmanager
    def connection(self):
        yield self.connection_instance


def _report_case(
    question_id: str,
    *,
    expected_docs: list[str],
    retrieved_docs: list[str],
    cited_docs: list[str],
    answerable: bool,
    abstained: bool = False,
    conflict: bool = False,
    expected_conflict: bool = False,
    error: str = "",
) -> dict[str, object]:
    return {
        "question_id": question_id,
        "question": f"Question {question_id}?",
        "answer": "Answer",
        "abstained": abstained,
        "conflict": conflict,
        "expected_docs": expected_docs,
        "answerable": answerable,
        "expected_conflict": expected_conflict,
        "retrieved_docs": retrieved_docs,
        "cited_docs": cited_docs,
        "hit": bool(set(expected_docs).intersection(retrieved_docs)),
        "citation_correct": (
            (
                answerable
                and cited_docs == expected_docs
                and conflict == expected_conflict
                and not abstained
            )
            or (
                not answerable
                and abstained
                and not cited_docs
            )
        ),
        "refusal_correct": abstained if not answerable else None,
        "conflict_correct": conflict == expected_conflict,
        "latency_seconds": 1.0,
        "tokens": 1,
        "error": error,
    }


def test_evaluation_has_34_questions_and_conflicts() -> None:
    corpus_names = {
        path.name
        for path in (Path(__file__).resolve().parents[2] / "eval" / "corpus").glob(
            "*.md"
        )
    }
    questions_file = Path(__file__).resolve().parents[2] / "eval" / "questions.jsonl"
    questions = [
        json.loads(line)
        for line in questions_file.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    assert len(questions) == 34
    assert sum(question["conflict"] for question in questions) >= 4
    assert len(corpus_names) == 15
    assert all(
        set(question["expected_docs"]).issubset(corpus_names)
        for question in questions
    )
    assert {
        "remote_work_policy_2025.md",
        "remote_work_policy_2026.md",
        "prompt_injection_example.md",
    }.issubset(corpus_names)
    assert any(
        {"remote_work_policy_2025.md", "remote_work_policy_2026.md"}.issubset(
            question["expected_docs"]
        )
        for question in questions
    )
    assert any(
        question["category"] == "prompt_injection"
        and "prompt_injection_example.md" in question["expected_docs"]
        for question in questions
    )
    assert any(
        question["conflict"] and len(question["expected_docs"]) > 1
        for question in questions
    )
    assert any(len(question["expected_docs"]) > 1 for question in questions)


def test_evaluation_pool_is_scoped_to_its_own_schema(monkeypatch) -> None:
    pools = []

    class FakeConnection:
        def __init__(self) -> None:
            self.queries: list[str] = []

        def execute(self, query: str):
            self.queries.append(query)

    class FakePool:
        def __init__(self, *, conninfo: str, open: bool) -> None:
            self.conninfo = conninfo
            self.opened = open
            self.connection_instance = FakeConnection()
            pools.append(self)

        def open(self) -> None:
            self.opened = True

        def close(self) -> None:
            self.opened = False

        @contextmanager
        def connection(self):
            yield self.connection_instance

    monkeypatch.setattr(run_eval.settings, "database_url", "postgresql://localhost/docguard")
    monkeypatch.setattr(run_eval, "ConnectionPool", FakePool)

    evaluation_pool = run_eval._create_evaluation_pool()

    assert evaluation_pool is pools[1]
    assert not pools[0].opened
    assert "search_path=docguard_eval,public" in pools[1].conninfo
    assert any(
        "CREATE TABLE IF NOT EXISTS docguard_eval.documents" in query
        for query in pools[0].connection_instance.queries
    )


def test_run_uses_and_restores_evaluation_pool(
    monkeypatch,
    tmp_path: Path,
) -> None:
    class FakePool:
        def __init__(self) -> None:
            self.opened = False

        def open(self) -> None:
            self.opened = True

        def close(self) -> None:
            self.opened = False

    application_pool = object()
    application_worker_pool = object()
    evaluation_pool = FakePool()
    monkeypatch.setattr(run_eval.db, "pool", application_pool)
    monkeypatch.setattr(run_eval.worker, "pool", application_worker_pool)
    monkeypatch.setattr(
        run_eval,
        "_create_evaluation_pool",
        lambda: evaluation_pool,
    )
    monkeypatch.setattr(
        run_eval,
        "load_questions",
        lambda: [{
            "id": "q1",
            "question": "Question?",
            "expected_docs": ["policy.md"],
            "answerable": True,
            "conflict": False,
        }],
    )

    def assert_evaluation_pool_is_active() -> None:
        assert run_eval.db.pool is evaluation_pool
        assert run_eval.worker.pool is evaluation_pool

    monkeypatch.setattr(run_eval, "index_corpus", assert_evaluation_pool_is_active)
    monkeypatch.setattr(
        run_eval,
        "_evaluate_question",
        lambda *_args: _report_case(
            "q1",
            expected_docs=["policy.md"],
            retrieved_docs=["policy.md"],
            cited_docs=["policy.md"],
            answerable=True,
        ),
    )
    monkeypatch.setattr(run_eval.time, "sleep", lambda *_args: None)
    monkeypatch.setattr(run_eval, "RESULTS_FILE", tmp_path / "results.json")
    monkeypatch.setattr(run_eval, "REPORT_FILE", tmp_path / "report.md")

    report = run_eval.run("gemini")
    result_document = json.loads(
        (tmp_path / "results.json").read_text(encoding="utf-8")
    )

    assert not evaluation_pool.opened
    assert run_eval.db.pool is application_pool
    assert run_eval.worker.pool is application_worker_pool
    assert result_document["run_id"]
    assert result_document["run_timestamp"]
    assert result_document["results"]["keyword"][0]["question_id"] == "q1"
    assert f"Run ID: `{result_document['run_id']}`" in report
    assert f"Run timestamp: `{result_document['run_timestamp']}`" in report
    assert (tmp_path / "report.md").read_text(encoding="utf-8") == report

    previous_results = (tmp_path / "results.json").read_bytes()
    previous_report = (tmp_path / "report.md").read_bytes()

    def fail_evaluation(
        question: dict[str, object],
        method: str,
        provider: str,
    ) -> dict[str, object]:
        raise RuntimeError(
            f"evaluation failed for {question['id']} ({method}, {provider})"
        )

    monkeypatch.setattr(run_eval, "_evaluate_question", fail_evaluation)
    with pytest.raises(RuntimeError, match="evaluation failed"):
        run_eval.run("gemini")

    assert (tmp_path / "results.json").read_bytes() == previous_results
    assert (tmp_path / "report.md").read_bytes() == previous_report


def test_evaluation_outputs_are_published_as_a_matching_run(
    tmp_path: Path,
) -> None:
    results_path = tmp_path / "eval" / "results.json"
    report_path = tmp_path / "docs" / "evaluation_report.md"
    result_document = {
        "run_id": "run-123",
        "run_timestamp": "2026-12-31T10:00:00.123456Z",
        "provider": "gemini",
        "model": "test-model",
        "results": {},
    }
    report = (
        "Run ID: `run-123`\n"
        "Run timestamp: `2026-12-31T10:00:00.123456Z`\n"
    )

    run_eval._write_evaluation_outputs(
        results_path,
        report_path,
        result_document,
        report,
    )

    assert json.loads(results_path.read_text(encoding="utf-8")) == result_document
    assert report_path.read_text(encoding="utf-8") == report


def test_evaluation_output_publish_failure_restores_both_previous_files(
    monkeypatch,
    tmp_path: Path,
) -> None:
    results_path = tmp_path / "results.json"
    report_path = tmp_path / "report.md"
    results_path.write_text("old results", encoding="utf-8")
    report_path.write_text("old report", encoding="utf-8")
    original_replace = run_eval.os.replace
    replace_count = 0

    def fail_second_replace(source, destination) -> None:
        nonlocal replace_count
        replace_count += 1
        if replace_count == 2:
            raise OSError("simulated report publication failure")
        original_replace(source, destination)

    monkeypatch.setattr(run_eval.os, "replace", fail_second_replace)

    with pytest.raises(RuntimeError, match="previous outputs were restored"):
        run_eval._write_evaluation_outputs(
            results_path,
            report_path,
            {
                "run_id": "new-run",
                "run_timestamp": "2026-12-31T10:00:00.123456Z",
            },
            "new report",
        )

    assert results_path.read_text(encoding="utf-8") == "old results"
    assert report_path.read_text(encoding="utf-8") == "old report"


def test_index_clears_only_evaluation_owned_documents(
    monkeypatch,
    tmp_path: Path,
) -> None:
    for name in ("current.md", "replacement.md"):
        (tmp_path / name).write_text(f"# {name}", encoding="utf-8")
    pool = _IndexPool()
    processed: list[str] = []
    monkeypatch.setattr(run_eval, "CORPUS_DIR", tmp_path)
    monkeypatch.setattr(run_eval.db, "pool", pool)
    monkeypatch.setattr(
        run_eval,
        "process",
        lambda job: processed.append(job["file_name"]),
    )
    monkeypatch.setattr(run_eval, "set_status", lambda *_args: None)

    run_eval.index_corpus()

    queries = pool.connection_instance.queries
    assert queries[0] == "DELETE FROM docguard_eval.documents"
    assert queries[1] == "DELETE FROM docguard_eval.jobs"
    assert not any("DELETE FROM documents" in query for query in queries)
    assert processed == ["current.md", "replacement.md"]


def test_evaluate_question_adds_answer_flags(monkeypatch) -> None:
    result = SimpleNamespace(
        answer="The policy allows it.",
        retrieved=[],
        citations=[],
        abstained=False,
        conflict=True,
        prompt_tokens=12,
        completion_tokens=8,
    )
    monkeypatch.setattr(run_eval, "answer_question", lambda *args, **kwargs: result)
    question = {
        "id": "q-1",
        "question": "Is it allowed?",
        "expected_docs": ["policy.md"],
        "answerable": True,
        "conflict": True,
    }

    record = run_eval._evaluate_question(question, "hybrid", "gemini")

    assert record["answer"] == "The policy allows it."
    assert record["abstained"] is False
    assert record["conflict"] is True
