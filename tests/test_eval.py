from contextlib import contextmanager, nullcontext
from types import SimpleNamespace
import json
from pathlib import Path

import pytest

from eval import run_eval


def test_evaluation_has_34_questions_and_conflicts() -> None:
    corpus_names = {
        path.name
        for path in (Path(__file__).resolve().parents[1] / "eval" / "corpus").glob(
            "*.md"
        )
    }
    questions_file = Path(__file__).resolve().parents[1] / "eval" / "questions.jsonl"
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


def _record(
    *,
    citation_correctness: float,
    correct_refusal_rate: float,
    hit_at_5: float,
    p95_seconds: float,
) -> list[dict[str, object]]:
    record_count = 10
    citation_count = round(citation_correctness * record_count)
    refusal_count = round(correct_refusal_rate * record_count)
    hit_count = round(hit_at_5 * record_count)
    return [
        {
            "question_id": f"q-{index}",
            "question": "Question",
            "answer": "Answer",
            "abstained": False,
            "conflict": False,
            "expected_docs": ["policy.md"],
            "answerable": False,
            "expected_conflict": False,
            "retrieved_docs": ["policy.md"],
            "cited_docs": ["policy.md"],
            "hit": index < hit_count,
            "citation_correct": index < citation_count,
            "refusal_correct": index < refusal_count,
            "conflict_correct": True,
            "latency_seconds": p95_seconds,
            "tokens": 0,
            "error": "",
        }
        for index in range(record_count)
    ]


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
        "refusal_correct": (
            abstained if not answerable else None
        ),
        "conflict_correct": conflict == expected_conflict,
        "latency_seconds": 1.0,
        "tokens": 1,
        "error": error,
    }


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


def test_selection_uses_citation_refusal_hit_latency_order() -> None:
    records = {
        "keyword": _record(
            citation_correctness=0.8,
            correct_refusal_rate=0.9,
            hit_at_5=1.0,
            p95_seconds=0.5,
        ),
        "vector": _record(
            citation_correctness=0.9,
            correct_refusal_rate=0.8,
            hit_at_5=1.0,
            p95_seconds=0.4,
        ),
        "hybrid": _record(
            citation_correctness=0.9,
            correct_refusal_rate=0.9,
            hit_at_5=0.9,
            p95_seconds=0.3,
        ),
    }
    report = run_eval.build_report(records, "gemini", "gemini-test-model")

    assert "winner: **hybrid**" in report
    assert "winner: **vector**" not in report
    assert "gemini-test-model" in report
    assert (
        "Selection rule: citation correctness, then correct refusal rate, "
        "then Hit@5, then lower p95 latency"
    ) in report


def test_metrics_exclude_errors_from_quality_denominators() -> None:
    records = [
        {
            "expected_docs": ["policy.md"],
            "retrieved_docs": ["policy.md"],
            "answerable": True,
            "hit": True,
            "citation_correct": True,
            "refusal_correct": None,
            "latency_seconds": 2.0,
            "tokens": 40,
            "error": "",
        },
        {
            "expected_docs": [],
            "retrieved_docs": [],
            "answerable": False,
            "hit": False,
            "citation_correct": False,
            "refusal_correct": True,
            "latency_seconds": 4.0,
            "tokens": 20,
            "error": "",
        },
        {
            "expected_docs": ["policy.md"],
            "retrieved_docs": [],
            "answerable": False,
            "hit": False,
            "citation_correct": False,
            "refusal_correct": False,
            "latency_seconds": 100.0,
            "tokens": 1000,
            "error": "Provider request failed",
        },
    ]

    metrics = run_eval._metrics(records)

    assert metrics["total_questions"] == 3
    assert metrics["successful_evaluations"] == 2
    assert metrics["errored_evaluations"] == 1
    assert metrics["coverage"] == 2 / 3
    assert metrics["successful_unanswerable_questions"] == 1
    assert metrics["hit_at_5"] == 1.0
    assert metrics["all_expected_docs_hit_at_5"] == 1.0
    assert metrics["all_expected_docs_hit_at_5_count"] == 1
    assert metrics["labeled_retrieval_questions"] == 1
    assert metrics["citation_correctness"] == 0.5
    assert metrics["citation_correct_count"] == 1
    assert metrics["correct_refusal_rate"] == 1.0
    assert metrics["correct_refusal_count"] == 1
    assert metrics["p50_seconds"] == 2.0
    assert metrics["p95_seconds"] == 4.0
    assert metrics["tokens_per_question"] == 30.0


def test_all_expected_docs_hit_at_5_when_every_expected_doc_is_retrieved() -> None:
    metrics = run_eval._metrics([
        {
            "expected_docs": ["policy.md", "addendum.md"],
            "retrieved_docs": ["policy.md", "addendum.md"],
            "hit": True,
            "answerable": True,
            "citation_correct": True,
            "refusal_correct": None,
            "latency_seconds": 1.0,
            "tokens": 1,
            "error": "",
        }
    ])

    assert metrics["all_expected_docs_hit_at_5"] == 1.0
    assert metrics["all_expected_docs_hit_at_5_count"] == 1
    assert metrics["labeled_retrieval_questions"] == 1


def test_all_expected_docs_hit_at_5_fails_when_one_of_two_is_missing() -> None:
    metrics = run_eval._metrics([
        {
            "expected_docs": ["policy.md", "addendum.md"],
            "retrieved_docs": ["policy.md"],
            "hit": True,
            "answerable": True,
            "citation_correct": True,
            "refusal_correct": None,
            "latency_seconds": 1.0,
            "tokens": 1,
            "error": "",
        }
    ])

    assert metrics["hit_at_5"] == 1.0
    assert metrics["all_expected_docs_hit_at_5"] == 0.0
    assert metrics["all_expected_docs_hit_at_5_count"] == 0
    assert metrics["labeled_retrieval_questions"] == 1


def test_all_expected_docs_hit_at_5_is_undefined_without_expected_docs() -> None:
    metrics = run_eval._metrics([
        {
            "expected_docs": [],
            "retrieved_docs": ["policy.md"],
            "hit": False,
            "answerable": True,
            "citation_correct": True,
            "refusal_correct": None,
            "latency_seconds": 1.0,
            "tokens": 1,
            "error": "",
        }
    ])

    assert metrics["all_expected_docs_hit_at_5"] is None
    assert metrics["all_expected_docs_hit_at_5_count"] == 0
    assert metrics["labeled_retrieval_questions"] == 0


def test_all_expected_docs_hit_at_5_excludes_provider_errors() -> None:
    metrics = run_eval._metrics([
        {
            "expected_docs": ["policy.md"],
            "retrieved_docs": ["policy.md"],
            "hit": True,
            "answerable": True,
            "citation_correct": True,
            "refusal_correct": None,
            "latency_seconds": 1.0,
            "tokens": 1,
            "error": "",
        },
        {
            "expected_docs": ["addendum.md"],
            "retrieved_docs": [],
            "hit": False,
            "answerable": True,
            "citation_correct": False,
            "refusal_correct": None,
            "latency_seconds": 0.0,
            "tokens": 0,
            "error": "Provider request failed",
        },
    ])

    assert metrics["all_expected_docs_hit_at_5"] == 1.0
    assert metrics["all_expected_docs_hit_at_5_count"] == 1
    assert metrics["labeled_retrieval_questions"] == 1


def test_report_shows_na_and_lists_errors_without_successes() -> None:
    results = {
        method: [{"question_id": "q-error", "error": "Malformed response"}]
        for method in run_eval.METHODS
    }

    report = run_eval.build_report(results, "gemini", "gemini-test-model")

    assert (
        "| keyword | 1 | 0 | 1 | 0.0% (0/1) | N/A (0/0) | N/A (0/0) | "
        "N/A (0/0) | N/A (0/0) | N/A | N/A | N/A |"
    ) in report
    assert "Coverage (successful/total)" in report
    assert "Hit@5 (hit/labeled)" in report
    assert "All expected docs hit@5 (complete/labeled)" in report
    assert "Citation correctness (correct/successful)" in report
    assert "Correct refusal (correct/unanswerable successful)" in report
    assert "winner: **N/A** (no successful evaluations)" in report
    assert "N/A ranks below any valid value" in report
    assert "Exact ties follow method order: keyword, vector, hybrid" in report
    assert "**q-error** (keyword): Malformed response" in report
    assert "## Failures to inspect" in report
    assert "Found 0 failures." in report


def test_zero_eligible_retrieval_and_refusal_questions_display_na() -> None:
    record = _report_case(
        "q-unanswerable",
        expected_docs=[],
        retrieved_docs=[],
        cited_docs=[],
        answerable=False,
        abstained=True,
    )
    metrics = run_eval._metrics([record])
    results = {method: [record] for method in run_eval.METHODS}

    report = run_eval.build_report(results, "gemini", "gemini-test-model")

    assert metrics["coverage"] == 1.0
    assert metrics["hit_at_5"] is None
    assert metrics["all_expected_docs_hit_at_5"] is None
    assert metrics["citation_correctness"] == 1.0
    assert metrics["correct_refusal_rate"] == 1.0
    assert (
        "| keyword | 1 | 1 | 0 | 100.0% (1/1) | N/A (0/0) | N/A (0/0) | "
        "100.0% (1/1) | 100.0% (1/1) | 1.00 | 1.00 | 1.0 |"
    ) in report


def test_correct_refusal_is_na_without_successful_unanswerable_questions() -> None:
    record = _report_case(
        "q-answerable",
        expected_docs=["policy.md"],
        retrieved_docs=["policy.md"],
        cited_docs=["policy.md"],
        answerable=True,
    )

    metrics = run_eval._metrics([record])

    assert metrics["successful_unanswerable_questions"] == 0
    assert metrics["correct_refusal_rate"] is None
    assert metrics["correct_refusal_count"] == 0


def test_empty_results_render_undefined_metrics_as_na() -> None:
    results = {method: [] for method in run_eval.METHODS}
    metrics = run_eval._metrics([])

    report = run_eval.build_report(results, "gemini", "gemini-test-model")

    assert metrics["coverage"] is None
    assert metrics["hit_at_5"] is None
    assert metrics["all_expected_docs_hit_at_5"] is None
    assert metrics["citation_correctness"] is None
    assert metrics["correct_refusal_rate"] is None
    assert (
        "| keyword | 0 | 0 | 0 | N/A (0/0) | N/A (0/0) | N/A (0/0) | "
        "N/A (0/0) | N/A (0/0) | N/A | N/A | N/A |"
    ) in report


def test_winner_ranks_na_after_valid_scores_and_uses_method_order() -> None:
    results = {
        "keyword": [
            _report_case(
                "q-answerable",
                expected_docs=["policy.md"],
                retrieved_docs=["policy.md"],
                cited_docs=[],
                answerable=True,
            )
        ],
        "vector": [
            _report_case(
                "q-unanswerable",
                expected_docs=[],
                retrieved_docs=[],
                cited_docs=[],
                answerable=False,
                abstained=False,
            )
        ],
        "hybrid": [
            _report_case(
                "q-unanswerable",
                expected_docs=[],
                retrieved_docs=[],
                cited_docs=[],
                answerable=False,
                abstained=False,
            )
        ],
    }

    report = run_eval.build_report(results, "gemini", "gemini-test-model")

    assert "winner: **vector**" in report


def test_failure_cases_exclude_passing_and_provider_error_records() -> None:
    cases = [
        _report_case(
            "q-pass",
            expected_docs=["policy.md"],
            retrieved_docs=["policy.md"],
            cited_docs=["policy.md"],
            answerable=True,
        ),
        _report_case(
            "q-conflict",
            expected_docs=["policy.md"],
            retrieved_docs=["policy.md"],
            cited_docs=["policy.md"],
            answerable=True,
            conflict=True,
        ),
        _report_case(
            "q-provider-error",
            expected_docs=["policy.md"],
            retrieved_docs=[],
            cited_docs=[],
            answerable=True,
            abstained=True,
            error="Provider request failed",
        ),
    ]
    results = {method: cases for method in run_eval.METHODS}

    report = run_eval.build_report(results, "gemini", "gemini-test-model")
    failures_section = report.split("## Failures to inspect", 1)[1]

    assert "Found 1 failure(s); showing all." in failures_section
    assert (
        "- **q-conflict** (Question q-conflict?) Expected docs: ['policy.md']; "
        "failure analysis: incorrect conflict handling "
        "(expected conflict: False; evaluation: True)."
    ) in failures_section
    assert "q-pass" not in failures_section
    assert "q-provider-error" not in failures_section
    assert "**q-provider-error** (keyword): Provider request failed" in report


def test_failure_report_counts_fewer_than_five_and_shows_categories() -> None:
    cases = [
        _report_case(
            "q-retrieval",
            expected_docs=["policy.md"],
            retrieved_docs=["other.md"],
            cited_docs=["other.md"],
            answerable=True,
        ),
        _report_case(
            "q-citation",
            expected_docs=["policy.md"],
            retrieved_docs=["policy.md"],
            cited_docs=["other.md"],
            answerable=True,
        ),
        _report_case(
            "q-abstention",
            expected_docs=["policy.md"],
            retrieved_docs=["policy.md"],
            cited_docs=[],
            answerable=True,
            abstained=True,
        ),
        _report_case(
            "q-conflict",
            expected_docs=["policy.md"],
            retrieved_docs=["policy.md"],
            cited_docs=["policy.md"],
            answerable=True,
            conflict=True,
        ),
    ]
    results = {method: cases for method in run_eval.METHODS}

    report = run_eval.build_report(results, "gemini", "gemini-test-model")
    failures_section = report.split("## Failures to inspect", 1)[1]

    assert "Found 4 failure(s); showing all." in failures_section
    assert failures_section.count("- **q-") == 4
    assert (
        "failure analysis: retrieval miss "
        "(missing expected docs: ['policy.md']), citation error "
        "(expected citations: ['policy.md']; found: ['other.md'])."
    ) in failures_section
    assert (
        "failure analysis: citation error "
        "(expected citations: ['policy.md']; found: ['other.md'])."
    ) in failures_section
    assert (
        "failure analysis: incorrect abstention "
        "(expected to answer; evaluation abstained)."
    ) in failures_section
    assert (
        "failure analysis: incorrect conflict handling "
        "(expected conflict: False; evaluation: True)."
    ) in failures_section
