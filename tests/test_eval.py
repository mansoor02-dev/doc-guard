from types import SimpleNamespace
import json
from pathlib import Path

from eval import run_eval


def test_evaluation_has_34_questions_and_conflicts() -> None:
    questions_file = Path(__file__).resolve().parents[1] / "eval" / "questions.jsonl"
    questions = [
        json.loads(line)
        for line in questions_file.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    assert len(questions) == 34
    assert sum(question["conflict"] for question in questions) >= 4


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
    assert metrics["hit_at_5"] == 1.0
    assert metrics["all_expected_docs_hit_at_5"] == 1.0
    assert metrics["all_expected_docs_hit_at_5_count"] == 1
    assert metrics["labeled_retrieval_questions"] == 1
    assert metrics["citation_correctness"] == 0.5
    assert metrics["correct_refusal_rate"] == 1.0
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
        "| keyword | 1 | 0 | 1 | 0.0% | N/A (0/0) | N/A (0/0) | "
        "N/A | N/A | N/A | N/A | N/A |"
    ) in report
    assert "Hit@5 (hits/eligible)" in report
    assert "All expected docs hit@5 (complete/eligible)" in report
    assert "winner: **N/A** (no successful evaluations)" in report
    assert "**q-error** (keyword): Malformed response" in report
    assert "## Failures to inspect" in report
    assert "Found 0 failures." in report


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
        "retrieved docs: ['policy.md']; cited docs: ['policy.md']; "
        "failure category: incorrect conflict classification."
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
    assert "failure category: retrieval miss, citation error." in failures_section
    assert "failure category: citation error." in failures_section
    assert "failure category: citation error, incorrect abstention." in failures_section
    assert "failure category: incorrect conflict classification." in failures_section
