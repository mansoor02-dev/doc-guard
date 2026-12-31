from contextlib import contextmanager, nullcontext
from types import SimpleNamespace
import json
from pathlib import Path

import pytest

from eval import run_eval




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
