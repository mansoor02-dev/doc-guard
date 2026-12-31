from contextlib import contextmanager, nullcontext
from types import SimpleNamespace
import json
from pathlib import Path

import pytest

from eval import run_eval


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
