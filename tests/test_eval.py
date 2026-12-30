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
