from importlib import import_module
from types import SimpleNamespace
from uuid import UUID

import pytest

from app.retrieval import Passage


run_eval_module = import_module("eval.run_eval")


def test_evaluation_hit_uses_only_selected_passages(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    selected = Passage(
        chunk_id=1,
        document_id=UUID(int=1),
        document_name="selected.md",
        version=1,
        page=1,
        text="selected",
        score=1.0,
    )
    neighbor = Passage(
        chunk_id=2,
        document_id=UUID(int=2),
        document_name="neighbor.md",
        version=1,
        page=1,
        text="neighbor",
        score=0.0,
        is_neighbor=True,
    )
    monkeypatch.setattr(
        run_eval_module,
        "answer_question",
        lambda *_args, **_kwargs: SimpleNamespace(
            answer="answer",
            retrieved=[selected, neighbor],
            citations=[],
            conflict=False,
            abstained=True,
            prompt_tokens=0,
            completion_tokens=0,
        ),
    )

    result = run_eval_module._evaluate_question(
        {
            "id": "Q1",
            "question": "Question?",
            "expected_docs": ["neighbor.md"],
            "answerable": False,
            "conflict": False,
        },
        "hybrid",
        "openrouter",
    )

    assert result["retrieved_docs"] == ["selected.md"]
    assert result["hit"] is False
