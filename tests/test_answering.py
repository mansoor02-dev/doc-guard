import json
from dataclasses import replace
from importlib import import_module
from unittest.mock import Mock
from uuid import UUID

import pytest
from fastapi.testclient import TestClient

from app import db
from app.answering import service
from app.api import answers as answers_api
from app.llm.client import (
    Generation,
    LLMInvalidResponseError,
    LLMRateLimitError,
    LLMTimeoutError,
)
from app.main import app
from app.retrieval import Passage


search_module = import_module("app.retrieval.search")


def _passages() -> list[Passage]:
    return [
        Passage(
            chunk_id=10,
            document_id=UUID("00000000-0000-0000-0000-000000000001"),
            document_name="policy.md",
            version=2,
            page=1,
            text="The policy says 30 days.",
            score=0.8,
        )
    ]


def _patch_provider(
    monkeypatch: pytest.MonkeyPatch,
    generation: Generation,
) -> Mock:
    provider = Mock()
    provider.generate.return_value = generation
    factory = Mock(return_value=provider)
    monkeypatch.setattr(service, "create_provider", factory)
    return factory


def test_answer_validates_and_returns_only_retrieved_citations(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    passages = _passages()
    monkeypatch.setattr(service, "search", Mock(return_value=passages))
    provider_factory = _patch_provider(
        monkeypatch,
        Generation(
            json.dumps(
                {
                    "answer": "30 days",
                    "citation_ids": [10],
                    "conflict": False,
                    "abstained": False,
                }
            ),
            "gemini",
            20,
            5,
        ),
    )

    result = service.answer_question("How long?", provider="gemini")

    assert result.answer == "30 days"
    assert result.citations == passages
    assert (result.prompt_tokens, result.completion_tokens) == (20, 5)
    provider_factory.assert_called_once_with("gemini")


def test_answer_rejects_citation_outside_retrieved_passages(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(service, "search", Mock(return_value=_passages()))
    _patch_provider(
        monkeypatch,
        Generation(
            '{"answer":"wrong","citation_ids":[999],"conflict":false,"abstained":false}',
            "gemini",
            1,
            1,
        ),
    )

    with pytest.raises(LLMInvalidResponseError, match="not retrieved"):
        service.answer_question("question", provider="gemini")


def test_conflict_requires_citations_from_distinct_documents(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    passages = _passages() + [
        Passage(
            chunk_id=11,
            document_id=UUID("00000000-0000-0000-0000-000000000002"),
            document_name="another-policy.md",
            version=1,
            page=2,
            text="The policy says 60 days.",
            score=0.7,
        )
    ]
    monkeypatch.setattr(service, "search", Mock(return_value=passages))
    _patch_provider(
        monkeypatch,
        Generation(
            '{"answer":"Conflicting limits","citation_ids":[10],"conflict":true,"abstained":false}',
            "gemini",
            1,
            1,
        ),
    )

    with pytest.raises(LLMInvalidResponseError, match="at least two documents"):
        service.answer_question("question", provider="gemini")


def test_answer_without_retrieval_abstains_without_calling_llm(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(service, "search", Mock(return_value=[]))
    provider_factory = Mock(
        side_effect=AssertionError("Provider should not be created without evidence")
    )
    monkeypatch.setattr(
        service,
        "create_provider",
        provider_factory,
    )

    result = service.answer_question("unknown question")

    assert result.abstained
    assert not result.citations
    provider_factory.assert_not_called()


def test_answer_abstains_when_retrieval_rejects_all_evidence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    unrelated = replace(_passages()[0], score=0.2)
    monkeypatch.setattr(service.settings, "vector_min_similarity", 0.5, raising=False)
    monkeypatch.setattr(search_module, "_keyword_search", lambda _query, _limit: [])
    monkeypatch.setattr(
        search_module,
        "_vector_search",
        lambda _query, _limit: [unrelated],
    )
    provider_factory = Mock(
        side_effect=AssertionError("Provider should not receive rejected evidence")
    )
    monkeypatch.setattr(
        service,
        "create_provider",
        provider_factory,
    )

    result = service.answer_question("an unrelated question", provider="gemini")

    assert result.answer == service.NO_ANSWER
    assert result.abstained
    assert result.citations == []
    assert result.retrieved == []
    provider_factory.assert_not_called()


class FakePool:
    def open(self) -> None:
        pass

    def close(self) -> None:
        pass


@pytest.mark.parametrize(
    ("error", "expected_status"),
    [
        (LLMRateLimitError("limited"), 503),
        (LLMTimeoutError("timeout"), 504),
    ],
)
def test_ask_endpoint_maps_provider_failures(
    monkeypatch: pytest.MonkeyPatch,
    error: Exception,
    expected_status: int,
) -> None:
    monkeypatch.setattr(db, "pool", FakePool())

    def fail(question: str, **kwargs):
        assert question == "How long?"
        assert kwargs["provider"] is None
        raise error

    monkeypatch.setattr(answers_api.service, "answer_question", fail)

    with TestClient(app) as client:
        response = client.post("/ask", json={"question": "How long?"})

    assert response.status_code == expected_status
    if expected_status == 503:
        assert response.headers["retry-after"] == "30"


def test_ask_endpoint_accepts_provider_switch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[dict[str, object]] = []

    def fake_answer(question: str, **kwargs) -> service.AnswerResult:
        calls.append({"question": question, **kwargs})
        return service.AnswerResult(
            answer="answer",
            citations=_passages(),
            retrieved=_passages(),
            conflict=False,
            abstained=False,
            provider="openrouter",
            retrieval_method="keyword",
            prompt_tokens=3,
            completion_tokens=1,
        )

    monkeypatch.setattr(db, "pool", FakePool())
    monkeypatch.setattr(answers_api.service, "answer_question", fake_answer)

    with TestClient(app) as client:
        response = client.post(
            "/ask",
            json={
                "question": "How long?",
                "provider": "openrouter",
                "retrieval": "keyword",
            },
        )

    assert response.status_code == 200
    assert calls == [
        {
            "question": "How long?",
            "provider": "openrouter",
            "retrieval_method": "keyword",
            "top_k": 5,
        }
    ]
    assert response.json()["usage"]["total_tokens"] == 4
