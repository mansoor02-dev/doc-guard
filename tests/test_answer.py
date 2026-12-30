from unittest.mock import Mock
from uuid import UUID

import pytest
from fastapi.testclient import TestClient

from app import db
from app.answering import service
from app.llm.client import (
    Generation,
    LLMInvalidResponseError,
    LLMRateLimitError,
    LLMTimeoutError,
)
from app.main import app
from app.retrieval import Passage


def _passage(chunk_id: int, document_id: str, name: str) -> Passage:
    return Passage(
        chunk_id=chunk_id,
        document_id=UUID(document_id),
        document_name=name,
        version=1,
        page=1,
        text=f"Evidence {chunk_id}",
        score=0.8,
    )


def _one_passage() -> list[Passage]:
    return [_passage(10, "00000000-0000-0000-0000-000000000001", "policy.md")]


def _patch_provider(monkeypatch: pytest.MonkeyPatch, text: str) -> Mock:
    provider = Mock()
    provider.generate.return_value = Generation(text, "gemini", 10, 5)
    factory = Mock(return_value=provider)
    monkeypatch.setattr(service, "create_provider", factory)
    return provider


def test_invented_citation_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(service, "search", Mock(return_value=_one_passage()))
    _patch_provider(
        monkeypatch,
        '{"answer":"invented","citation_ids":[999],"conflict":false,"abstained":false}',
    )

    with pytest.raises(LLMInvalidResponseError, match="not retrieved"):
        service.answer_question("question", provider="gemini")


def test_abstention_when_no_evidence(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(service, "search", Mock(return_value=[]))
    provider = Mock(side_effect=AssertionError("LLM must not be called"))
    monkeypatch.setattr(service, "create_provider", provider)

    result = service.answer_question("unknown question", provider="gemini")

    assert result.abstained
    assert result.answer == service.NO_ANSWER
    assert result.citations == []
    provider.assert_not_called()


def test_conflict_needs_two_documents(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(service, "search", Mock(return_value=_one_passage()))
    _patch_provider(
        monkeypatch,
        '{"answer":"conflict","citation_ids":[10],"conflict":true,"abstained":false}',
    )

    with pytest.raises(LLMInvalidResponseError, match="at least two documents"):
        service.answer_question("question", provider="gemini")


def test_conflict_citing_two_documents_is_accepted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    passages = [
        _passage(10, "00000000-0000-0000-0000-000000000001", "policy-a.md"),
        _passage(11, "00000000-0000-0000-0000-000000000002", "policy-b.md"),
    ]
    monkeypatch.setattr(service, "search", Mock(return_value=passages))
    _patch_provider(
        monkeypatch,
        '{"answer":"The documents conflict","citation_ids":[10,11],'
        '"conflict":true,"abstained":false}',
    )

    result = service.answer_question("question", provider="gemini")

    assert result.conflict
    assert result.citations == passages


@pytest.mark.parametrize(
    ("error", "status", "retry_after"),
    [
        (LLMTimeoutError("timeout"), 504, None),
        (LLMRateLimitError("limited"), 503, "30"),
    ],
)
def test_answer_endpoint_maps_timeout_and_rate_limit(
    monkeypatch: pytest.MonkeyPatch,
    error: Exception,
    status: int,
    retry_after: str | None,
) -> None:
    class FakePool:
        def open(self) -> None:
            pass

        def close(self) -> None:
            pass

    monkeypatch.setattr(db, "pool", FakePool())
    monkeypatch.setattr("app.main.load_model", lambda: None)
    monkeypatch.setattr(
        service,
        "answer_question",
        Mock(side_effect=error),
    )

    with TestClient(app) as client:
        response = client.post("/ask", json={"question": "How long?"})

    assert response.status_code == status
    assert response.headers.get("retry-after") == retry_after


def test_bad_json_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(service, "search", Mock(return_value=_one_passage()))
    _patch_provider(monkeypatch, "{not valid json")

    with pytest.raises(LLMInvalidResponseError, match="malformed answer JSON"):
        service.answer_question("question", provider="gemini")
