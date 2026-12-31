from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient

from app import db
from app.answering import service
from app.llm.client import LLMRateLimitError, LLMTimeoutError
from app.main import app

pytestmark = pytest.mark.usefixtures("stub_embedding_model")

def test_ask_returns_existing_fields_and_metrics(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class LifecyclePool:
        def open(self) -> None:
            pass

        def close(self) -> None:
            pass

    monkeypatch.setattr(db, "pool", LifecyclePool())
    monkeypatch.setattr(
        service,
        "answer_question",
        lambda *args, **kwargs: SimpleNamespace(
            answer="Retention is 30 days.",
            citations=[
                SimpleNamespace(
                    chunk_id=10,
                    document_name="policy.txt",
                    version=1,
                    page=2,
                    text="Retention is 30 days.",
                )
            ],
            conflict=False,
            abstained=False,
            provider="gemini",
            retrieval_method="hybrid",
            prompt_tokens=12,
            completion_tokens=8,
            retrieval_time_ms=1.5,
            generation_time_ms=2.5,
            total_time_ms=4.5,
            retrieved_passage_count=3,
            retrieved_document_count=2,
            citation_count=1,
            cited_document_count=1,
        ),
    )

    with TestClient(app) as client:
        response = client.post("/ask", json={"question": "How long is retention?"})

    assert response.status_code == 200
    assert response.json() == {
        "answer": "Retention is 30 days.",
        "citations": [
            {
                "passage_id": 10,
                "document": "policy.txt",
                "version": 1,
                "page": 2,
                "text": "Retention is 30 days.",
            }
        ],
        "conflict": False,
        "abstained": False,
        "provider": "gemini",
        "retrieval": "hybrid",
        "usage": {
            "prompt_tokens": 12,
            "completion_tokens": 8,
            "total_tokens": 20,
        },
        "metrics": {
            "retrieval_time_ms": 1.5,
            "generation_time_ms": 2.5,
            "total_time_ms": 4.5,
            "retrieved_passage_count": 3,
            "retrieved_document_count": 2,
            "citation_count": 1,
            "cited_document_count": 1,
        },
    }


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
