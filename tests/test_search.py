from importlib import import_module
from uuid import UUID

import pytest

from app.config import settings
from app.retrieval import Passage


search_module = import_module("app.retrieval.search")


def _passage(chunk_id: int, name: str, score: float) -> Passage:
    return Passage(
        chunk_id=chunk_id,
        document_id=UUID(int=chunk_id),
        document_name=name,
        version=1,
        page=1,
        text=f"passage {chunk_id}",
        score=score,
    )


def test_keyword_retrieval(monkeypatch: pytest.MonkeyPatch) -> None:
    expected = [_passage(1, "policy.md", 0.9)]
    monkeypatch.setattr(
        search_module,
        "_keyword_search",
        lambda query, limit: expected if query == "retention" and limit == 5 else [],
    )

    assert search_module.search("retention", "keyword", 5) == expected


def test_vector_retrieval_filters_below_threshold(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "vector_min_similarity", 0.5, raising=False)
    monkeypatch.setattr(
        search_module,
        "_vector_search",
        lambda _query, _limit: [
            _passage(1, "unrelated.md", 0.49),
            _passage(2, "policy.md", 0.7),
        ],
    )

    results = search_module.search("retention", "vector", 5)

    assert [passage.chunk_id for passage in results] == [2]


def test_hybrid_retrieval_fuses_results(monkeypatch: pytest.MonkeyPatch) -> None:
    keyword = [_passage(1, "keyword.md", 0.8), _passage(2, "shared.md", 0.7)]
    vector = [_passage(2, "shared.md", 0.9), _passage(3, "vector.md", 0.6)]
    monkeypatch.setattr(settings, "vector_min_similarity", 0.5, raising=False)
    monkeypatch.setattr(search_module, "_keyword_search", lambda _query, _limit: keyword)
    monkeypatch.setattr(search_module, "_vector_search", lambda _query, _limit: vector)

    results = search_module.search("retention", "hybrid", 3)

    assert [passage.chunk_id for passage in results] == [2, 1, 3]
