from importlib import import_module
from uuid import UUID

import pytest

from app.retrieval import Passage


search_module = import_module("app.retrieval.search")


def _passage(chunk_id: int, name: str) -> Passage:
    return Passage(
        chunk_id=chunk_id,
        document_id=UUID(int=chunk_id),
        document_name=name,
        version=1,
        page=1,
        text=f"passage {chunk_id}",
        score=0.0,
    )


def test_hybrid_search_fuses_keyword_and_vector_ranks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    keyword = [_passage(1, "keyword.md"), _passage(2, "second.md")]
    vector = [_passage(2, "second.md"), _passage(3, "vector.md")]

    def fake_keyword(query: str, limit: int) -> list[Passage]:
        assert query == "policy query"
        assert limit == 3
        return keyword

    def fake_vector(query: str, limit: int) -> list[Passage]:
        assert query == "policy query"
        assert limit == 3
        return vector

    monkeypatch.setattr(search_module, "_keyword_search", fake_keyword)
    monkeypatch.setattr(search_module, "_vector_search", fake_vector)

    results = search_module.search("policy query", "hybrid", 3)

    assert [item.chunk_id for item in results] == [2, 1, 3]
    assert results[0].score > results[1].score


@pytest.mark.parametrize("query,limit", [("   ", 5), ("question", 0)])
def test_search_rejects_empty_query_and_nonpositive_limit(
    query: str,
    limit: int,
) -> None:
    with pytest.raises(ValueError):
        search_module.search(query, "keyword", limit)
