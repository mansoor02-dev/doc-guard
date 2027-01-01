from dataclasses import replace
from importlib import import_module
from types import SimpleNamespace
from unittest.mock import MagicMock
from uuid import UUID

import pytest
from pydantic import ValidationError

from app.config import Settings, settings
from app.retrieval import Passage


search_module = import_module("app.retrieval.search")


def test_context_budget_default_and_mmr_lambda_bounds() -> None:
    config = Settings(database_url="postgresql://localhost/docguard")

    assert config.mmr_lambda == 0.7
    assert config.context_max_chars == 6000
    assert Settings(
        database_url="postgresql://localhost/docguard",
        mmr_lambda=0.0,
    ).mmr_lambda == 0.0
    assert Settings(
        database_url="postgresql://localhost/docguard",
        mmr_lambda=1.0,
    ).mmr_lambda == 1.0
    with pytest.raises(ValidationError):
        Settings(database_url="postgresql://localhost/docguard", mmr_lambda=-0.1)
    with pytest.raises(ValidationError):
        Settings(database_url="postgresql://localhost/docguard", mmr_lambda=1.1)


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
    expansion_calls: list[list[Passage]] = []
    monkeypatch.setattr(settings, "vector_min_similarity", 0.5, raising=False)
    monkeypatch.setattr(settings, "mmr_lambda", 0.7, raising=False)
    monkeypatch.setattr(search_module, "embed", lambda _texts: [[1.0, 0.0]])
    monkeypatch.setattr(search_module, "_keyword_search", lambda _query, _limit: keyword)
    monkeypatch.setattr(
        search_module,
        "_vector_search",
        lambda _query, _limit, _query_vector=None: vector,
    )
    monkeypatch.setattr(
        search_module,
        "expand_with_neighbors",
        lambda passages: expansion_calls.append(passages) or passages,
    )

    results = search_module.search("retention", "hybrid", 3)

    assert [passage.chunk_id for passage in results] == [2, 1, 3]
    assert len(expansion_calls) == 1
    assert [passage.chunk_id for passage in expansion_calls[0]] == [2, 1, 3]


@pytest.mark.parametrize(("limit", "expected_candidate_limit"), [(5, 20), (25, 25)])
def test_hybrid_retrieval_uses_candidate_pool(
    monkeypatch: pytest.MonkeyPatch,
    limit: int,
    expected_candidate_limit: int,
) -> None:
    calls: list[tuple[str, int]] = []
    monkeypatch.setattr(settings, "retrieval_candidate_pool", 20, raising=False)
    monkeypatch.setattr(settings, "vector_min_similarity", 0.5, raising=False)
    monkeypatch.setattr(search_module, "embed", lambda _texts: [[1.0, 0.0]])
    monkeypatch.setattr(
        search_module,
        "_keyword_search",
        lambda *args: calls.append(("keyword", args[1])) or [],
    )
    monkeypatch.setattr(
        search_module,
        "_vector_search",
        lambda *args: calls.append(("vector", args[1])) or [],
    )

    assert search_module.search("retention", "hybrid", limit) == []

    assert calls == [
        ("keyword", expected_candidate_limit),
        ("vector", expected_candidate_limit),
    ]


def test_hybrid_retrieval_embeds_query_once_and_reuses_vector(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    query_vector = [0.25, 0.75]
    embedding_calls: list[list[str]] = []
    vector_search_calls: list[list[float] | None] = []

    def fake_embed(texts: list[str]) -> list[list[float]]:
        embedding_calls.append(texts)
        return [query_vector]

    def fake_vector_search(
        _query: str,
        _limit: int,
        vector: list[float] | None = None,
    ) -> list[Passage]:
        vector_search_calls.append(vector)
        return []

    monkeypatch.setattr(search_module, "embed", fake_embed)
    monkeypatch.setattr(search_module, "_keyword_search", lambda *_args: [])
    monkeypatch.setattr(search_module, "_vector_search", fake_vector_search)

    assert search_module.search("retention", "hybrid", 3) == []

    assert embedding_calls == [["retention"]]
    assert vector_search_calls == [query_vector]


def test_hybrid_top_k_limits_selected_passages(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    candidates = [_passage(1, "one.md", 0.9), _passage(2, "two.md", 0.8)]
    selected_passages: list[list[Passage]] = []
    monkeypatch.setattr(settings, "retrieval_candidate_pool", 20, raising=False)
    monkeypatch.setattr(settings, "vector_min_similarity", 0.5, raising=False)
    monkeypatch.setattr(settings, "mmr_lambda", 0.7, raising=False)
    monkeypatch.setattr(search_module, "embed", lambda _texts: [[1.0, 0.0]])
    monkeypatch.setattr(search_module, "_keyword_search", lambda *_args: candidates)
    monkeypatch.setattr(search_module, "_vector_search", lambda *_args: [])

    def expand(passages: list[Passage]) -> list[Passage]:
        selected_passages.append(list(passages))
        return [
            *passages,
            replace(candidates[1], is_neighbor=True, neighbor_of=1),
        ]

    monkeypatch.setattr(search_module, "expand_with_neighbors", expand)

    results = search_module.search("retention", "hybrid", 1)

    assert len(selected_passages[0]) == 1
    assert not selected_passages[0][0].is_neighbor
    assert [passage.is_neighbor for passage in results] == [False, True]


def test_rrf_deduplicates_text_within_document_and_keeps_metadata() -> None:
    document_id = UUID(int=1)
    repeated = replace(
        _passage(1, "policy.md", 0.8),
        document_id=document_id,
        text="same text",
        chunk_index=4,
        embedding="[0.1, 0.2]",
    )
    duplicate_text = replace(
        _passage(2, "policy.md", 0.7),
        document_id=document_id,
        text="same text",
    )
    another_document = replace(
        _passage(3, "other.md", 0.6),
        document_id=UUID(int=3),
        text="same text",
    )
    later_unique = replace(
        _passage(4, "policy.md", 0.5),
        document_id=document_id,
        text="different text",
    )

    results = search_module._reciprocal_rank_fusion(
        [[repeated, duplicate_text, another_document, later_unique]],
        3,
    )

    assert [passage.chunk_id for passage in results] == [1, 3, 4]
    assert results[0].chunk_index == 4
    assert results[0].embedding == "[0.1, 0.2]"


@pytest.mark.parametrize("method", ["keyword", "vector"])
def test_search_rows_include_chunk_metadata(
    monkeypatch: pytest.MonkeyPatch,
    method: str,
) -> None:
    row = (
        1,
        UUID(int=1),
        "policy.md",
        2,
        3,
        "retention details",
        0.8,
        4,
        "[0.1, 0.2]",
    )
    cursor = MagicMock()
    cursor.execute.return_value = cursor
    cursor.fetchall.return_value = [row]
    connection = MagicMock()
    connection.__enter__.return_value = cursor
    monkeypatch.setattr(
        search_module.db,
        "pool",
        SimpleNamespace(connection=lambda: connection),
    )
    if method == "vector":
        monkeypatch.setattr(
            search_module,
            "embed",
            lambda texts: [[0.1, 0.2] for _ in texts],
        )

    results = (
        search_module._keyword_search("retention", 1)
        if method == "keyword"
        else search_module._vector_search("retention", 1)
    )

    assert results[0].chunk_index == 4
    assert results[0].embedding == "[0.1, 0.2]"
    query = cursor.execute.call_args.args[0]
    assert "c.chunk_index, c.embedding" in query
