from importlib import import_module
from uuid import UUID, uuid4

import pytest
from psycopg_pool import ConnectionPool

from app.config import Settings, settings
from app.retrieval import Passage


search_module = import_module("app.retrieval.search")


def _passage(chunk_id: int, name: str, score: float = 0.0) -> Passage:
    return Passage(
        chunk_id=chunk_id,
        document_id=UUID(int=chunk_id),
        document_name=name,
        version=1,
        page=1,
        text=f"passage {chunk_id}",
        score=score,
    )


def test_hybrid_search_fuses_keyword_and_vector_ranks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    keyword = [_passage(1, "keyword.md"), _passage(2, "second.md")]
    vector = [
        _passage(2, "second.md", score=0.8),
        _passage(3, "vector.md", score=0.7),
    ]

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


def test_vector_search_filters_candidates_below_threshold(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "vector_min_similarity", 0.5, raising=False)
    monkeypatch.setattr(
        search_module,
        "_vector_search",
        lambda _query, _limit: [
            _passage(1, "unrelated.md", score=0.49),
            _passage(2, "relevant.md", score=0.7),
        ],
    )

    results = search_module.search("policy query", "vector", 5)

    assert [item.chunk_id for item in results] == [2]


def test_vector_similarity_threshold_includes_boundary(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "vector_min_similarity", 0.5, raising=False)
    monkeypatch.setattr(
        search_module,
        "_vector_search",
        lambda _query, _limit: [
            _passage(1, "at-threshold.md", score=0.5),
            _passage(2, "below-threshold.md", score=0.499999),
        ],
    )

    results = search_module.search("policy query", "vector", 5)

    assert [item.chunk_id for item in results] == [1]


def test_hybrid_search_keeps_keyword_evidence_and_rejects_irrelevant_vector(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "vector_min_similarity", 0.5, raising=False)
    keyword_passage = _passage(1, "keyword.md", score=0.01)
    vector_passage = _passage(2, "unrelated.md", score=0.2)
    monkeypatch.setattr(
        search_module,
        "_keyword_search",
        lambda _query, _limit: [keyword_passage],
    )
    monkeypatch.setattr(
        search_module,
        "_vector_search",
        lambda _query, _limit: [vector_passage],
    )

    results = search_module.search("policy query", "hybrid", 5)

    assert [item.chunk_id for item in results] == [1]


def test_hybrid_search_returns_no_evidence_when_both_methods_reject(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "vector_min_similarity", 0.5, raising=False)
    monkeypatch.setattr(search_module, "_keyword_search", lambda _query, _limit: [])
    monkeypatch.setattr(
        search_module,
        "_vector_search",
        lambda _query, _limit: [_passage(1, "unrelated.md", score=0.2)],
    )

    assert search_module.search("unknown question", "hybrid", 5) == []


def test_vector_search_rejects_unrelated_question_with_stored_document(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    file_name = f"retrieval-test-{uuid4()}.txt"
    query_vector = [1.0] + [0.0] * 383
    unrelated_vector = [0.0, 1.0] + [0.0] * 382

    def embedding_text(values: list[float]) -> str:
        return "[" + ",".join(map(str, values)) + "]"

    test_pool = ConnectionPool(conninfo=settings.database_url, open=False)
    monkeypatch.setattr(search_module.db, "pool", test_pool)
    monkeypatch.setattr(search_module, "embed", lambda _texts: [query_vector])
    monkeypatch.setattr(settings, "vector_min_similarity", 0.35, raising=False)

    test_pool.open()
    try:
        with test_pool.connection() as connection:
            document_id = connection.execute(
                """
                INSERT INTO documents (name, version, content_hash)
                VALUES (%s, 1, %s)
                RETURNING id
                """,
                (file_name, "test-hash"),
            ).fetchone()[0]
            connection.execute(
                """
                INSERT INTO chunks
                    (document_id, version, chunk_index, text, embedding)
                VALUES (%s, 1, 0, 'Unrelated stored policy text', %s::vector)
                """,
                (document_id, embedding_text(unrelated_vector)),
            )

        assert search_module.search("unrelated question", "vector", 5) == []
    finally:
        with test_pool.connection() as connection:
            connection.execute("DELETE FROM documents WHERE name = %s", (file_name,))
        test_pool.close()


def test_vector_similarity_setting_is_validated() -> None:
    with pytest.raises(ValueError):
        Settings(database_url="postgresql://localhost/test", vector_min_similarity=1.01)


def test_vector_similarity_setting_reads_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("VECTOR_MIN_SIMILARITY", "0.6")

    configured = Settings(
        database_url="postgresql://localhost/test",
        _env_file=None,
    )

    assert configured.vector_min_similarity == 0.6


@pytest.mark.parametrize("query,limit", [("   ", 5), ("question", 0)])
def test_search_rejects_empty_query_and_nonpositive_limit(
    query: str,
    limit: int,
) -> None:
    with pytest.raises(ValueError):
        search_module.search(query, "keyword", limit)
