from dataclasses import replace
from uuid import UUID

from app.retrieval import Passage
from app.retrieval.mmr import select


def _passage(
    chunk_id: int,
    embedding: str | None,
    *,
    document_id: int = 1,
    score: float = 0.0,
) -> Passage:
    return Passage(
        chunk_id=chunk_id,
        document_id=UUID(int=document_id),
        document_name=f"document-{document_id}.md",
        version=1,
        page=1,
        text=f"passage {chunk_id}",
        score=score,
        embedding=embedding,
    )


def test_first_pick_uses_query_cosine_not_rrf_score() -> None:
    low_relevance = _passage(1, "[0, 1]", score=100.0)
    high_relevance = _passage(2, "[1, 0]", score=0.001)

    assert select([1, 0], [low_relevance, high_relevance], 1, 0.7) == [
        high_relevance
    ]


def test_mmr_reduces_redundancy_and_has_no_document_quota() -> None:
    first = _passage(1, "[1, 0]")
    redundant = _passage(2, "[0.99, 0.1]")
    diverse = _passage(3, "[0.8, 0.6]")

    assert select([1, 0], [first, redundant, diverse], 2, 0.3) == [
        first,
        diverse,
    ]
    assert select([1, 0], [first, redundant, diverse], 2, 1.0) == [
        first,
        redundant,
    ]


def test_mmr_can_select_multiple_passages_from_one_document() -> None:
    first = _passage(1, "[1, 0]", document_id=1)
    second_same_document = _passage(2, "[0.99, 0.1]", document_id=1)
    other_document = _passage(3, "[0.8, 0.6]", document_id=2)

    assert select(
        [1, 0],
        [first, second_same_document, other_document],
        2,
        1.0,
    ) == [first, second_same_document]


def test_missing_embeddings_fill_remaining_slots_in_original_order() -> None:
    available = _passage(1, "[1, 0]")
    missing_first = _passage(2, None)
    other_available = replace(_passage(3, "[0, 1]"), score=10.0)
    missing_second = _passage(4, None)

    assert select(
        [1, 0],
        [missing_first, available, missing_second, other_available],
        3,
        0.7,
    ) == [available, other_available, missing_first]
