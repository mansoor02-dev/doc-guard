from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Literal
from uuid import UUID

from app import db
from app.config import settings
from app.ingestion import embed
from app.retrieval.context import expand_with_neighbors
from app.retrieval.mmr import select as mmr_select


RetrievalMethod = Literal["keyword", "vector", "hybrid"]
RRF_CONSTANT = 60


@dataclass(frozen=True)
class Passage:
    chunk_id: int
    document_id: UUID
    document_name: str
    version: int | None
    page: int | None
    text: str
    score: float
    chunk_index: int | None = None
    embedding: str | None = None
    is_neighbor: bool = False
    neighbor_of: int | None = None


def _passages(rows: list[tuple]) -> list[Passage]:
    return [
        Passage(
            chunk_id=row[0],
            document_id=row[1],
            document_name=row[2],
            version=row[3],
            page=row[4],
            text=row[5],
            score=float(row[6]),
            chunk_index=row[7],
            embedding=row[8],
        )
        for row in rows
    ]


def _keyword_search(query: str, limit: int) -> list[Passage]:
    with db.pool.connection() as connection:
        rows = connection.execute(
            """
            SELECT c.id, c.document_id, d.name, d.version, c.page, c.text,
                   ts_rank_cd(c.tsv, q.query) AS score,
                   c.chunk_index, c.embedding
            FROM chunks AS c
            JOIN documents AS d ON d.id = c.document_id
            CROSS JOIN (
                SELECT replace(
                    plainto_tsquery('english', %s)::text,
                    ' & ',
                    ' | '
                )::tsquery AS query
            ) AS q
            WHERE c.tsv @@ q.query
            ORDER BY score DESC, c.id
            LIMIT %s
            """,
            (query, limit),
        ).fetchall()
    return _passages(rows)


def _vector_search(
    query: str,
    limit: int,
    query_vector: list[float] | None = None,
) -> list[Passage]:
    if query_vector is None:
        query_vector = embed([query])[0]
    vector = "[" + ",".join(str(value) for value in query_vector) + "]"
    with db.pool.connection() as connection:
        rows = connection.execute(
            """
            SELECT c.id, c.document_id, d.name, d.version, c.page, c.text,
                   1 - (c.embedding <=> %s::vector) AS score,
                   c.chunk_index, c.embedding
            FROM chunks AS c
            JOIN documents AS d ON d.id = c.document_id
            ORDER BY c.embedding <=> %s::vector, c.id
            LIMIT %s
            """,
            (vector, vector, limit),
        ).fetchall()
    return _passages(rows)


def _accepted_vector_results(passages: list[Passage]) -> list[Passage]:
    return [
        passage
        for passage in passages
        if passage.score >= settings.vector_min_similarity
    ]


def _reciprocal_rank_fusion(
    result_sets: list[list[Passage]],
    limit: int,
) -> list[Passage]:
    score_by_id: dict[int, float] = {}
    passage_by_id: dict[int, Passage] = {}
    for results in result_sets:
        for rank, passage in enumerate(results, start=1):
            passage_by_id[passage.chunk_id] = passage
            score_by_id[passage.chunk_id] = score_by_id.get(passage.chunk_id, 0) + (
                1 / (RRF_CONSTANT + rank)
            )

    ordered_ids = sorted(
        score_by_id,
        key=lambda chunk_id: (-score_by_id[chunk_id], chunk_id),
    )
    fused_passages: list[Passage] = []
    seen_text_by_document: set[tuple[UUID, str]] = set()
    for chunk_id in ordered_ids:
        passage = replace(
            passage_by_id[chunk_id],
            score=score_by_id[chunk_id],
        )
        text_key = (passage.document_id, passage.text)
        if text_key in seen_text_by_document:
            continue
        seen_text_by_document.add(text_key)
        fused_passages.append(passage)
        if len(fused_passages) == limit:
            break
    return fused_passages


def search(
    query: str,
    method: RetrievalMethod = "hybrid",
    limit: int = 5,
) -> list[Passage]:
    normalized_query = query.strip()
    if not normalized_query:
        raise ValueError("Search query must not be empty")
    if limit < 1:
        raise ValueError("Search limit must be positive")

    if method == "keyword":
        return _keyword_search(normalized_query, limit)
    if method == "vector":
        return _accepted_vector_results(_vector_search(normalized_query, limit))
    if method == "hybrid":
        candidate_limit = max(settings.retrieval_candidate_pool, limit)
        query_vector = embed([normalized_query])[0]
        keyword_results = _keyword_search(normalized_query, candidate_limit)
        vector_results = _accepted_vector_results(
            _vector_search(normalized_query, candidate_limit, query_vector)
        )
        fused_results = _reciprocal_rank_fusion(
            [keyword_results, vector_results],
            candidate_limit,
        )
        selected = mmr_select(
            query_vector,
            fused_results,
            limit,
            settings.mmr_lambda,
        )
        return expand_with_neighbors(selected)
    raise ValueError(f"Unknown retrieval method: {method}")
