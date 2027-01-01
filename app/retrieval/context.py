from __future__ import annotations

from typing import TYPE_CHECKING

from app import db
from app.config import settings

if TYPE_CHECKING:
    from app.retrieval.search import Passage


def expand_with_neighbors(passages: list[Passage]) -> list[Passage]:
    if not passages:
        return []

    selected = list(passages)
    included_ids = {passage.chunk_id for passage in selected}
    indexed_passages = [
        passage for passage in selected if passage.chunk_index is not None
    ]
    if not indexed_passages:
        return selected

    document_ids = [passage.document_id for passage in indexed_passages]
    chunk_indexes = [passage.chunk_index for passage in indexed_passages]
    chunk_ids = [passage.chunk_id for passage in indexed_passages]

    with db.pool.connection() as connection:
        rows = connection.execute(
            """
            SELECT c.id, c.document_id, d.name, d.version, c.page, c.text,
                   c.chunk_index, c.embedding, selected.chunk_id
            FROM unnest(
                %s::uuid[],
                %s::integer[],
                %s::bigint[]
            ) WITH ORDINALITY AS selected(
                document_id, chunk_index, chunk_id, selected_order
            )
            JOIN chunks AS c
              ON c.document_id = selected.document_id
             AND c.chunk_index IN (
                 selected.chunk_index - 1,
                 selected.chunk_index + 1
             )
            JOIN documents AS d ON d.id = c.document_id
            ORDER BY selected.selected_order, c.chunk_index, c.id
            """,
            (document_ids, chunk_indexes, chunk_ids),
        ).fetchall()

    # Import at call time to keep Passage owned by search without a module cycle.
    from app.retrieval.search import Passage

    neighbors: list[Passage] = []
    for row in rows:
        chunk_id = row[0]
        if chunk_id in included_ids:
            continue
        included_ids.add(chunk_id)
        neighbors.append(
            Passage(
                chunk_id=chunk_id,
                document_id=row[1],
                document_name=row[2],
                version=row[3],
                page=row[4],
                text=row[5],
                score=0.0,
                chunk_index=row[6],
                embedding=row[7],
                is_neighbor=True,
                neighbor_of=row[8],
            )
        )
    used_chars = sum(len(passage.text) for passage in selected)
    included_neighbors: list[Passage] = []
    for neighbor in neighbors:
        neighbor_chars = len(neighbor.text)
        if used_chars + neighbor_chars > settings.context_max_chars:
            continue
        included_neighbors.append(neighbor)
        used_chars += neighbor_chars
    return selected + included_neighbors
