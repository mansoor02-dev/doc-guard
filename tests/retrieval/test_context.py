from importlib import import_module
from types import SimpleNamespace
from unittest.mock import MagicMock
from uuid import UUID

import pytest

from app.retrieval import Passage


context_module = import_module("app.retrieval.context")


def _passage(chunk_id: int, document_id: UUID, chunk_index: int) -> Passage:
    return Passage(
        chunk_id=chunk_id,
        document_id=document_id,
        document_name=f"document-{document_id}.md",
        version=1,
        page=1,
        text=f"chunk {chunk_index}",
        score=0.8,
        chunk_index=chunk_index,
        embedding="[0.1, 0.2]",
    )


def test_context_keeps_selected_order_and_deduplicates_neighbors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    document_id = UUID(int=1)
    selected = [
        _passage(40, document_id, 4),
        _passage(20, document_id, 2),
    ]
    rows = [
        (39, document_id, "doc.md", 1, 2, "chunk 3", 3, "[0.1, 0.2]", 40),
        (41, document_id, "doc.md", 1, 3, "chunk 5", 5, "[0.1, 0.2]", 40),
        (39, document_id, "doc.md", 1, 2, "chunk 3", 3, "[0.1, 0.2]", 20),
        (21, document_id, "doc.md", 1, 1, "chunk 1", 1, "[0.1, 0.2]", 20),
    ]
    connection = MagicMock()
    connection.__enter__.return_value = connection
    connection.execute.return_value.fetchall.return_value = rows
    monkeypatch.setattr(
        context_module.db,
        "pool",
        SimpleNamespace(connection=lambda: connection),
    )

    results = context_module.expand_with_neighbors(selected)

    assert [passage.chunk_id for passage in results] == [40, 20, 39, 41, 21]
    assert [passage.chunk_id for passage in results[:2]] == [40, 20]
    assert all(passage.is_neighbor for passage in results[2:])
    assert [passage.neighbor_of for passage in results[2:]] == [40, 40, 20]
    assert connection.execute.call_count == 1
    query = connection.execute.call_args.args[0]
    assert "c.document_id = selected.document_id" in query


def test_context_does_not_query_without_chunk_indexes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    selected = [_passage(1, UUID(int=1), 1)]
    selected[0] = Passage(
        chunk_id=selected[0].chunk_id,
        document_id=selected[0].document_id,
        document_name=selected[0].document_name,
        version=selected[0].version,
        page=selected[0].page,
        text=selected[0].text,
        score=selected[0].score,
    )
    pool_connection = MagicMock()
    monkeypatch.setattr(
        context_module.db,
        "pool",
        SimpleNamespace(connection=lambda: pool_connection),
    )

    assert context_module.expand_with_neighbors(selected) == selected
    pool_connection.execute.assert_not_called()


def test_context_scopes_neighbors_to_each_document(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    first_document = UUID(int=1)
    second_document = UUID(int=2)
    selected = [
        _passage(10, first_document, 0),
        _passage(20, second_document, 0),
    ]
    rows = [
        (11, first_document, "first.md", 1, 1, "first neighbor", 1, None, 10),
        (21, second_document, "second.md", 1, 1, "second neighbor", 1, None, 20),
    ]
    connection = MagicMock()
    connection.__enter__.return_value = connection
    connection.execute.return_value.fetchall.return_value = rows
    monkeypatch.setattr(
        context_module.db,
        "pool",
        SimpleNamespace(connection=lambda: connection),
    )

    results = context_module.expand_with_neighbors(selected)

    assert [passage.chunk_id for passage in results] == [10, 20, 11, 21]
    query, parameters = connection.execute.call_args.args
    assert "c.document_id = selected.document_id" in query
    assert parameters[0] == [first_document, second_document]


def test_context_adds_whole_neighbors_in_order_when_they_fit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    document_id = UUID(int=1)
    selected = [_passage(10, document_id, 0)]
    selected[0] = Passage(
        chunk_id=selected[0].chunk_id,
        document_id=selected[0].document_id,
        document_name=selected[0].document_name,
        version=selected[0].version,
        page=selected[0].page,
        text="base",
        score=selected[0].score,
        chunk_index=selected[0].chunk_index,
        embedding=selected[0].embedding,
    )
    rows = [
        (11, document_id, "doc.md", 1, 1, "abc", 1, None, 10),
        (12, document_id, "doc.md", 1, 2, "too large", 2, None, 10),
        (13, document_id, "doc.md", 1, 3, "z", 3, None, 10),
    ]
    connection = MagicMock()
    connection.__enter__.return_value = connection
    connection.execute.return_value.fetchall.return_value = rows
    monkeypatch.setattr(
        context_module.db,
        "pool",
        SimpleNamespace(connection=lambda: connection),
    )
    monkeypatch.setattr(context_module.settings, "context_max_chars", 8)

    results = context_module.expand_with_neighbors(selected)

    assert [passage.chunk_id for passage in results] == [10, 11, 13]
    assert [passage.text for passage in results] == ["base", "abc", "z"]


def test_context_always_keeps_selected_passages_over_budget(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    selected = [
        _passage(1, UUID(int=1), 0),
        _passage(2, UUID(int=1), 2),
    ]
    connection = MagicMock()
    connection.__enter__.return_value = connection
    connection.execute.return_value.fetchall.return_value = []
    monkeypatch.setattr(
        context_module.db,
        "pool",
        SimpleNamespace(connection=lambda: connection),
    )
    monkeypatch.setattr(context_module.settings, "context_max_chars", 1)

    assert context_module.expand_with_neighbors(selected) == selected
