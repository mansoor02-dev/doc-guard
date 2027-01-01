from __future__ import annotations

import ast
import math
from collections.abc import Sequence
from typing import Protocol, TypeVar


class _EmbeddedPassage(Protocol):
    @property
    def embedding(self) -> str | Sequence[float] | None: ...


P = TypeVar("P", bound=_EmbeddedPassage)


def _vector(value: str | Sequence[float]) -> tuple[float, ...]:
    parsed = ast.literal_eval(value) if isinstance(value, str) else value
    if not isinstance(parsed, (list, tuple)) or not parsed:
        raise ValueError("Passage embeddings must be non-empty vectors")
    return tuple(float(component) for component in parsed)


def _cosine(left: Sequence[float], right: Sequence[float]) -> float:
    if len(left) != len(right):
        raise ValueError("Embedding dimensions must match")
    denominator = math.sqrt(sum(value * value for value in left)) * math.sqrt(
        sum(value * value for value in right)
    )
    if denominator == 0:
        return 0.0
    return sum(a * b for a, b in zip(left, right, strict=True)) / denominator


def select(
    query_vector: Sequence[float],
    passages: Sequence[P],
    k: int,
    lambda_: float,
) -> list[P]:
    if k < 0:
        raise ValueError("k must not be negative")
    if not 0.0 <= lambda_ <= 1.0:
        raise ValueError("lambda_ must be between 0 and 1")
    if k == 0:
        return []

    query = tuple(float(component) for component in query_vector)
    if not query:
        raise ValueError("Query embeddings must be non-empty vectors")

    embedded: list[tuple[P, tuple[float, ...], float]] = []
    missing: list[P] = []
    for passage in passages:
        if passage.embedding is None:
            missing.append(passage)
            continue
        vector = _vector(passage.embedding)
        embedded.append((passage, vector, _cosine(query, vector)))

    selected: list[tuple[P, tuple[float, ...], float]] = []
    while embedded and len(selected) < k:
        if not selected:
            best_index = max(
                range(len(embedded)),
                key=lambda index: embedded[index][2],
            )
        else:
            best_index = max(
                range(len(embedded)),
                key=lambda index: (
                    lambda_ * embedded[index][2]
                    - (1.0 - lambda_)
                    * max(
                        _cosine(embedded[index][1], chosen[1])
                        for chosen in selected
                    )
                ),
            )
        selected.append(embedded.pop(best_index))

    result = [passage for passage, _, _ in selected]
    result.extend(missing[: max(0, k - len(result))])
    return result
