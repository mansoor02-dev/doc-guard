import sys
from types import SimpleNamespace

import pytest

from app.ingestion import pipeline


def test_load_model_passes_hf_token_and_uses_cache(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[str, str | None]] = []

    def fake_sentence_transformer(
        model_name: str,
        *,
        token: str | None,
    ) -> object:
        calls.append((model_name, token))
        return object()

    pipeline._load_embedding_model.cache_clear()
    monkeypatch.setattr(pipeline.settings, "hf_token", "test-token")
    monkeypatch.setitem(
        sys.modules,
        "sentence_transformers",
        SimpleNamespace(SentenceTransformer=fake_sentence_transformer),
    )
    try:
        pipeline.load_model()
        pipeline.load_model()
    finally:
        pipeline._load_embedding_model.cache_clear()

    assert calls == [(pipeline.EMBEDDING_MODEL, "test-token")]
