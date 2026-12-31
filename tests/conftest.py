import pytest


@pytest.fixture
def stub_embedding_model(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("app.main.load_model", lambda: None)
