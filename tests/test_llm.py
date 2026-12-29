import json
from urllib.error import HTTPError

import pytest

from app.config import settings
from app.llm import client


class FakeResponse:
    def __init__(self, payload: dict) -> None:
        self.payload = payload

    def __enter__(self) -> "FakeResponse":
        return self

    def __exit__(self, exc_type: object, exc: object, traceback: object) -> None:
        del exc_type, exc, traceback

    def read(self) -> bytes:
        return json.dumps(self.payload).encode("utf-8")


def test_gemini_uses_selected_free_model_and_json_response(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "gemini_api_key", "test-key")
    request_data: dict[str, object] = {}

    def fake_urlopen(request, timeout):
        request_data["url"] = request.full_url
        request_data["body"] = json.loads(request.data)
        request_data["timeout"] = timeout
        return FakeResponse(
            {
                "candidates": [
                    {"content": {"parts": [{"text": '{"answer":"ok"}'}]}}
                ],
                "usageMetadata": {
                    "promptTokenCount": 4,
                    "candidatesTokenCount": 2,
                },
            }
        )

    monkeypatch.setattr(client, "urlopen", fake_urlopen)

    result = client.generate("system", "question", "gemini")

    assert "gemini-2.5-flash:generateContent" in request_data["url"]
    assert request_data["body"]["generationConfig"]["responseMimeType"] == "application/json"
    assert request_data["timeout"] == client.REQUEST_TIMEOUT_SECONDS
    assert (result.text, result.prompt_tokens, result.completion_tokens) == (
        '{"answer":"ok"}',
        4,
        2,
    )


def test_openrouter_uses_selected_free_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "openrouter_api_key", "test-key")
    request_data: dict[str, object] = {}

    def fake_urlopen(request, timeout):
        request_data["url"] = request.full_url
        request_data["timeout"] = timeout
        request_data["headers"] = request.headers
        request_data["body"] = json.loads(request.data)
        return FakeResponse(
            {
                "choices": [{"message": {"content": '{"answer":"ok"}'}}],
                "usage": {"prompt_tokens": 5, "completion_tokens": 3},
            }
        )

    monkeypatch.setattr(client, "urlopen", fake_urlopen)

    result = client.generate("system", "question", "openrouter")

    assert request_data["url"] == "https://openrouter.ai/api/v1/chat/completions"
    assert request_data["headers"]["Authorization"] == "Bearer test-key"
    assert request_data["body"]["model"] == client.OPENROUTER_MODEL
    assert client.OPENROUTER_MODEL.endswith(":free")
    assert (result.provider, result.prompt_tokens, result.completion_tokens) == (
        "openrouter",
        5,
        3,
    )


def test_rate_limit_is_reported_as_a_provider_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "gemini_api_key", "test-key")

    def rate_limited(request, timeout):
        assert request.full_url.endswith(":generateContent?key=test-key")
        assert timeout == client.REQUEST_TIMEOUT_SECONDS
        raise HTTPError("https://example.test", 429, "too many requests", {}, None)

    monkeypatch.setattr(client, "urlopen", rate_limited)

    with pytest.raises(client.LLMRateLimitError):
        client.generate("system", "question", "gemini")
