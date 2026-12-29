import json
from urllib.error import HTTPError

import pytest

from app.config import Settings, settings
from app.llm import client, factory as factory_module
from app.llm.client import LLMError, LLMRateLimitError
from app.llm.factory import create_provider
from app.llm.gemini import GeminiProvider
from app.llm.openrouter import OpenRouterProvider


class FakeResponse:
    def __init__(self, payload: dict) -> None:
        self.payload = payload

    def __enter__(self) -> "FakeResponse":
        return self

    def __exit__(self, exc_type: object, exc: object, traceback: object) -> None:
        del exc_type, exc, traceback

    def read(self) -> bytes:
        return json.dumps(self.payload).encode("utf-8")


def test_gemini_provider_uses_configured_model_json_and_header_auth(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "gemini_api_key", "test-key")
    monkeypatch.setattr(settings, "gemini_model", "gemini-test-model")
    assert "test-key" not in repr(settings)
    request_data: dict[str, object] = {}

    def fake_urlopen(request, timeout):
        request_data["url"] = request.full_url
        request_data["headers"] = {
            key.lower(): value for key, value in request.headers.items()
        }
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

    provider = create_provider("gemini")
    assert isinstance(provider, GeminiProvider)
    result = provider.generate("system", "question")

    assert request_data["url"] == (
        "https://generativelanguage.googleapis.com/v1beta/models/"
        "gemini-test-model:generateContent"
    )
    assert "test-key" not in request_data["url"]
    assert request_data["headers"]["x-goog-api-key"] == "test-key"
    assert request_data["body"]["generationConfig"]["responseMimeType"] == "application/json"
    assert request_data["timeout"] == client.REQUEST_TIMEOUT_SECONDS
    assert (result.text, result.prompt_tokens, result.completion_tokens) == (
        '{"answer":"ok"}',
        4,
        2,
    )


def test_openrouter_provider_uses_configured_model_and_hides_api_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "openrouter_api_key", "test-key")
    monkeypatch.setattr(settings, "openrouter_model", "test/openrouter-model")
    request_data: dict[str, object] = {}

    def fake_urlopen(request, timeout):
        request_data["url"] = request.full_url
        request_data["headers"] = {
            key.lower(): value for key, value in request.headers.items()
        }
        request_data["body"] = json.loads(request.data)
        request_data["timeout"] = timeout
        return FakeResponse(
            {
                "choices": [{"message": {"content": '{"answer":"ok"}'}}],
                "usage": {"prompt_tokens": 5, "completion_tokens": 3},
            }
        )

    monkeypatch.setattr(client, "urlopen", fake_urlopen)

    provider = create_provider("openrouter")
    assert isinstance(provider, OpenRouterProvider)
    result = provider.generate("system", "question")

    assert request_data["url"] == "https://openrouter.ai/api/v1/chat/completions"
    assert "test-key" not in request_data["url"]
    assert request_data["headers"]["authorization"] == "Bearer test-key"
    assert request_data["body"]["model"] == "test/openrouter-model"
    assert repr(provider).find("test-key") == -1
    assert (result.provider, result.prompt_tokens, result.completion_tokens) == (
        "openrouter",
        5,
        3,
    )


def test_provider_factory_uses_environment_configuration(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("DATABASE_URL", "postgresql://localhost/test")
    monkeypatch.setenv("LLM_PROVIDER", "openrouter")
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    monkeypatch.setenv("OPENROUTER_MODEL", "env/openrouter-model")
    config = Settings(_env_file=None)
    monkeypatch.setattr(factory_module, "settings", config)

    provider = factory_module.create_provider()

    assert isinstance(provider, OpenRouterProvider)
    assert provider.model == "env/openrouter-model"


def test_provider_factory_requires_configured_api_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "gemini_api_key", None)

    with pytest.raises(LLMError, match="GEMINI_API_KEY is required") as error:
        create_provider("gemini")

    assert "test-key" not in str(error.value)


def test_rate_limit_error_does_not_expose_api_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "gemini_api_key", "test-key")

    def rate_limited(request, timeout):
        assert "test-key" not in request.full_url
        assert timeout == client.REQUEST_TIMEOUT_SECONDS
        raise HTTPError(request.full_url, 429, "too many requests", {}, None)

    monkeypatch.setattr(client, "urlopen", rate_limited)

    with pytest.raises(LLMRateLimitError) as error:
        create_provider("gemini").generate("system", "question")

    assert "test-key" not in str(error.value)
