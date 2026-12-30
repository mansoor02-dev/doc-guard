import json
from types import SimpleNamespace

import httpx
import pytest
from google.genai import errors as genai_errors
from openrouter import errors as openrouter_errors

from app.config import Settings, settings
from app.llm import factory as factory_module
from app.llm import gemini as gemini_module
from app.llm import openrouter as openrouter_module
from app.llm.client import (
    LLMError,
    LLMInvalidResponseError,
    LLMRateLimitError,
    LLMTimeoutError,
)
from app.llm.factory import create_provider
from app.llm.gemini import GeminiProvider
from app.llm.openrouter import OpenRouterProvider


class FakeGeminiClient:
    def __init__(self, response: object, request_data: dict[str, object], **kwargs) -> None:
        request_data["client"] = kwargs
        self.models = SimpleNamespace(generate_content=self.generate_content)
        self.response = response
        self.request_data = request_data

    def __enter__(self) -> "FakeGeminiClient":
        return self

    def __exit__(self, exc_type: object, exc: object, traceback: object) -> None:
        del exc_type, exc, traceback

    def generate_content(self, **kwargs):
        self.request_data["generate_content"] = kwargs
        if isinstance(self.response, BaseException):
            raise self.response
        return self.response


class FakeOpenRouterClient:
    def __init__(self, response: object, request_data: dict[str, object], **kwargs) -> None:
        request_data["client"] = kwargs
        self.response = response
        self.request_data = request_data
        self.chat = SimpleNamespace(send=self.send)

    def __enter__(self) -> "FakeOpenRouterClient":
        return self

    def __exit__(self, exc_type: object, exc: object, traceback: object) -> None:
        del exc_type, exc, traceback

    def send(self, **kwargs):
        self.request_data["send"] = kwargs
        if isinstance(self.response, BaseException):
            raise self.response
        return self.response


def _fake_gemini(
    monkeypatch: pytest.MonkeyPatch,
    response: object,
) -> dict[str, object]:
    request_data: dict[str, object] = {}
    monkeypatch.setattr(
        gemini_module.genai,
        "Client",
        lambda **kwargs: FakeGeminiClient(response, request_data, **kwargs),
    )
    return request_data


def _fake_openrouter(
    monkeypatch: pytest.MonkeyPatch,
    response: object,
) -> dict[str, object]:
    request_data: dict[str, object] = {}
    monkeypatch.setattr(
        openrouter_module,
        "OpenRouter",
        lambda **kwargs: FakeOpenRouterClient(response, request_data, **kwargs),
    )
    return request_data


def test_gemini_provider_uses_configured_model_json_and_hides_api_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "gemini_api_key", "test-key")
    monkeypatch.setattr(settings, "gemini_model", "gemini-test-model")
    assert "test-key" not in repr(settings)
    response = SimpleNamespace(
        text='{"answer":"ok"}',
        usage_metadata=SimpleNamespace(
            prompt_token_count=4,
            candidates_token_count=2,
        ),
    )
    request_data = _fake_gemini(monkeypatch, response)

    provider = create_provider("gemini")
    assert isinstance(provider, GeminiProvider)
    assert "test-key" not in repr(provider)
    result = provider.generate("system", "question")

    client_options = request_data["client"]
    call = request_data["generate_content"]
    assert client_options["api_key"] == "test-key"
    assert client_options["http_options"].timeout == 30_000
    assert client_options["http_options"].retry_options.attempts == 1
    assert call["model"] == "gemini-test-model"
    assert call["contents"] == "question"
    assert call["config"].system_instruction == "system"
    assert call["config"].response_mime_type == "application/json"
    assert (result.text, result.prompt_tokens, result.completion_tokens) == (
        '{"answer":"ok"}',
        4,
        2,
    )


def test_openrouter_provider_uses_configured_model_json_and_hides_api_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "openrouter_api_key", "test-key")
    monkeypatch.setattr(settings, "openrouter_model", "test/openrouter-model")
    response = SimpleNamespace(
        choices=[
            SimpleNamespace(message=SimpleNamespace(content='{"answer":"ok"}'))
        ],
        usage=SimpleNamespace(prompt_tokens=5, completion_tokens=3),
    )
    request_data = _fake_openrouter(monkeypatch, response)

    provider = create_provider("openrouter")
    assert isinstance(provider, OpenRouterProvider)
    assert "test-key" not in repr(provider)
    result = provider.generate("system", "question")

    client_options = request_data["client"]
    call = request_data["send"]
    assert client_options["api_key"] == "test-key"
    assert client_options["timeout_ms"] == 30_000
    assert client_options["http_referer"] == "http://localhost"
    assert client_options["x_open_router_title"] == "DocGuard"
    assert call["timeout_ms"] == 30_000
    assert call["model"] == "test/openrouter-model"
    assert call["messages"] == [
        {"role": "system", "content": "system"},
        {"role": "user", "content": "question"},
    ]
    assert call["response_format"] == {"type": "json_object"}
    assert call["retries"].strategy == "none"
    assert (result.provider, result.text, result.prompt_tokens, result.completion_tokens) == (
        "openrouter",
        '{"answer":"ok"}',
        5,
        3,
    )


@pytest.mark.parametrize(
    ("provider_name", "failure", "expected_error"),
    [
        (
            "gemini",
            genai_errors.APIError(429, {"message": "test-key"}),
            LLMRateLimitError,
        ),
        (
            "gemini",
            genai_errors.APIError(504, {"message": "test-key"}),
            LLMTimeoutError,
        ),
        (
            "gemini",
            httpx.TimeoutException("test-key"),
            LLMTimeoutError,
        ),
        (
            "openrouter",
            openrouter_errors.OpenRouterError(
                "test-key", httpx.Response(429)
            ),
            LLMRateLimitError,
        ),
        (
            "openrouter",
            openrouter_errors.OpenRouterError(
                "test-key", httpx.Response(408)
            ),
            LLMTimeoutError,
        ),
        (
            "openrouter",
            httpx.TimeoutException("test-key"),
            LLMTimeoutError,
        ),
        (
            "gemini",
            json.JSONDecodeError("invalid", "", 0),
            LLMInvalidResponseError,
        ),
        (
            "openrouter",
            json.JSONDecodeError("invalid", "", 0),
            LLMInvalidResponseError,
        ),
        (
            "openrouter",
            openrouter_errors.ResponseValidationError(
                "invalid response", httpx.Response(200), ValueError("malformed")
            ),
            LLMInvalidResponseError,
        ),
    ],
)
def test_provider_sdk_errors_are_mapped_without_exposing_api_key(
    monkeypatch: pytest.MonkeyPatch,
    provider_name: str,
    failure: Exception,
    expected_error: type[LLMError],
) -> None:
    monkeypatch.setattr(settings, f"{provider_name}_api_key", "test-key")
    if provider_name == "gemini":
        _fake_gemini(monkeypatch, failure)
    else:
        _fake_openrouter(monkeypatch, failure)

    with pytest.raises(expected_error) as error:
        create_provider(provider_name).generate("system", "question")

    assert "test-key" not in str(error.value)


@pytest.mark.parametrize(
    ("provider_name", "malformed_response"),
    [
        (
            "gemini",
            SimpleNamespace(text=None, usage_metadata=None),
        ),
        (
            "openrouter",
            SimpleNamespace(choices=[], usage=None),
        ),
    ],
)
def test_provider_rejects_malformed_sdk_responses(
    monkeypatch: pytest.MonkeyPatch,
    provider_name: str,
    malformed_response: object,
) -> None:
    monkeypatch.setattr(settings, f"{provider_name}_api_key", "test-key")
    if provider_name == "gemini":
        _fake_gemini(monkeypatch, malformed_response)
    else:
        _fake_openrouter(monkeypatch, malformed_response)

    with pytest.raises(LLMInvalidResponseError):
        create_provider(provider_name).generate("system", "question")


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
