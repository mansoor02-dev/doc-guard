from __future__ import annotations

import json
import socket
from dataclasses import dataclass
from typing import Literal
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from app.config import settings


Provider = Literal["gemini", "openrouter"]
GEMINI_MODEL = "gemini-2.5-flash"
OPENROUTER_MODEL = "perplexity/pplx-decider-flash-v1.3:free"
REQUEST_TIMEOUT_SECONDS = 30


class LLMError(RuntimeError):
    pass


class LLMRateLimitError(LLMError):
    pass


class LLMTimeoutError(LLMError):
    pass


class LLMInvalidResponseError(LLMError):
    pass


@dataclass(frozen=True)
class Generation:
    text: str
    provider: Provider
    prompt_tokens: int
    completion_tokens: int


def _post_json(url: str, body: dict[str, object], headers: dict[str, str]) -> dict:
    request = Request(
        url,
        data=json.dumps(body).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    try:
        with urlopen(request, timeout=REQUEST_TIMEOUT_SECONDS) as response:
            payload = json.loads(response.read())
    except HTTPError as error:
        if error.code == 429:
            raise LLMRateLimitError("LLM provider rate limit reached") from error
        raise LLMError(f"LLM provider returned HTTP {error.code}") from error
    except (TimeoutError, socket.timeout) as error:
        raise LLMTimeoutError("LLM provider request timed out") from error
    except URLError as error:
        if isinstance(error.reason, (TimeoutError, socket.timeout)):
            raise LLMTimeoutError("LLM provider request timed out") from error
        raise LLMError("Could not connect to LLM provider") from error
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise LLMInvalidResponseError("LLM provider returned invalid JSON") from error

    if not isinstance(payload, dict):
        raise LLMInvalidResponseError("LLM provider response was not a JSON object")
    return payload


def _token_count(value: object) -> int:
    try:
        return int(value or 0)
    except (TypeError, ValueError) as error:
        raise LLMInvalidResponseError("LLM provider returned invalid token usage") from error


def _gemini_generation(payload: dict) -> tuple[str, int, int]:
    try:
        parts = payload["candidates"][0]["content"]["parts"]
        text = "".join(part["text"] for part in parts if "text" in part)
        usage = payload.get("usageMetadata", {})
        return (
            text,
            _token_count(usage.get("promptTokenCount")),
            _token_count(usage.get("candidatesTokenCount")),
        )
    except (KeyError, IndexError, TypeError) as error:
        raise LLMInvalidResponseError("Gemini returned no generated text") from error


def _openrouter_generation(payload: dict) -> tuple[str, int, int]:
    try:
        text = payload["choices"][0]["message"]["content"]
        usage = payload.get("usage", {})
        if not isinstance(text, str):
            raise TypeError("message content is not text")
        return (
            text,
            _token_count(usage.get("prompt_tokens")),
            _token_count(usage.get("completion_tokens")),
        )
    except (KeyError, IndexError, TypeError) as error:
        raise LLMInvalidResponseError("OpenRouter returned no generated text") from error


def generate(
    system_prompt: str,
    user_prompt: str,
    provider: Provider | None = None,
) -> Generation:
    selected_provider = provider or settings.llm_provider
    headers = {"Content-Type": "application/json"}

    if selected_provider == "gemini":
        if not settings.gemini_api_key:
            raise LLMError("GEMINI_API_KEY is required for the Gemini provider")
        url = (
            "https://generativelanguage.googleapis.com/v1beta/models/"
            f"{GEMINI_MODEL}:generateContent?"
            f"{urlencode({'key': settings.gemini_api_key})}"
        )
        body: dict[str, object] = {
            "system_instruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
            "generationConfig": {
                "responseMimeType": "application/json",
                "temperature": 0.1,
            },
        }
        payload = _post_json(url, body, headers)
        text, prompt_tokens, completion_tokens = _gemini_generation(payload)
    else:
        if not settings.openrouter_api_key:
            raise LLMError("OPENROUTER_API_KEY is required for the OpenRouter provider")
        headers["Authorization"] = f"Bearer {settings.openrouter_api_key}"
        headers["HTTP-Referer"] = "http://localhost"
        headers["X-Title"] = "DocGuard"
        body = {
            "model": OPENROUTER_MODEL,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "response_format": {"type": "json_object"},
            "temperature": 0.1,
        }
        payload = _post_json(
            "https://openrouter.ai/api/v1/chat/completions",
            body,
            headers,
        )
        text, prompt_tokens, completion_tokens = _openrouter_generation(payload)

    if not text.strip():
        raise LLMInvalidResponseError("LLM provider returned empty text")
    return Generation(text, selected_provider, prompt_tokens, completion_tokens)
