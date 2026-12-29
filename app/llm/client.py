from __future__ import annotations

import json
import socket
from dataclasses import dataclass
from typing import Any, Literal, Protocol
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


Provider = Literal["gemini", "openrouter"]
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


class LLMProvider(Protocol):
    def generate(self, system_prompt: str, user_prompt: str) -> Generation: ...


def _post_json(
    url: str,
    body: dict[str, object],
    headers: dict[str, str],
) -> dict[str, Any]:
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
