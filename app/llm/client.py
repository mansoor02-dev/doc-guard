from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal, Protocol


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


def _token_count(value: object) -> int:
    try:
        return int(value or 0)
    except (TypeError, ValueError) as error:
        raise LLMInvalidResponseError("LLM provider returned invalid token usage") from error
