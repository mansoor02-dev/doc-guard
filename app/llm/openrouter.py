from dataclasses import dataclass, field
import json
import socket

import httpx
import httpx2
from openrouter import OpenRouter, errors
from openrouter.utils import BackoffStrategy, RetryConfig

from app.llm.client import (
    Generation,
    LLMError,
    LLMInvalidResponseError,
    LLMRateLimitError,
    LLMTimeoutError,
    REQUEST_TIMEOUT_SECONDS,
    _token_count,
)


@dataclass(frozen=True)
class OpenRouterProvider:
    api_key: str = field(repr=False)
    model: str

    def generate(self, system_prompt: str, user_prompt: str) -> Generation:
        try:
            with OpenRouter(
                api_key=self.api_key,
                http_referer="http://localhost",
                x_open_router_title="DocGuard",
                timeout_ms=REQUEST_TIMEOUT_SECONDS * 1000,
            ) as client:
                response = client.chat.send(
                    model=self.model,
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                    response_format={"type": "json_object"},
                    temperature=0.1,
                    retries=RetryConfig(
                        "none",
                        BackoffStrategy(0, 0, 1, 0),
                        retry_connection_errors=False,
                    ),
                    timeout_ms=REQUEST_TIMEOUT_SECONDS * 1000,
                )
        except errors.OpenRouterError as error:
            if error.status_code == 429:
                raise LLMRateLimitError("LLM provider rate limit reached") from error
            if error.status_code in {408, 504, 524}:
                raise LLMTimeoutError("LLM provider request timed out") from error
            if isinstance(error, errors.ResponseValidationError):
                raise LLMInvalidResponseError(
                    "OpenRouter returned invalid response data"
                ) from error
            raise LLMError("OpenRouter request failed") from error
        except (
            TimeoutError,
            socket.timeout,
            httpx.TimeoutException,
            httpx2.TimeoutException,
        ) as error:
            raise LLMTimeoutError("LLM provider request timed out") from error
        except (UnicodeDecodeError, json.JSONDecodeError) as error:
            raise LLMInvalidResponseError("OpenRouter returned invalid JSON") from error
        except (httpx.HTTPError, httpx2.HTTPError) as error:
            raise LLMError("Could not connect to OpenRouter") from error

        try:
            text = response.choices[0].message.content
            usage = response.usage
            if not isinstance(text, str):
                raise TypeError("message content is not text")
            prompt_tokens = _token_count(
                usage.prompt_tokens if usage is not None else None
            )
            completion_tokens = _token_count(
                usage.completion_tokens if usage is not None else None
            )
        except (AttributeError, IndexError, TypeError, ValueError) as error:
            raise LLMInvalidResponseError(
                "OpenRouter returned no generated text"
            ) from error

        if not text.strip():
            raise LLMInvalidResponseError("LLM provider returned empty text")
        return Generation(text, "openrouter", prompt_tokens, completion_tokens)
