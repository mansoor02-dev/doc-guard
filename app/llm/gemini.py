from dataclasses import dataclass, field
import json
import socket

import httpx
import httpx2
from google import genai
from google.genai import errors as genai_errors
from google.genai import types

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
class GeminiProvider:
    api_key: str = field(repr=False)
    model: str

    def generate(self, system_prompt: str, user_prompt: str) -> Generation:
        try:
            with genai.Client(
                api_key=self.api_key,
                http_options=types.HttpOptions(
                    timeout=REQUEST_TIMEOUT_SECONDS * 1000,
                    retry_options=types.HttpRetryOptions(attempts=1),
                ),
            ) as client:
                response = client.models.generate_content(
                    model=self.model,
                    contents=user_prompt,
                    config=types.GenerateContentConfig(
                        system_instruction=system_prompt,
                        response_mime_type="application/json",
                        temperature=0.0,
                    ),
                )
        except genai_errors.APIError as error:
            if error.code == 429:
                raise LLMRateLimitError("LLM provider rate limit reached") from error
            if error.code in {408, 504}:
                raise LLMTimeoutError("LLM provider request timed out") from error
            raise LLMError("Gemini request failed") from error
        except (
            TimeoutError,
            socket.timeout,
            httpx.TimeoutException,
            httpx2.TimeoutException,
        ) as error:
            raise LLMTimeoutError("LLM provider request timed out") from error
        except (UnicodeDecodeError, json.JSONDecodeError) as error:
            raise LLMInvalidResponseError("Gemini returned invalid JSON") from error
        except (httpx.HTTPError, httpx2.HTTPError) as error:
            raise LLMError("Could not connect to Gemini") from error

        try:
            text = response.text
            usage = response.usage_metadata
            prompt_tokens = _token_count(
                usage.prompt_token_count if usage is not None else None
            )
            completion_tokens = _token_count(
                usage.candidates_token_count if usage is not None else None
            )
        except (AttributeError, IndexError, TypeError, ValueError) as error:
            raise LLMInvalidResponseError("Gemini returned no generated text") from error

        if not isinstance(text, str) or not text.strip():
            raise LLMInvalidResponseError("LLM provider returned empty text")
        return Generation(text, "gemini", prompt_tokens, completion_tokens)
