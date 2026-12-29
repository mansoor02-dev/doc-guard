from dataclasses import dataclass, field

from app.llm.client import (
    Generation,
    LLMInvalidResponseError,
    _post_json,
    _token_count,
)


@dataclass(frozen=True)
class OpenRouterProvider:
    api_key: str = field(repr=False)
    model: str

    def generate(self, system_prompt: str, user_prompt: str) -> Generation:
        payload = _post_json(
            "https://openrouter.ai/api/v1/chat/completions",
            {
                "model": self.model,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                "response_format": {"type": "json_object"},
                "temperature": 0.1,
            },
            {
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
                "HTTP-Referer": "http://localhost",
                "X-Title": "DocGuard",
            },
        )
        try:
            text = payload["choices"][0]["message"]["content"]
            usage = payload.get("usage", {})
            if not isinstance(text, str):
                raise TypeError("message content is not text")
            prompt_tokens = _token_count(usage.get("prompt_tokens"))
            completion_tokens = _token_count(usage.get("completion_tokens"))
        except (KeyError, IndexError, TypeError) as error:
            raise LLMInvalidResponseError(
                "OpenRouter returned no generated text"
            ) from error

        if not text.strip():
            raise LLMInvalidResponseError("LLM provider returned empty text")
        return Generation(text, "openrouter", prompt_tokens, completion_tokens)
