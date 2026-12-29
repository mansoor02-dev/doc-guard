from dataclasses import dataclass, field
from urllib.parse import quote

from app.llm.client import (
    Generation,
    LLMInvalidResponseError,
    _post_json,
    _token_count,
)


@dataclass(frozen=True)
class GeminiProvider:
    api_key: str = field(repr=False)
    model: str

    def generate(self, system_prompt: str, user_prompt: str) -> Generation:
        url = (
            "https://generativelanguage.googleapis.com/v1beta/models/"
            f"{quote(self.model, safe='')}:generateContent"
        )
        body: dict[str, object] = {
            "system_instruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
            "generationConfig": {
                "responseMimeType": "application/json",
                "temperature": 0.1,
            },
        }
        payload = _post_json(
            url,
            body,
            {
                "Content-Type": "application/json",
                "x-goog-api-key": self.api_key,
            },
        )
        try:
            parts = payload["candidates"][0]["content"]["parts"]
            text = "".join(part["text"] for part in parts if "text" in part)
            usage = payload.get("usageMetadata", {})
            prompt_tokens = _token_count(usage.get("promptTokenCount"))
            completion_tokens = _token_count(usage.get("candidatesTokenCount"))
        except (KeyError, IndexError, TypeError) as error:
            raise LLMInvalidResponseError("Gemini returned no generated text") from error

        if not text.strip():
            raise LLMInvalidResponseError("LLM provider returned empty text")
        return Generation(text, "gemini", prompt_tokens, completion_tokens)
