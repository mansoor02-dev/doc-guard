from app.config import settings
from app.llm.client import LLMError, LLMProvider, Provider
from app.llm.gemini import GeminiProvider
from app.llm.openrouter import OpenRouterProvider


def create_provider(provider: Provider | None = None) -> LLMProvider:
    selected_provider = provider or settings.llm_provider

    if selected_provider == "gemini":
        api_key = settings.gemini_api_key
        if not api_key:
            raise LLMError("GEMINI_API_KEY is required for the Gemini provider")
        return GeminiProvider(api_key, settings.gemini_model)

    if selected_provider == "openrouter":
        api_key = settings.openrouter_api_key
        if not api_key:
            raise LLMError("OPENROUTER_API_KEY is required for the OpenRouter provider")
        return OpenRouterProvider(api_key, settings.openrouter_model)

    raise LLMError("Unsupported LLM provider")
