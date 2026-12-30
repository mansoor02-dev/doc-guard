from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    database_url: str
    llm_provider: Literal["gemini", "openrouter"] = "gemini"
    hf_token: str | None = Field(default=None, repr=False)
    gemini_api_key: str | None = Field(default=None, repr=False)
    openrouter_api_key: str | None = Field(default=None, repr=False)
    gemini_model: str = Field(default="gemini-2.5-flash", min_length=1)
    openrouter_model: str = Field(
        default="perplexity/pplx-decider-flash-v1.3:free",
        min_length=1,
    )
    vector_min_similarity: float = Field(default=0.35, ge=-1.0, le=1.0)

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )


settings = Settings()