from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    database_url: str
    llm_provider: Literal["gemini", "openrouter"] = "gemini"
    gemini_api_key: str | None = None
    openrouter_api_key: str | None = None
    vector_min_similarity: float = Field(default=0.35, ge=-1.0, le=1.0)

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )


settings = Settings()