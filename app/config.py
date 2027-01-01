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
        default="nvidia/nemotron-3.5-super-vl:free",
        min_length=1,
    )
    vector_min_similarity: float = Field(default=0.35, ge=-1.0, le=1.0)
    context_max_chars: int = Field(default=6000, ge=0)
    retrieval_candidate_pool: int = Field(default=20, ge=1)
    mmr_lambda: float = Field(default=0.7, ge=0.0, le=1.0)
    max_upload_file_size: float = Field(default=10, ge=0.0, le=10) 

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )


settings = Settings()