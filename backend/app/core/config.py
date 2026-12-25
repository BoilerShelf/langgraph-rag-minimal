"""Settings. The only place that reads the environment."""

from functools import lru_cache

from pydantic import SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # Which provider builds the model. See app/providers/ and the README.
    model_provider: str = "openai"
    model_name: str = "gpt-6-luna"
    model_api_key: SecretStr = SecretStr("")
    openai_api_key: SecretStr = SecretStr("")
    model_factory: str = ""
    max_retries: int = 2
    top_k: int = 4
    qdrant_url: str = "http://localhost:6335"
    qdrant_collection: str = "sample_documents"

    @field_validator("max_retries")
    @classmethod
    def _retries_not_negative(cls, value: int) -> int:
        if value < 0:
            raise ValueError("MAX_RETRIES must be 0 or more")
        return value

    @field_validator("top_k")
    @classmethod
    def _top_k_positive(cls, value: int) -> int:
        if value < 1:
            raise ValueError("TOP_K must be 1 or more")
        return value


@lru_cache
def get_settings() -> Settings:
    return Settings()
