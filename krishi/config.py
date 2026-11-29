from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    llm_base_url: str = "http://localhost:11434/v1"
    llm_api_key: str = "ollama"
    llm_model: str = "gemma3-krishi"
    llm_price_in: float = 0.0  # USD per 1M input tokens
    llm_price_out: float = 0.0  # USD per 1M output tokens

    embed_model: str = "intfloat/multilingual-e5-small"
    qdrant_path: str = "./.qdrant"
    collection: str = "advisories"
    top_k: int = 4


@lru_cache
def get_settings() -> Settings:
    return Settings()
