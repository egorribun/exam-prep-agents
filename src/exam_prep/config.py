from __future__ import annotations

from functools import lru_cache
from importlib import resources
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

LLMProvider = Literal["openai", "mock"]
EmbeddingProvider = Literal["openai", "hash"]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="EXAM_PREP_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    llm_provider: LLMProvider = "openai"
    llm_base_url: str = "http://localhost:1234/v1"
    llm_api_key: SecretStr = SecretStr("lm-studio")
    llm_model: str = "qwen/qwen3.5-9b"
    llm_temperature: float = Field(default=0.4, ge=0.0, le=2.0)
    llm_max_tokens: int = Field(default=2048, gt=0)
    llm_timeout_s: float = Field(default=300.0, gt=0)
    llm_max_retries: int = Field(default=2, ge=0)
    # Qwen3.5 thinks before answering, which makes short JSON replies slow and truncated.
    # "none" turns it off in LM Studio; an empty string omits the parameter.
    llm_reasoning_effort: str = "none"

    embedding_provider: EmbeddingProvider = "openai"
    embedding_base_url: str | None = None
    embedding_model: str = "text-embedding-nomic-embed-text-v1.5"
    embedding_query_prefix: str = "search_query: "
    embedding_document_prefix: str = "search_document: "
    qdrant_url: str = "http://localhost:6333"
    qdrant_collection: str = "past_exam_questions"
    rag_enabled: bool = True
    rag_top_k: int = Field(default=3, ge=1, le=10)

    pass_threshold: float = Field(default=4.0, ge=0, le=10)
    max_attempts_per_topic: int = Field(default=2, ge=1)
    replan_after_consecutive_failures: int = Field(default=2, ge=1)
    questions_per_topic: int = Field(default=4, ge=3, le=5)
    ticket_size: int = Field(default=5, ge=1)

    @property
    def resolved_embedding_base_url(self) -> str:
        return self.embedding_base_url or self.llm_base_url


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()


def data_path(*parts: str) -> Path:
    local = Path.cwd().joinpath("data", *parts)
    if local.exists():
        return local
    packaged = resources.files("exam_prep").joinpath("_data", *parts)
    return Path(str(packaged))
