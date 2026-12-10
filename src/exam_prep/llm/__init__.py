from __future__ import annotations

from typing import TYPE_CHECKING

from exam_prep.llm.base import LLMClient, LLMError, UsageTracker
from exam_prep.llm.mock import MockLLM, ScriptedLLM

if TYPE_CHECKING:
    from exam_prep.config import Settings

__all__ = ["LLMClient", "LLMError", "MockLLM", "ScriptedLLM", "UsageTracker", "create_llm"]


def create_llm(settings: Settings) -> LLMClient:
    if settings.llm_provider == "mock":
        return MockLLM()
    from exam_prep.llm.openai_compat import OpenAICompatibleClient  # noqa: PLC0415

    return OpenAICompatibleClient(settings)
