from __future__ import annotations

import logging
import time
from typing import TYPE_CHECKING, Any

import openai
from pydantic import ValidationError
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from exam_prep.llm.base import LLMError, T, UsageTracker, clean_completion, extract_json, schema_for

if TYPE_CHECKING:
    from openai.types.chat import ChatCompletion, ChatCompletionMessageParam

    from exam_prep.config import Settings

log = logging.getLogger(__name__)

_TRANSIENT = (openai.APIConnectionError, openai.APITimeoutError, openai.InternalServerError)


class OpenAICompatibleClient:
    """LM Studio enforces the JSON schema; Pydantic errors are sent back to the model to fix."""

    def __init__(self, settings: Settings, *, usage: UsageTracker | None = None) -> None:
        self.settings = settings
        self.usage = usage or UsageTracker()
        self._client = openai.OpenAI(
            base_url=settings.llm_base_url,
            api_key=settings.llm_api_key.get_secret_value(),
            timeout=settings.llm_timeout_s,
            max_retries=0,  # retries are handled by tenacity below
        )

    def structured(
        self,
        *,
        agent: str,
        system: str,
        user: str,
        schema: type[T],
        temperature: float | None = None,
    ) -> T:
        messages: list[ChatCompletionMessageParam] = [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]
        response_format: dict[str, Any] = {
            "type": "json_schema",
            "json_schema": {"name": schema.__name__, "schema": schema_for(schema), "strict": True},
        }
        last_error: Exception | None = None
        for attempt in range(self.settings.llm_max_retries + 1):
            raw = self._complete(
                agent,
                messages,
                temperature=temperature,
                response_format=response_format,
                repaired=attempt > 0,
            )
            try:
                return schema.model_validate_json(extract_json(raw))
            except ValidationError as exc:
                last_error = exc
                log.warning("%s: invalid %s (attempt %d): %s", agent, schema.__name__, attempt, exc)
                messages = [
                    *messages,
                    {"role": "assistant", "content": raw},
                    {
                        "role": "user",
                        "content": (
                            "Ответ не прошёл валидацию по схеме. Исправь ошибки и верни "
                            f"только корректный JSON.\nОшибки:\n{_short_errors(exc)}"
                        ),
                    },
                ]
        raise LLMError(f"{agent}: no valid {schema.__name__} after retries") from last_error

    def text(
        self,
        *,
        agent: str,
        system: str,
        user: str,
        temperature: float | None = None,
    ) -> str:
        raw = self._complete(
            agent,
            [{"role": "system", "content": system}, {"role": "user", "content": user}],
            temperature=temperature,
        )
        return clean_completion(raw)

    def _complete(
        self,
        agent: str,
        messages: list[ChatCompletionMessageParam],
        *,
        temperature: float | None,
        response_format: dict[str, Any] | None = None,
        repaired: bool = False,
    ) -> str:
        started = time.perf_counter()
        try:
            response = self._create(messages, temperature, response_format)
        except openai.APIError as exc:
            raise LLMError(
                f"{agent}: запрос к {self.settings.llm_base_url} не удался "
                f"({type(exc).__name__}: {exc})"
            ) from exc
        elapsed = time.perf_counter() - started
        usage = response.usage
        self.usage.record(
            agent,
            seconds=elapsed,
            prompt_tokens=usage.prompt_tokens if usage else 0,
            completion_tokens=usage.completion_tokens if usage else 0,
            repaired=repaired,
        )
        content = response.choices[0].message.content if response.choices else None
        if not content:
            finish = response.choices[0].finish_reason if response.choices else None
            raise LLMError(
                f"{agent}: empty completion from {self.settings.llm_model} "
                f"(finish_reason={finish}; if the model is reasoning, set "
                "EXAM_PREP_LLM_REASONING_EFFORT=none or raise EXAM_PREP_LLM_MAX_TOKENS)"
            )
        log.debug("%s: %.1fs, %s", agent, elapsed, usage)
        return content

    @retry(
        retry=retry_if_exception_type(_TRANSIENT),
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=1, max=10),
        reraise=True,
    )
    def _create(
        self,
        messages: list[ChatCompletionMessageParam],
        temperature: float | None,
        response_format: dict[str, Any] | None,
    ) -> ChatCompletion:
        kwargs: dict[str, Any] = {
            "model": self.settings.llm_model,
            "messages": messages,
            "temperature": self.settings.llm_temperature if temperature is None else temperature,
            "max_tokens": self.settings.llm_max_tokens,
        }
        if response_format is not None:
            kwargs["response_format"] = response_format
        if self.settings.llm_reasoning_effort:
            kwargs["reasoning_effort"] = self.settings.llm_reasoning_effort
        response: ChatCompletion = self._client.chat.completions.create(**kwargs)
        return response


def _short_errors(exc: ValidationError) -> str:
    return "\n".join(
        f"- {'.'.join(str(p) for p in err['loc'])}: {err['msg']}" for err in exc.errors()[:8]
    )
