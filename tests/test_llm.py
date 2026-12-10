from __future__ import annotations

import json
from dataclasses import dataclass
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import httpx
import openai
import pytest

from exam_prep.llm import LLMError, MockLLM, ScriptedLLM, UsageTracker, create_llm
from exam_prep.llm.base import (
    clean_completion,
    clean_question_text,
    dumps,
    extract_json,
    schema_for,
)
from exam_prep.llm.openai_compat import OpenAICompatibleClient
from exam_prep.models import (
    Evaluation,
    PlannerOutput,
    QuestionSetOutput,
    ReplanOutput,
    TicketDraftOutput,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

    from exam_prep.config import Settings


@dataclass
class _Empty:
    finish_reason: str


class _Completions:
    def __init__(self, script: list[object]) -> None:
        self.script = list(script)
        self.calls: list[dict[str, Any]] = []

    def create(self, **kwargs: Any) -> SimpleNamespace:
        self.calls.append(kwargs)
        if not self.script:
            raise AssertionError("unexpected extra LLM call")
        reply = self.script.pop(0)
        if isinstance(reply, Exception):
            raise reply
        content, finish = (
            (None, reply.finish_reason) if isinstance(reply, _Empty) else (reply, "stop")
        )
        return SimpleNamespace(
            choices=[
                SimpleNamespace(message=SimpleNamespace(content=content), finish_reason=finish)
            ],
            usage=SimpleNamespace(prompt_tokens=1, completion_tokens=2),
        )


def _client(
    settings: Settings, script: list[object]
) -> tuple[OpenAICompatibleClient, _Completions]:
    client = OpenAICompatibleClient(settings)
    completions = _Completions(script)
    client._client = SimpleNamespace(chat=SimpleNamespace(completions=completions))  # type: ignore[assignment]
    return client, completions


def _objects(node: object) -> Iterator[dict[str, Any]]:
    if isinstance(node, dict):
        if node.get("type") == "object" and "properties" in node:
            yield node
        for value in node.values():
            yield from _objects(value)
    elif isinstance(node, list):
        for value in node:
            yield from _objects(value)


@pytest.mark.parametrize(
    ("raw", "cleaned"),
    [
        ("<think>рассуждение</think>Ответ", "Ответ"),
        ("рассуждение</think>\n\nОтвет", "Ответ"),  # opening tag consumed by the template
        ("<THINK>\nмного\nтекста\n</THINK> ответ ", "ответ"),
        ("без тегов", "без тегов"),
        # only the leading block is reasoning; later tags are part of the answer
        ("<think>a</think>x<think>b</think>y", "x<think>b</think>y"),
    ],
)
def test_clean_completion_strips_reasoning_blocks(raw: str, cleaned: str) -> None:
    assert clean_completion(raw) == cleaned


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ('{"a": 1}', '{"a": 1}'),
        ('```json\n{"a": 1}\n```', '{"a": 1}'),
        ('```\n{"a": 1}\n```', '{"a": 1}'),
        ('Вот результат: {"a": 1} Готово.', '{"a": 1}'),
        ('<think>шаги</think>\n```json\n{"a": {"b": 2}}\n```', '{"a": {"b": 2}}'),
        ("не JSON вовсе", "не JSON вовсе"),
    ],
)
def test_extract_json_finds_the_object_in_a_completion(raw: str, expected: str) -> None:
    assert extract_json(raw) == expected


def test_extract_json_drops_prose_after_a_leading_object() -> None:
    assert extract_json('{"a": 1} Надеюсь, помогло.') == '{"a": 1}'


@pytest.mark.parametrize(
    "model", [PlannerOutput, ReplanOutput, QuestionSetOutput, TicketDraftOutput, Evaluation]
)
def test_every_object_in_the_schema_forbids_additional_properties(model: Any) -> None:
    objects = list(_objects(schema_for(model)))
    assert objects
    assert all(obj["additionalProperties"] is False for obj in objects)


def test_schema_for_closes_nested_models_as_well() -> None:
    schema = schema_for(PlannerOutput)
    assert schema["additionalProperties"] is False
    assert schema["$defs"]["TopicAssessmentDraft"]["additionalProperties"] is False


def test_dumps_is_compact_and_keeps_cyrillic_readable() -> None:
    evaluation = Evaluation(score=5, feedback="Хорошо")
    assert dumps(evaluation) == (
        '{"score":5,"feedback":"Хорошо","correct_points":[],"missing_points":[]}'
    )
    assert dumps({"тема": "Альфа"}) == '{"тема": "Альфа"}'


def test_structured_repairs_an_invalid_reply_once_and_reports_the_error(settings: Settings) -> None:
    invalid = '{"score": 99, "feedback": "перебор"}'
    client, completions = _client(settings, [invalid, '{"score": 7, "feedback": "ok"}'])
    result = client.structured(agent="examiner", system="s", user="u", schema=Evaluation)

    assert result == Evaluation(score=7, feedback="ok")
    assert client.usage.by_agent["examiner"].repairs == 1
    assert client.usage.by_agent["examiner"].calls == 2
    repair = completions.calls[1]["messages"]
    assert repair[-2] == {"role": "assistant", "content": invalid}
    assert repair[-1]["role"] == "user"
    assert "Ошибки" in repair[-1]["content"]
    assert "score" in repair[-1]["content"]


def test_structured_sends_a_json_schema_response_format(settings: Settings) -> None:
    client, completions = _client(settings, ['{"score": 3, "feedback": "ok"}'])
    client.structured(agent="examiner", system="s", user="u", schema=Evaluation, temperature=0.0)
    call = completions.calls[0]
    assert call["response_format"]["type"] == "json_schema"
    assert call["response_format"]["json_schema"]["name"] == "Evaluation"
    assert call["temperature"] == 0.0
    assert call["max_tokens"] == settings.llm_max_tokens


def test_structured_gives_up_with_llm_error_after_the_retry_budget(settings: Settings) -> None:
    client, completions = _client(settings, ["{}", "{}", "{}"])
    with pytest.raises(LLMError, match="no valid Evaluation"):
        client.structured(agent="examiner", system="s", user="u", schema=Evaluation)
    assert len(completions.calls) == settings.llm_max_retries + 1
    assert client.usage.by_agent["examiner"].repairs == settings.llm_max_retries


def test_empty_completion_raises_llm_error(settings: Settings) -> None:
    client, _ = _client(settings, [_Empty("stop")])
    with pytest.raises(LLMError, match="empty completion"):
        client.structured(agent="examiner", system="s", user="u", schema=Evaluation)


def test_empty_completion_explains_the_finish_reason_and_the_fix(settings: Settings) -> None:
    client, _ = _client(settings, [_Empty("length")])
    with pytest.raises(LLMError, match="finish_reason=length") as info:
        client.text(agent="student", system="s", user="u")
    assert "EXAM_PREP_LLM_MAX_TOKENS" in str(info.value)


def test_reasoning_effort_is_switched_off_by_default(settings: Settings) -> None:
    client, completions = _client(settings, ["Ответ."])
    client.text(agent="student", system="s", user="u")
    assert completions.calls[0]["reasoning_effort"] == "none"


def test_reasoning_effort_can_be_left_out_for_servers_without_it(settings: Settings) -> None:
    configured = settings.model_copy(update={"llm_reasoning_effort": ""})
    client, completions = _client(configured, ["Ответ."])
    client.text(agent="student", system="s", user="u")
    assert "reasoning_effort" not in completions.calls[0]


@pytest.mark.parametrize(
    ("raw", "cleaned"),
    [
        ("basic: Что такое RAG?", "Что такое RAG?"),
        ("Medium - Опишите механизм внимания.", "Опишите механизм внимания."),
        ("(базовый) — Что такое токен?", "Что такое токен?"),
        ("Средний балл зависит от весов.", "Средний балл зависит от весов."),
        ("Как работает basic-режим?", "Как работает basic-режим?"),
    ],
)
def test_clean_question_text_drops_a_leading_difficulty_label(raw: str, cleaned: str) -> None:
    assert clean_question_text(raw) == cleaned


def test_text_strips_reasoning_and_passes_the_temperature(settings: Settings) -> None:
    client, completions = _client(settings, ["<think>план</think>\nОтвет студента."])
    reply = client.text(agent="student", system="s", user="u", temperature=0.2)
    assert reply == "Ответ студента."
    assert completions.calls[0]["temperature"] == 0.2
    assert "response_format" not in completions.calls[0]


def test_usage_is_recorded_from_the_response(settings: Settings) -> None:
    client, _ = _client(settings, ["Ответ."])
    client.text(agent="student", system="s", user="u")
    usage = client.usage.by_agent["student"]
    assert (usage.calls, usage.prompt_tokens, usage.completion_tokens) == (1, 1, 2)


def test_transient_connection_errors_are_retried(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    # tenacity waits between attempts; skip the real sleeps so the test stays instant
    monkeypatch.setattr(OpenAICompatibleClient._create.retry, "sleep", lambda _seconds: None)
    error = openai.APIConnectionError(
        request=httpx.Request("POST", "http://127.0.0.1:1234/v1/chat/completions")
    )
    client, completions = _client(settings, [error, '{"score": 4, "feedback": "ok"}'])
    result = client.structured(agent="examiner", system="s", user="u", schema=Evaluation)
    assert result.score == 4
    assert len(completions.calls) == 2


def test_create_llm_returns_the_offline_mock_for_the_mock_provider(settings: Settings) -> None:
    assert isinstance(create_llm(settings), MockLLM)


def test_create_llm_builds_the_openai_compatible_client_otherwise(settings: Settings) -> None:
    llm = create_llm(settings.model_copy(update={"llm_provider": "openai"}))
    assert isinstance(llm, OpenAICompatibleClient)


def test_usage_tracker_totals_and_snapshot() -> None:
    tracker = UsageTracker()
    tracker.record("examiner", seconds=0.5, prompt_tokens=10, completion_tokens=4)
    tracker.record("examiner", seconds=0.5, prompt_tokens=10, completion_tokens=4, repaired=True)
    tracker.record("student", seconds=1.0, prompt_tokens=3, completion_tokens=2)

    assert tracker.total_calls == 3
    assert tracker.total_tokens == 33
    assert tracker.total_seconds == pytest.approx(2.0)
    snapshot = tracker.snapshot()
    assert list(snapshot) == ["examiner", "student"]
    assert snapshot["examiner"] == {
        "calls": 2,
        "prompt_tokens": 20,
        "completion_tokens": 8,
        "seconds": 1.0,
        "repairs": 1,
    }


def test_scripted_llm_answers_in_order_and_records_every_call(
    make_evaluation: Callable[..., Evaluation],
) -> None:
    llm = ScriptedLLM({"examiner": [make_evaluation(1), make_evaluation(9)]})
    first = llm.structured(agent="examiner", system="s", user="u1", schema=Evaluation)
    second = llm.structured(agent="examiner", system="s", user="u2", schema=Evaluation)
    assert (first.score, second.score) == (1, 9)
    assert llm.calls == [("examiner", "u1"), ("examiner", "u2")]


def test_scripted_llm_runs_callables_then_falls_back_to_heuristics() -> None:
    def respond(_system: str, _user: str, _schema: object) -> Evaluation:
        return Evaluation(score=5, feedback="из функции")

    llm = ScriptedLLM({"examiner": [respond]})
    assert llm.structured(agent="examiner", system="", user="", schema=Evaluation).score == 5
    plan = llm.structured(
        agent="planner", system="", user="<topics>[]</topics>", schema=PlannerOutput
    )
    assert plan.assessments == []


def test_scripted_callables_may_return_plain_dicts_which_are_validated() -> None:
    llm = ScriptedLLM({"examiner": [lambda _s, _u, _schema: {"score": 3, "feedback": "словарь"}]})
    result = llm.structured(agent="examiner", system="", user="", schema=Evaluation)
    assert result == Evaluation(score=3, feedback="словарь")


def test_scripted_text_replies_are_returned_verbatim() -> None:
    llm = ScriptedLLM({"student": ["Мой ответ."]})
    assert llm.text(agent="student", system="s", user="u") == "Мой ответ."


def test_mock_examiner_scores_by_answer_length() -> None:
    user = "<answer>" + " ".join(["слово"] * 14) + "</answer><expected>[]</expected>"
    result = MockLLM().structured(agent="examiner", system="", user=user, schema=Evaluation)
    assert result.score == 2


def test_mock_llm_refuses_agents_it_does_not_know() -> None:
    with pytest.raises(KeyError, match="no handler"):
        MockLLM().text(agent="nobody", system="", user="")


def test_json_that_mentions_think_tags_in_a_string_survives_cleaning() -> None:
    raw = (
        '{"score": 6, "feedback": "Можно отключить блоки <think>...</think> через параметр, '
        'а лишний текст после </think> отрезать.", "correct_points": [], "missing_points": []}'
    )
    assert clean_completion(raw) == raw
    assert json.loads(extract_json(raw))["score"] == 6


def test_leading_reasoning_block_is_still_removed() -> None:
    assert clean_completion('<think>план ответа</think>\n{"a": 1}') == '{"a": 1}'
