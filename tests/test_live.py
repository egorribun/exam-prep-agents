from __future__ import annotations

import os

import pytest

from exam_prep import prompts
from exam_prep.config import Settings
from exam_prep.llm.openai_compat import OpenAICompatibleClient
from exam_prep.models import Evaluation, StudentLevel

pytestmark = [
    pytest.mark.live,
    pytest.mark.skipif(
        os.environ.get("EXAM_PREP_LIVE") != "1",
        reason="needs a running LM Studio; set EXAM_PREP_LIVE=1 to run",
    ),
]

LM_STUDIO_URL = "http://localhost:1234/v1"


def _client() -> OpenAICompatibleClient:
    return OpenAICompatibleClient(Settings(llm_provider="openai", llm_base_url=LM_STUDIO_URL))


def test_examiner_returns_a_structured_evaluation() -> None:
    result = _client().structured(
        agent="examiner",
        system=prompts.EXAMINER,
        user=(
            "<topic>Архитектура трансформера</topic>\n"
            "<question>Что делает механизм self-attention?</question>\n"
            '<expected>["взвешивание токенов по релевантности", "запросы, ключи и значения"]'
            "</expected>\n"
            "<answer>Он определяет, какие токены важны друг для друга, "
            "через веса внимания.</answer>"
        ),
        schema=Evaluation,
        temperature=0.0,
    )
    assert isinstance(result, Evaluation)
    assert 0 <= result.score <= 10


def test_student_reply_comes_back_as_plain_text() -> None:
    system = prompts.STUDENT.format(
        course="LLM и мультиагентные системы",
        level=StudentLevel.STRONG.value,
        persona=prompts.STUDENT_PERSONAS[StudentLevel.STRONG.value],
    )
    reply = _client().text(
        agent="student",
        system=system,
        user=(
            "<level>strong</level>\n<topic>Архитектура трансформера</topic>\n"
            "<studied>0</studied>\n<question>Что такое self-attention?</question>\n"
            "Ответь на вопрос экзаменатора."
        ),
        temperature=0.4,
    )
    assert reply.strip()
    assert "<think>" not in reply.lower()
