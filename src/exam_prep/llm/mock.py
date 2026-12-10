from __future__ import annotations

import hashlib
import json
import re
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from typing import Any, cast

from pydantic import BaseModel

from exam_prep.llm.base import T, UsageTracker
from exam_prep.models import (
    Difficulty,
    Evaluation,
    Explanation,
    PlannerOutput,
    QuestionDraft,
    QuestionSetOutput,
    ReplanOutput,
    ReviewDraft,
    TicketDraftOutput,
    TicketQuestionDraft,
    TopicAssessmentDraft,
)

Responder = Callable[[str, str, type[BaseModel] | None], Any]


def tag(text: str, name: str) -> str | None:
    match = re.search(rf"<{name}>(.*?)</{name}>", text, re.DOTALL)
    return match.group(1).strip() if match else None


def _stable(seed: str, modulo: int) -> int:
    return int(hashlib.md5(seed.encode()).hexdigest(), 16) % modulo


_WORDS = [
    "модель",
    "контекст",
    "токен",
    "вектор",
    "агент",
    "граф",
    "запрос",
    "эмбеддинг",
    "индекс",
    "оценка",
    "метрика",
    "данные",
    "внимание",
    "слой",
    "обучение",
    "генерация",
    "поиск",
    "ответ",
    "память",
    "инструмент",
    "план",
    "шаг",
]


class MockLLM:
    def __init__(self, *, usage: UsageTracker | None = None) -> None:
        self.usage = usage or UsageTracker()

    def structured(
        self,
        *,
        agent: str,
        system: str,
        user: str,
        schema: type[T],
        temperature: float | None = None,
    ) -> T:
        del temperature
        self.usage.record(agent, seconds=0.0)
        result = self._respond(agent, system, user, schema)
        if isinstance(result, schema):
            return result
        return schema.model_validate(result)

    def text(
        self,
        *,
        agent: str,
        system: str,
        user: str,
        temperature: float | None = None,
    ) -> str:
        del temperature
        self.usage.record(agent, seconds=0.0)
        return str(self._respond(agent, system, user, None))

    def _respond(self, agent: str, system: str, user: str, schema: type[BaseModel] | None) -> Any:
        handlers: dict[str, Callable[[str, str], Any]] = {
            "planner": self._planner,
            "replanner": self._replanner,
            "questioner": self._questioner,
            "examiner": self._examiner,
            "explainer": self._explainer,
            "student": self._student,
            "ticket_generator": self._tickets,
        }
        handler = handlers.get(agent)
        if handler is None:
            raise KeyError(f"MockLLM has no handler for agent {agent!r} (schema={schema})")
        return handler(system, user)

    @staticmethod
    def _planner(_system: str, user: str) -> PlannerOutput:
        topics = json.loads(tag(user, "topics") or "[]")
        assessments = []
        for t in topics:
            complexity = 2 + _stable(t["id"], 3)
            importance = 3 + _stable(t["title"], 3)
            assessments.append(
                TopicAssessmentDraft(
                    topic_id=t["id"],
                    complexity=complexity,
                    importance=importance,
                    hours=float(complexity),
                    rationale=f"Сложность {complexity}/5, важность {importance}/5.",
                )
            )
        return PlannerOutput(
            assessments=assessments,
            strategy="Сначала важные и сложные темы, в конце — повторение слабых мест.",
        )

    @staticmethod
    def _replanner(_system: str, user: str) -> ReplanOutput:
        failed = json.loads(tag(user, "failed") or "[]")
        return ReplanOutput(
            reviews=[
                ReviewDraft(topic_id=t["id"], hours=1.5, focus="Разобрать ошибки и базовые понятия")
                for t in failed
            ],
            note="Две темы подряд не сданы — добавлено повторение перед оставшимися темами.",
        )

    @staticmethod
    def _questioner(_system: str, user: str) -> QuestionSetOutput:
        topic = json.loads(tag(user, "topic") or "{}")
        count = int(tag(user, "count") or 4)
        title = topic.get("title", "тема")
        points = [p.strip() for p in topic.get("description", "").split(",") if p.strip()]
        points = points or [f"определение: {title}", "пример применения"]
        templates = [
            "Что такое «{t}»? Дайте определение и назовите основные понятия.",
            "Как на практике применяется «{t}»? Приведите пример.",
            "Какие ограничения и компромиссы есть у подхода «{t}»?",
            "Сравните «{t}» с альтернативными подходами и обоснуйте выбор.",
            "Спроектируйте решение задачи с использованием «{t}» и оцените риски.",
        ]
        levels = [Difficulty.BASIC, Difficulty.MEDIUM, Difficulty.ADVANCED]
        batch = len(json.loads(tag(user, "avoid") or "[]")) // max(1, count)
        suffix = f" (вариант {batch + 1})" if batch else ""
        return QuestionSetOutput(
            questions=[
                QuestionDraft(
                    text=templates[i % len(templates)].format(t=title) + suffix,
                    difficulty=levels[min(i, 2)] if i < 3 else levels[i % 3],
                    expected_points=points[:4],
                )
                for i in range(count)
            ]
        )

    @staticmethod
    def _examiner(_system: str, user: str) -> Evaluation:
        answer = tag(user, "answer") or ""
        expected = json.loads(tag(user, "expected") or "[]")
        words = len(answer.split())
        score = max(0, min(10, words // 7))
        covered = expected[: score * len(expected) // 10] if expected else []
        return Evaluation(
            score=score,
            feedback=(
                "Ответ полный и аргументированный."
                if score >= 7
                else "Есть верные идеи, но не хватает деталей."
                if score >= 4
                else "Ответ слишком поверхностный, ключевые понятия не раскрыты."
            ),
            correct_points=covered,
            missing_points=[p for p in expected if p not in covered],
        )

    @staticmethod
    def _explainer(_system: str, user: str) -> Explanation:
        topic = json.loads(tag(user, "topic") or "{}")
        title = topic.get("title", "тема")
        return Explanation(
            summary=f"«{title}» — это способ решать задачу по шагам, понимая, зачем нужен каждый.",
            analogy="Как рецепт блюда: ингредиенты — данные, шаги рецепта — алгоритм.",
            examples=[f"Простой пример: применяем «{title}» к учебной задаче."],
            mnemonic="ОПП: Определение → Пример → Подводные камни.",
            key_takeaways=["Знать определение", "Уметь привести пример", "Помнить ограничения"],
        )

    @staticmethod
    def _student(_system: str, user: str) -> str:
        level = tag(user, "level") or "medium"
        question = tag(user, "question") or ""
        studied = int(tag(user, "studied") or 0)
        jitter = _stable(question, 15)
        base = {"weak": 7, "medium": 22, "strong": 56}.get(level, 22)
        bonus = {"weak": 12, "medium": 12, "strong": 4}.get(level, 10) * min(studied, 2)
        n_words = base + jitter + bonus
        seed = _stable(question + level, len(_WORDS))
        words = [_WORDS[(seed + i * 7) % len(_WORDS)] for i in range(n_words)]
        return " ".join(words).capitalize() + "."

    @staticmethod
    def _tickets(_system: str, user: str) -> TicketDraftOutput:
        slots = json.loads(tag(user, "slots") or "[]")
        number = int(tag(user, "ticket") or 1)
        templates = [
            "Раскройте понятие «{t}» и его роль в LLM-системах.",
            "Опишите типичный пайплайн, в котором используется «{t}».",
            "Какие ошибки чаще всего допускают при работе с «{t}»?",
            "Как оценить качество решения, построенного на «{t}»?",
        ]
        return TicketDraftOutput(
            questions=[
                TicketQuestionDraft(
                    topic_id=s["topic_id"],
                    text=templates[(number + i) % len(templates)].format(t=s["title"]),
                    difficulty=Difficulty(s["difficulty"]),
                )
                for i, s in enumerate(slots)
            ]
        )


class ScriptedLLM(MockLLM):
    """Mock with scripted answers per agent; unscripted calls fall back to the heuristics."""

    def __init__(
        self,
        script: Mapping[str, Sequence[Any]] | None = None,
        *,
        usage: UsageTracker | None = None,
    ) -> None:
        super().__init__(usage=usage)
        self.queues: dict[str, deque[Any]] = {k: deque(v) for k, v in (script or {}).items()}
        self.calls: list[tuple[str, str]] = []

    def _respond(self, agent: str, system: str, user: str, schema: type[BaseModel] | None) -> Any:
        self.calls.append((agent, user))
        queue = self.queues.get(agent)
        if queue:
            item = queue.popleft()
            if callable(item) and not isinstance(item, BaseModel):
                return cast("Responder", item)(system, user, schema)
            return item
        return super()._respond(agent, system, user, schema)
