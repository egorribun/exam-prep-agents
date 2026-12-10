from __future__ import annotations

import re
from typing import TYPE_CHECKING

from exam_prep import prompts
from exam_prep.llm.base import dumps
from exam_prep.logic import pick_question
from exam_prep.models import Evaluation

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence

    from exam_prep.llm.base import LLMClient
    from exam_prep.models import Difficulty, Question, Topic

_NO_ANSWER_RE = re.compile(r"^\W*(не\s+знаю|не\s+помню|пропуск|skip|pass|-)?\W*$", re.IGNORECASE)


class Examiner:
    name = "examiner"

    def __init__(self, llm: LLMClient) -> None:
        self.llm = llm

    @staticmethod
    def ask(
        pool: Sequence[Question],
        asked_ids: Iterable[str],
        target: Difficulty,
        *,
        max_difficulty: Difficulty | None = None,
    ) -> Question | None:
        return pick_question(pool, asked_ids, target, max_difficulty=max_difficulty)

    def evaluate(self, topic: Topic, question: Question, answer: str) -> Evaluation:
        if _NO_ANSWER_RE.match(answer.strip()):
            return Evaluation(
                score=0,
                feedback="Ответа нет — давай разберём тему, и попробуешь ещё раз.",
                missing_points=list(question.expected_points),
            )
        user = (
            f"<topic>{topic.title}</topic>\n"
            f"<question>{question.text}</question>\n"
            f"<expected>{dumps(question.expected_points)}</expected>\n"
            f"<answer>{answer.strip()}</answer>"
        )
        return self.llm.structured(
            agent="examiner", system=prompts.EXAMINER, user=user, schema=Evaluation, temperature=0.0
        )
