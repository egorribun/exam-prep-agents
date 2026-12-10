from __future__ import annotations

from typing import TYPE_CHECKING

from exam_prep import prompts
from exam_prep.llm.base import dumps
from exam_prep.models import Explanation

if TYPE_CHECKING:
    from exam_prep.llm.base import LLMClient
    from exam_prep.models import Evaluation, Question, Topic


class Explainer:
    name = "explainer"

    def __init__(self, llm: LLMClient) -> None:
        self.llm = llm

    def explain(
        self, topic: Topic, question: Question, answer: str, evaluation: Evaluation
    ) -> Explanation:
        user = (
            f"<topic>{dumps(topic.model_dump())}</topic>\n"
            f"<question>{question.text}</question>\n"
            f"<answer>{answer.strip() or '(нет ответа)'}</answer>\n"
            f"<feedback>{evaluation.feedback}</feedback>\n"
            f"<missing>{dumps(evaluation.missing_points)}</missing>"
        )
        return self.llm.structured(
            agent="explainer",
            system=prompts.EXPLAINER,
            user=user,
            schema=Explanation,
            temperature=0.5,
        )
