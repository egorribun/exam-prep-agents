from __future__ import annotations

from typing import TYPE_CHECKING, Any

from rich import box
from rich.console import Console, Group
from rich.markdown import Markdown
from rich.panel import Panel
from rich.rule import Rule
from rich.table import Table
from rich.text import Text

from exam_prep.logic import final_statuses
from exam_prep.models import TopicStatus

if TYPE_CHECKING:
    from exam_prep.llm.base import UsageTracker
    from exam_prep.models import (
        Course,
        Evaluation,
        ExamTicket,
        Explanation,
        Question,
        StudyPlan,
        TicketResult,
        TopicResult,
    )

AGENT_STYLE = {
    "Planner": "bold magenta",
    "Questioner": "bold cyan",
    "Examiner": "bold yellow",
    "Explainer": "bold green",
    "Student": "bold blue",
}


def score_style(score: float, threshold: float = 4.0) -> str:
    if score < threshold:
        return "bold red"
    if score < 7:
        return "bold yellow"
    return "bold green"


def _agent(name: str) -> Text:
    return Text(f"[{name}] ", style=AGENT_STYLE.get(name, "bold"))


class SessionView:
    def __init__(self, console: Console, course: Course, *, threshold: float = 4.0) -> None:
        self.console = console
        self.course = course
        self.threshold = threshold

    def plan(self, plan: StudyPlan, *, title: str | None = None) -> None:
        table = Table(
            title=title or f"План подготовки · {plan.days_left} дн. × {plan.hours_per_day} ч",
            box=box.ROUNDED,
            title_style="bold magenta",
            expand=False,
        )
        table.add_column("День", justify="center")
        table.add_column("Тема")
        table.add_column("Тип", justify="center")
        table.add_column("Сложн.", justify="center")
        table.add_column("Важн.", justify="center")
        table.add_column("Часы", justify="right")
        table.add_column("Комментарий", style="dim", max_width=48)
        for item in plan.items:
            kind = "[green]учёба[/]" if item.kind == "study" else "[yellow]повтор[/]"
            table.add_row(
                str(item.day),
                Text(item.title),
                kind,
                str(item.complexity) if item.kind == "study" else "—",
                str(item.importance) if item.kind == "study" else "—",
                f"{item.hours:g}",
                Text(item.note),
            )
        table.caption = f"Всего: {plan.total_hours:g} ч"
        self.console.print(table)
        for warning in plan.warnings:
            self.console.print(Text(f"⚠ {warning}", style="bold yellow"))
        if plan.strategy and plan.revision == 0:
            self.console.print(
                Panel(Text(plan.strategy), title="Стратегия", border_style="magenta")
            )

    def topic_header(self, topic_id: str, *, is_review: bool) -> None:
        topic = self.course.topic(topic_id)
        suffix = " · повторение" if is_review else ""
        self.console.print(Rule(Text(f"{topic.title}{suffix}", style="bold"), style="cyan"))

    def question(self, question: Question, *, attempt: int, phase: str = "training") -> None:
        head = Text.assemble(
            _agent("Examiner"),
            (f"Вопрос {attempt}" if phase == "final" else f"Попытка {attempt}", "bold"),
            (f" · {question.difficulty.label}", "dim"),
        )
        body = Text(question.text)
        if question.based_on:
            body.append(
                f"\nс опорой на вопросы прошлых экзаменов: {len(question.based_on)}", style="dim"
            )
        self.console.print(Panel(body, title=head, title_align="left", border_style="yellow"))

    def answer(self, answer: str) -> None:
        self.console.print(
            Panel(Text(answer), title=_agent("Student"), title_align="left", border_style="blue")
        )

    def evaluation(self, evaluation: Evaluation) -> None:
        style = score_style(evaluation.score, self.threshold)
        lines: list[Any] = [Text.assemble(("Оценка: ", "bold"), (f"{evaluation.score}/10", style))]
        lines.append(Text(evaluation.feedback))
        if evaluation.missing_points:
            lines.append(Text("Упущено: " + "; ".join(evaluation.missing_points), style="dim"))
        self.console.print(
            Panel(Group(*lines), title=_agent("Examiner"), title_align="left", border_style=style)
        )

    def explanation(self, explanation: Explanation) -> None:
        md = "\n".join(
            [
                explanation.summary,
                "",
                f"**Аналогия.** {explanation.analogy}",
                "",
                "**Примеры:**",
                *[f"- {e}" for e in explanation.examples],
                "",
                f"**Мнемоника.** {explanation.mnemonic}",
                "",
                "**Запомнить:**",
                *[f"- {k}" for k in explanation.key_takeaways],
            ]
        )
        self.console.print(
            Panel(Markdown(md), title=_agent("Explainer"), title_align="left", border_style="green")
        )

    def topic_closed(self, result: TopicResult) -> None:
        if result.status is TopicStatus.PASSED:
            self.console.print(
                Text.assemble(
                    (f"✔ Тема «{result.title}» сдана", "green"), f" (оценка {result.last_score})"
                )
            )
        else:
            self.console.print(
                Text.assemble(
                    (f"✘ Тема «{result.title}» — требует повторения", "red"),
                    f" (лимит {len(result.attempts)} попыток исчерпан)",
                )
            )

    def replan(self, plan: StudyPlan) -> None:
        note = plan.revision_notes[-1] if plan.revision_notes else ""
        self.console.print(
            Panel(
                Text(note),
                title=Text.assemble(_agent("Planner"), "План пересмотрен"),
                title_align="left",
                border_style="magenta",
            )
        )
        self.plan(plan, title=f"План подготовки · ревизия {plan.revision}")

    def ticket(self, ticket: ExamTicket) -> None:
        self.console.print(Rule("[bold]Итоговый экзаменационный билет[/]", style="magenta"))
        table = Table(box=box.SIMPLE_HEAVY, show_header=True)
        table.add_column("#", justify="right")
        table.add_column("Тема")
        table.add_column("Уровень")
        table.add_column("Вопрос")
        for i, q in enumerate(ticket.questions, start=1):
            title = self.course.topic(q.topic_id).title
            table.add_row(str(i), Text(title), q.difficulty.label, Text(q.text))
        self.console.print(table)

    def final(self, final: TicketResult, results: list[TopicResult]) -> None:
        latest = final_statuses(results)
        table = Table(title="Итоги подготовки", box=box.ROUNDED, title_style="bold")
        table.add_column("Тема")
        table.add_column("Попытки", justify="center")
        table.add_column("Оценки", justify="center")
        table.add_column("Статус")
        for topic in self.course.topics:
            r = latest.get(topic.id)
            if r is None:
                continue
            visits = [x for x in results if x.topic_id == topic.id]
            scores = " → ".join(str(a.evaluation.score) for v in visits for a in v.attempts)
            status = (
                "[green]сдана[/]"
                if r.status is TopicStatus.PASSED
                else "[red]требует повторения[/]"
            )
            attempts = str(sum(len(v.attempts) for v in visits))
            table.add_row(Text(topic.title), attempts, scores, status)
        self.console.print(table)

        ticket_table = Table(title="Итоговый билет", box=box.ROUNDED, title_style="bold")
        ticket_table.add_column("#", justify="right")
        ticket_table.add_column("Тема")
        ticket_table.add_column("Оценка", justify="center")
        for i, a in enumerate(final.answers, start=1):
            ticket_table.add_row(
                str(i),
                Text(self.course.topic(a.question.topic_id).title),
                Text(str(a.evaluation.score), style=score_style(a.evaluation.score)),
            )
        self.console.print(ticket_table)
        style = {5: "bold green", 4: "bold green", 3: "bold yellow"}.get(
            final.grade.grade, "bold red"
        )
        self.console.print(
            Panel(
                Text.assemble(
                    ("Средний балл: ", "bold"),
                    f"{final.grade.average:.1f}/10   ",
                    ("Итоговая оценка: ", "bold"),
                    (f"{final.grade.grade} ({final.grade.label})", style),
                ),
                border_style=style,
            )
        )

    def usage(self, usage: UsageTracker) -> None:
        table = Table(title="Вызовы LLM по агентам", box=box.SIMPLE, title_style="dim")
        table.add_column("Агент")
        table.add_column("Вызовы", justify="right")
        table.add_column("Токены", justify="right")
        table.add_column("Время, с", justify="right")
        for name, u in usage.snapshot().items():
            tokens = int(u["prompt_tokens"] + u["completion_tokens"])
            table.add_row(name, str(int(u["calls"])), str(tokens), f"{u['seconds']:.1f}")
        self.console.print(table)

    def on_update(  # noqa: PLR0912 - one branch per graph node
        self, node: str, update: dict[str, Any], state: dict[str, Any]
    ) -> None:
        if not update:
            return
        if node == "planner":
            self.plan(update["plan"])
        elif node == "next_topic" and update.get("current") is not None:
            cur = update["current"]
            self.topic_header(cur.topic_id, is_review=cur.is_review)
        elif node == "examiner_ask":
            cur = update["current"]
            self.question(update["pending_question"], attempt=len(cur.attempts) + 1)
        elif node == "answer" and state.get("student_level") is not None:
            self.answer(update["pending_answer"])
        elif node == "examiner_grade":
            self.evaluation(update["current"].attempts[-1].evaluation)
        elif node == "explainer":
            explanation = update["current"].attempts[-1].explanation
            if explanation is not None:
                self.explanation(explanation)
        elif node == "close_topic":
            self.topic_closed(update["results"][-1])
        elif node == "replan":
            self.replan(update["plan"])
        elif node == "build_ticket":
            self.ticket(update["ticket"])
        elif node == "ticket_answer" and state.get("student_level") is not None:
            # in human mode the question was already shown when the graph paused
            index = len(state.get("ticket_answers", [])) + 1
            self.question(update["pending_question"], attempt=index, phase="final")
            self.answer(update["pending_answer"])
        elif node == "ticket_grade":
            self.evaluation(update["ticket_answers"][-1].evaluation)
        elif node == "finalize":
            self.final(update["final"], state.get("results", []))
