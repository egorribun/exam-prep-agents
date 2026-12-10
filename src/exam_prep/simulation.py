from __future__ import annotations

import json
import statistics
import time
from dataclasses import dataclass, field
from itertools import pairwise
from typing import TYPE_CHECKING, Any

from exam_prep.graph import ExamSystem, build_graph, initial_state, recursion_limit
from exam_prep.llm import create_llm
from exam_prep.logic import final_statuses
from exam_prep.models import StudentLevel, TopicStatus

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Sequence
    from pathlib import Path

    from exam_prep.config import Settings
    from exam_prep.llm.base import UsageTracker
    from exam_prep.models import Course, StudyPlan, TicketResult, TopicResult
    from exam_prep.rag.store import QuestionBank


@dataclass
class ScenarioResult:
    level: StudentLevel
    plan: StudyPlan
    initial_plan: StudyPlan
    results: list[TopicResult]
    final: TicketResult
    usage: UsageTracker
    seconds: float
    run: int = 1
    metrics: dict[str, Any] = field(default_factory=dict)


def compute_metrics(
    *,
    level: StudentLevel,
    plan: StudyPlan,
    results: list[TopicResult],
    final: TicketResult,
    usage: UsageTracker,
    seconds: float,
) -> dict[str, Any]:
    first_pass = [r for r in results if not r.is_review]
    latest = final_statuses(results)
    first_scores = [r.attempts[0].evaluation.score for r in first_pass]
    explanations = sum(1 for r in results for a in r.attempts if a.explanation is not None)
    return {
        "level": level.value,
        "level_label": level.label,
        "topics": len(first_pass),
        "passed_first_try": sum(
            1 for r in first_pass if r.status is TopicStatus.PASSED and len(r.attempts) == 1
        ),
        "passed_after_explanation": sum(
            1 for r in first_pass if r.status is TopicStatus.PASSED and len(r.attempts) > 1
        ),
        "needs_review_first_pass": sum(
            1 for r in first_pass if r.status is TopicStatus.NEEDS_REVIEW
        ),
        "needs_review_final": sum(
            1 for r in latest.values() if r.status is TopicStatus.NEEDS_REVIEW
        ),
        "explanations": explanations,
        "replans": plan.revision,
        "revision_notes": list(plan.revision_notes),
        "review_sessions": sum(1 for r in results if r.is_review),
        "total_attempts": sum(len(r.attempts) for r in results),
        "avg_first_score": round(sum(first_scores) / max(1, len(first_scores)), 2),
        "avg_ticket_score": final.grade.average,
        "grade": final.grade.grade,
        "grade_label": final.grade.label,
        "llm_calls": usage.total_calls,
        "llm_tokens": usage.total_tokens,
        "seconds": round(seconds, 1),
        "first_scores_by_topic": {r.topic_id: r.attempts[0].evaluation.score for r in first_pass},
        "ticket_scores": [a.evaluation.score for a in final.answers],
    }


def run_scenario(
    settings: Settings,
    course: Course,
    level: StudentLevel,
    *,
    bank: QuestionBank | None = None,
    on_update: Callable[[str, dict[str, Any], dict[str, Any]], None] | None = None,
    run: int = 1,
) -> ScenarioResult:
    llm = create_llm(settings)
    system = ExamSystem.create(llm, settings, course=course, level=level, bank=bank)
    graph = build_graph(system)
    state: dict[str, Any] = dict(initial_state(course, level))
    initial_plan: StudyPlan | None = None
    started = time.perf_counter()
    for chunk in graph.stream(
        initial_state(course, level),
        {"recursion_limit": recursion_limit(course, settings)},
        stream_mode="updates",
    ):
        for node, update in chunk.items():
            if not isinstance(update, dict):
                continue
            if node == "planner":
                initial_plan = update["plan"]
            state.update(update)
            if on_update is not None:
                on_update(node, update, state)
    seconds = time.perf_counter() - started
    assert initial_plan is not None
    result = ScenarioResult(
        level=level,
        plan=state["plan"],
        initial_plan=initial_plan,
        results=state["results"],
        final=state["final"],
        usage=llm.usage,
        seconds=seconds,
        run=run,
    )
    result.metrics = {
        "run": run,
        **compute_metrics(
            level=level,
            plan=result.plan,
            results=result.results,
            final=result.final,
            usage=result.usage,
            seconds=seconds,
        ),
    }
    return result


def fmt_num(x: float) -> str:
    return f"{x:.2f}".rstrip("0").rstrip(".")


def plural(n: int, one: str, few: str, many: str) -> str:
    if n % 10 == 1 and n % 100 != 11:
        word = one
    elif n % 10 in (2, 3, 4) and n % 100 not in (12, 13, 14):
        word = few
    else:
        word = many
    return f"{n} {word}"


@dataclass(frozen=True)
class Stat:
    values: tuple[float, ...]

    @property
    def mean(self) -> float:
        return round(statistics.fmean(self.values), 2)

    @property
    def low(self) -> float:
        return min(self.values)

    @property
    def high(self) -> float:
        return max(self.values)

    def __str__(self) -> str:
        if self.low == self.high:
            return fmt_num(self.mean)
        return f"{fmt_num(self.mean)} ({fmt_num(self.low)}–{fmt_num(self.high)})"


@dataclass(frozen=True)
class LevelSummary:
    level: StudentLevel
    runs: tuple[ScenarioResult, ...]

    def stat(self, key: str) -> Stat:
        return Stat(tuple(float(r.metrics[key]) for r in self.runs))

    def topic_stat(self, topic_id: str) -> Stat | None:
        scores = tuple(
            float(r.metrics["first_scores_by_topic"][topic_id])
            for r in self.runs
            if topic_id in r.metrics["first_scores_by_topic"]
        )
        return Stat(scores) if scores else None

    def per_run(self, key: str) -> str:
        return ", ".join(fmt_num(r.metrics[key]) for r in self.runs)


def summarize(scenarios: Iterable[ScenarioResult]) -> list[LevelSummary]:
    grouped: dict[StudentLevel, list[ScenarioResult]] = {}
    for s in scenarios:
        grouped.setdefault(s.level, []).append(s)
    return [
        LevelSummary(level, tuple(grouped[level])) for level in StudentLevel if level in grouped
    ]


def ordering_holds(summaries: list[LevelSummary], key: str) -> tuple[int, int]:
    """Only runs that every level finished are compared. Returns ``(held, compared)``."""
    ranked = sorted(summaries, key=lambda s: list(StudentLevel).index(s.level))
    if len(ranked) < 2:
        return 0, 0
    by_run = [{r.run: r.metrics[key] for r in s.runs} for s in ranked]
    common = set(by_run[0]).intersection(*by_run[1:])
    held = sum(1 for run in common if all(lo[run] < hi[run] for lo, hi in pairwise(by_run)))
    return held, len(common)


_ROWS: list[tuple[str, str]] = [
    ("passed_first_try", "Сдано с первой попытки"),
    ("passed_after_explanation", "Сдано после объяснения"),
    ("needs_review_first_pass", "«Требует повторения» после 1-го прохода"),
    ("replans", "Пересмотров плана (Planner)"),
    ("review_sessions", "Повторных проверок тем"),
    ("needs_review_final", "«Требует повторения» в итоге"),
    ("explanations", "Объяснений Explainer"),
    ("total_attempts", "Всего вопросов в тренировке"),
    ("avg_first_score", "Средний балл с первой попытки"),
    ("avg_ticket_score", "Средний балл за итоговый билет"),
    ("grade", "Итоговая оценка"),
    ("llm_calls", "Вызовов LLM"),
]

_ORDERED: list[tuple[str, str]] = [
    ("avg_first_score", "Средний балл с первой попытки"),
    ("avg_ticket_score", "Средний балл за итоговый билет"),
    ("grade", "Итоговая оценка"),
]

# wall-clock time depends on the machine: shown in the terminal, not saved
_NOT_SAVED = frozenset({"seconds"})


def _planned_runs(summaries: list[LevelSummary], runs: int | None) -> int:
    return runs if runs is not None else max((len(s.runs) for s in summaries), default=1)


def comparison_markdown(
    scenarios: list[ScenarioResult],
    course: Course,
    *,
    model: str,
    chart: str | None = None,
    runs: int | None = None,
    failed: Sequence[str] = (),
) -> str:
    summaries = summarize(scenarios)
    planned = _planned_runs(summaries, runs)
    repeated = planned > 1
    header = f"Курс: **{course.name}** · тем: {len(course.topics)} · модель: `{model}`"
    if repeated:
        header += f" · {plural(planned, 'прогон', 'прогона', 'прогонов')} на уровень"
    lines = ["# Симуляция студентов: сравнение сценариев", "", header, ""]
    if repeated and any(len(s.runs) != planned for s in summaries):
        done = ", ".join(f"{s.level.label} {len(s.runs)}" for s in summaries)
        lines += [f"Завершено прогонов: {done}.", ""]
    if failed:
        lines += [f"Не завершены (ошибка LLM): {', '.join(failed)}.", ""]
    if repeated:
        lines += ["В ячейках среднее по прогонам, в скобках минимум и максимум.", ""]
    lines += [
        "| Метрика | " + " | ".join(s.level.label for s in summaries) + " |",
        "|---|" + "---:|" * len(summaries),
    ]
    for key, title in _ROWS:
        lines.append(
            f"| {title} | " + " | ".join(_cell(s, key, repeated) for s in summaries) + " |"
        )
    if chart:
        lines += ["", f"![Сравнение сценариев]({chart})"]
    if repeated:
        lines += _robustness_md(summaries)

    lines += ["", "## Баллы с первой попытки по темам", ""]
    lines.append("| Тема | " + " | ".join(s.level.label for s in summaries) + " |")
    lines.append("|---|" + "---:|" * len(summaries))
    for topic in course.topics:
        row = [str(st) if (st := s.topic_stat(topic.id)) else "—" for s in summaries]
        lines.append(f"| {topic.title} | " + " | ".join(row) + " |")

    lines += ["", "## Как система адаптировалась", ""]
    for s in summaries:
        lines += _adaptation_md(s, repeated)
    pattern = "transcript_<уровень>_<прогон>.md" if repeated else "transcript_<уровень>.md"
    lines += ["", f"Подробные диалоги в файлах `{pattern}`.", ""]
    return "\n".join(lines)


def _cell(s: LevelSummary, key: str, repeated: bool) -> str:
    if key == "grade" and not repeated:
        m = s.runs[0].metrics
        return f"{m['grade']} ({m['grade_label']})"
    return str(s.stat(key))


def robustness(summaries: list[LevelSummary]) -> dict[str, tuple[int, int]]:
    if len(summaries) < 2:
        return {}
    checks = {key: ordering_holds(summaries, key) for key, _ in _ORDERED}
    return {key: hc for key, hc in checks.items() if hc[1]}


def _robustness_md(summaries: list[LevelSummary]) -> list[str]:
    checks = robustness(summaries)
    if not checks:
        return []
    order = " → ".join(s.level.label for s in summaries)
    lines = ["", "## Устойчивость выводов", ""]
    for key, title in _ORDERED:
        if key in checks:
            held, compared = checks[key]
            runs = plural(compared, "прогона", "прогонов", "прогонов")
            lines.append(f"- {title} строго растёт в порядке «{order}» в {held} из {runs}.")
    return lines


def _adaptation_md(s: LevelSummary, repeated: bool) -> list[str]:
    name = f"**{s.level.label.capitalize()} студент"
    notes: list[str] = next(
        (r.metrics["revision_notes"] for r in s.runs if r.metrics["revision_notes"]), []
    )
    if not repeated:
        m = s.runs[0].metrics
        lines = [
            f"- {name}.** Explainer вызван {plural(m['explanations'], 'раз', 'раза', 'раз')}, "
            f"после объяснения сдано тем: {m['passed_after_explanation']}, "
            f"«требует повторения» после первого прохода: {m['needs_review_first_pass']}, "
            f"пересмотров плана: {m['replans']}. Итог: {m['grade']} "
            f"({m['grade_label']}), средний балл за билет {fmt_num(m['avg_ticket_score'])}."
        ]
    else:
        lines = [
            f"- {name}** (по прогонам): итоговая оценка {s.per_run('grade')}; "
            f"средний балл за билет {s.per_run('avg_ticket_score')}; "
            f"объяснений Explainer {s.per_run('explanations')}; "
            f"сдано после объяснения {s.per_run('passed_after_explanation')}; "
            f"«требует повторения» после первого прохода {s.per_run('needs_review_first_pass')}; "
            f"пересмотров плана {s.per_run('replans')}."
        ]
    if notes:
        lines.append(
            "  Как Planner объяснил первый пересмотр (часы в плане потом подгоняет под бюджет "
            f"код): «{notes[0]}»"
        )
    return lines


def transcript_markdown(s: ScenarioResult, course: Course) -> str:
    lines = [f"# Транскрипт: {s.level.label} студент", "", "## Исходный план", ""]
    lines += _plan_md(s.initial_plan)
    for r in s.results:
        suffix = " (повторение)" if r.is_review else ""
        lines += ["", f"## {r.title}{suffix} — {r.status.label}", ""]
        for a in r.attempts:
            q = a.question
            lines += [
                f"**Вопрос {a.number}** ({q.difficulty.label}): {q.text}",
                "",
                f"> {a.answer}",
                "",
                f"**Оценка: {a.evaluation.score}/10.** {a.evaluation.feedback}",
                "",
            ]
            if a.explanation:
                e = a.explanation
                lines += [
                    "<details><summary>Объяснение Explainer</summary>",
                    "",
                    e.summary,
                    "",
                    f"*Аналогия:* {e.analogy}",
                    "",
                    f"*Мнемоника:* {e.mnemonic}",
                    "",
                    "</details>",
                    "",
                ]
    if s.plan.revision:
        lines += ["", f"## План после пересмотра (ревизия {s.plan.revision})", ""]
        lines += [f"> {n}" for n in s.plan.revision_notes]
        lines += ["", *_plan_md(s.plan)]
    lines += ["", "## Итоговый билет", ""]
    for i, ans in enumerate(s.final.answers, start=1):
        title = course.topic(ans.question.topic_id).title
        lines += [
            f"**{i}. [{title}]** {ans.question.text}",
            "",
            f"> {ans.answer}",
            "",
            f"Оценка: **{ans.evaluation.score}/10** — {ans.evaluation.feedback}",
            "",
        ]
    g = s.final.grade
    lines += [f"**Итог: {g.grade} ({g.label}), средний балл {g.average}/10**", ""]
    return "\n".join(lines)


def _plan_md(plan: StudyPlan) -> list[str]:
    rows = ["| День | Тема | Тип | Часы | Комментарий |", "|---:|---|---|---:|---|"]
    for i in plan.items:
        kind = "учёба" if i.kind == "study" else "повторение"
        rows.append(f"| {i.day} | {i.title} | {kind} | {i.hours:g} | {i.note} |")
    return rows


def save_reports(
    scenarios: list[ScenarioResult],
    course: Course,
    out_dir: Path,
    *,
    model: str,
    chart: bool = True,
    runs: int | None = None,
    failed: Sequence[str] = (),
) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    summaries = summarize(scenarios)
    planned = _planned_runs(summaries, runs)
    written: list[Path] = []
    chart_name: str | None = None
    if chart:
        from exam_prep.charts import save_comparison_chart  # noqa: PLC0415

        chart_path = save_comparison_chart(scenarios, course, out_dir / "simulation.png")
        if chart_path is not None:
            chart_name = chart_path.name
            written.append(chart_path)
    if chart_name is None:
        (out_dir / "simulation.png").unlink(missing_ok=True)
    summary = out_dir / "simulation.md"
    summary.write_text(
        comparison_markdown(
            scenarios, course, model=model, chart=chart_name, runs=planned, failed=failed
        ),
        encoding="utf-8",
    )
    written.append(summary)
    for s in scenarios:
        suffix = f"_{s.run}" if planned > 1 else ""
        path = out_dir / f"transcript_{s.level.value}{suffix}.md"
        path.write_text(transcript_markdown(s, course), encoding="utf-8")
        written.append(path)
    for stale in out_dir.glob("transcript_*.md"):
        if stale not in written:
            stale.unlink()
    metrics = out_dir / "simulation.json"
    metrics.write_text(
        json.dumps(
            {
                "model": model,
                "course": course.name,
                "runs_planned": planned,
                "runs_per_level": {s.level.value: len(s.runs) for s in summaries},
                "failed": list(failed),
                "summary": {s.level.value: _summary_json(s) for s in summaries},
                "robustness": {
                    key: {"held": held, "compared": compared}
                    for key, (held, compared) in robustness(summaries).items()
                },
                "scenarios": [
                    {k: v for k, v in s.metrics.items() if k not in _NOT_SAVED} for s in scenarios
                ],
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    written.append(metrics)
    return written


def _summary_json(s: LevelSummary) -> dict[str, dict[str, float]]:
    stats = {key: s.stat(key) for key, _ in _ROWS}
    return {key: {"mean": st.mean, "min": st.low, "max": st.high} for key, st in stats.items()}
