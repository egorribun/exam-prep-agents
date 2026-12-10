from __future__ import annotations

import json
import sys
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest

from exam_prep.charts import save_comparison_chart
from exam_prep.config import Settings
from exam_prep.course import load_course
from exam_prep.models import StudentLevel, TopicStatus
from exam_prep.simulation import (
    ScenarioResult,
    Stat,
    comparison_markdown,
    fmt_num,
    ordering_holds,
    plural,
    run_scenario,
    save_reports,
    summarize,
    transcript_markdown,
)

if TYPE_CHECKING:
    from exam_prep.models import Course

REPO_ROOT = Path(__file__).resolve().parents[1]
PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
REPORT_METRICS = {
    "passed_first_try",
    "passed_after_explanation",
    "needs_review_first_pass",
    "needs_review_final",
    "replans",
    "review_sessions",
    "explanations",
    "total_attempts",
    "avg_first_score",
    "avg_ticket_score",
    "grade",
    "llm_calls",
    "seconds",
}


@pytest.fixture(scope="module")
def bundled_course() -> Course:
    return load_course(REPO_ROOT / "data" / "course.yaml")


@pytest.fixture(scope="module")
def runs(bundled_course: Course) -> dict[StudentLevel, ScenarioResult]:
    settings = Settings(
        _env_file=None,
        llm_provider="mock",
        embedding_provider="hash",
        qdrant_url=":memory:",
        rag_enabled=False,
    )
    return {level: run_scenario(settings, bundled_course, level) for level in StudentLevel}


@pytest.fixture(scope="module")
def scenarios(runs: dict[StudentLevel, ScenarioResult]) -> list[ScenarioResult]:
    return [runs[StudentLevel.WEAK], runs[StudentLevel.STRONG]]


@pytest.mark.parametrize("level", list(StudentLevel))
def test_each_level_finishes_with_a_plan_results_and_a_grade(
    runs: dict[StudentLevel, ScenarioResult], level: StudentLevel
) -> None:
    result = runs[level]
    assert result.level is level
    assert result.results
    assert result.initial_plan.items
    assert 2 <= result.final.grade.grade <= 5
    assert result.usage.total_calls > 0


def test_strong_students_outscore_weak_ones(runs: dict[StudentLevel, ScenarioResult]) -> None:
    weak = runs[StudentLevel.WEAK].metrics
    strong = runs[StudentLevel.STRONG].metrics
    assert strong["avg_first_score"] > weak["avg_first_score"] + 3
    assert strong["avg_ticket_score"] > weak["avg_ticket_score"]
    assert strong["grade"] > weak["grade"]


def test_only_struggling_students_need_explanations(
    runs: dict[StudentLevel, ScenarioResult],
) -> None:
    assert runs[StudentLevel.WEAK].metrics["explanations"] > 0
    assert runs[StudentLevel.STRONG].metrics["explanations"] == 0


def test_metrics_report_every_key_the_tables_use(
    runs: dict[StudentLevel, ScenarioResult], bundled_course: Course
) -> None:
    metrics = runs[StudentLevel.MEDIUM].metrics
    assert metrics.keys() >= REPORT_METRICS
    assert metrics["level"] == "medium"
    assert metrics["topics"] == len(bundled_course.topics)
    assert set(metrics["first_scores_by_topic"]) == {t.id for t in bundled_course.topics}


@pytest.mark.parametrize("level", list(StudentLevel))
def test_first_pass_metrics_partition_the_topics(
    runs: dict[StudentLevel, ScenarioResult], level: StudentLevel, bundled_course: Course
) -> None:
    metrics = runs[level].metrics
    partition = (
        metrics["passed_first_try"]
        + metrics["passed_after_explanation"]
        + metrics["needs_review_first_pass"]
    )
    assert partition == len(bundled_course.topics)


def test_strong_student_passes_everything_on_the_first_try(
    runs: dict[StudentLevel, ScenarioResult], bundled_course: Course
) -> None:
    metrics = runs[StudentLevel.STRONG].metrics
    assert metrics["passed_first_try"] == len(bundled_course.topics)
    assert metrics["needs_review_final"] == 0


def test_run_scenario_reports_every_graph_node_to_the_callback(
    bundled_course: Course,
) -> None:
    settings = Settings(
        _env_file=None,
        llm_provider="mock",
        embedding_provider="hash",
        qdrant_url=":memory:",
        rag_enabled=False,
    )
    seen: list[str] = []
    run_scenario(
        settings,
        bundled_course,
        StudentLevel.STRONG,
        on_update=lambda node, _update, _state: seen.append(node),
    )
    assert {"planner", "examiner_grade", "build_ticket", "finalize"} <= set(seen)


def test_comparison_table_has_a_column_per_level_and_a_row_per_topic(
    scenarios: list[ScenarioResult], bundled_course: Course
) -> None:
    text = comparison_markdown(scenarios, bundled_course, model="mock")
    assert text.startswith("# Симуляция студентов")
    assert "| Метрика | слабый | сильный |" in text
    assert "прогон" not in text
    assert "Устойчивость" not in text
    for topic in bundled_course.topics:
        assert f"| {topic.title} |" in text
    assert "![Сравнение сценариев]" not in text


def test_comparison_links_the_chart_when_one_is_given(
    scenarios: list[ScenarioResult], bundled_course: Course
) -> None:
    text = comparison_markdown(scenarios, bundled_course, model="mock", chart="simulation.png")
    assert "![Сравнение сценариев](simulation.png)" in text


def test_transcript_shows_the_plan_attempts_explanations_and_the_grade(
    runs: dict[StudentLevel, ScenarioResult], bundled_course: Course
) -> None:
    text = transcript_markdown(runs[StudentLevel.WEAK], bundled_course)
    assert "## Исходный план" in text
    assert "**Вопрос 1**" in text
    assert "Объяснение Explainer" in text
    assert "## Итоговый билет" in text
    assert "**Итог:" in text


def test_transcript_of_a_strong_student_has_no_explanations(
    runs: dict[StudentLevel, ScenarioResult], bundled_course: Course
) -> None:
    text = transcript_markdown(runs[StudentLevel.STRONG], bundled_course)
    assert "Объяснение Explainer" not in text
    assert all(r.status is TopicStatus.PASSED for r in runs[StudentLevel.STRONG].results)


def test_save_reports_without_a_chart_writes_markdown_json_and_transcripts(
    tmp_path: Path, scenarios: list[ScenarioResult], bundled_course: Course
) -> None:
    out = tmp_path / "reports"
    written = save_reports(scenarios, bundled_course, out, model="mock", chart=False)

    names = {path.name for path in written}
    assert names == {
        "simulation.md",
        "simulation.json",
        "transcript_weak.md",
        "transcript_strong.md",
    }
    assert all(path.parent == out for path in written)
    payload = json.loads((out / "simulation.json").read_text(encoding="utf-8"))
    assert payload["model"] == "mock"
    assert [s["level"] for s in payload["scenarios"]] == ["weak", "strong"]
    assert all("seconds" not in s for s in payload["scenarios"])  # machine-dependent
    summary = (out / "simulation.md").read_text(encoding="utf-8")
    assert "![" not in summary
    assert "Время" not in summary


def test_save_reports_writes_a_png_chart_when_matplotlib_is_installed(
    tmp_path: Path, scenarios: list[ScenarioResult], bundled_course: Course
) -> None:
    pytest.importorskip("matplotlib")
    out = tmp_path / "reports"
    written = save_reports(scenarios, bundled_course, out, model="mock", chart=True)

    png = out / "simulation.png"
    assert png in written
    assert png.read_bytes().startswith(PNG_MAGIC)
    assert "![Сравнение сценариев](simulation.png)" in (out / "simulation.md").read_text(
        encoding="utf-8"
    )


def test_charts_are_skipped_quietly_without_matplotlib(
    tmp_path: Path,
    scenarios: list[ScenarioResult],
    bundled_course: Course,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(sys.modules, "matplotlib", None)  # makes `import matplotlib` fail
    assert save_comparison_chart(scenarios, bundled_course, tmp_path / "x.png") is None

    out = tmp_path / "reports"
    written = save_reports(scenarios, bundled_course, out, model="mock", chart=True)
    assert not (out / "simulation.png").exists()
    assert "![" not in (out / "simulation.md").read_text(encoding="utf-8")
    assert len(written) == 4


def test_chart_can_be_drawn_for_a_single_level(
    tmp_path: Path, runs: dict[StudentLevel, ScenarioResult], bundled_course: Course
) -> None:
    pytest.importorskip("matplotlib")
    path = save_comparison_chart([runs[StudentLevel.MEDIUM]], bundled_course, tmp_path / "one.png")
    assert path is not None
    assert path.read_bytes().startswith(PNG_MAGIC)


def test_comparison_handles_an_empty_list_of_levels(bundled_course: Course) -> None:
    text: Any = comparison_markdown([], bundled_course, model="mock")
    assert "Симуляция студентов" in text


@pytest.mark.parametrize(
    ("n", "text"),
    [
        (0, "0 прогонов"),
        (1, "1 прогон"),
        (3, "3 прогона"),
        (5, "5 прогонов"),
        (11, "11 прогонов"),
        (12, "12 прогонов"),
        (21, "21 прогон"),
        (22, "22 прогона"),
    ],
)
def test_plural_follows_russian_rules(n: int, text: str) -> None:
    assert plural(n, "прогон", "прогона", "прогонов") == text


def _rerun(s: ScenarioResult, run: int, **metrics: Any) -> ScenarioResult:
    return replace(s, run=run, metrics={**s.metrics, "run": run, **metrics})


@pytest.mark.parametrize(
    ("x", "text"), [(7.0, "7"), (3.2, "3.2"), (3.62, "3.62"), (6.666, "6.67"), (0, "0"), (10, "10")]
)
def test_numbers_are_printed_compactly(x: float, text: str) -> None:
    assert fmt_num(x) == text


def test_stat_shows_the_mean_and_the_range_only_when_runs_differ() -> None:
    assert str(Stat((7.0,))) == "7"
    assert str(Stat((4.0, 4.0))) == "4"
    assert str(Stat((2.0, 3.0, 4.0))) == "3 (2–4)"
    assert Stat((1.0, 2.0, 2.0)).mean == 1.67


def test_run_scenario_records_the_run_number(bundled_course: Course) -> None:
    settings = Settings(
        _env_file=None,
        llm_provider="mock",
        embedding_provider="hash",
        qdrant_url=":memory:",
        rag_enabled=False,
    )
    result = run_scenario(settings, bundled_course, StudentLevel.STRONG, run=2)
    assert result.run == 2
    assert result.metrics["run"] == 2


def test_summarize_orders_levels_from_weak_to_strong(
    runs: dict[StudentLevel, ScenarioResult],
) -> None:
    weak, strong = runs[StudentLevel.WEAK], runs[StudentLevel.STRONG]
    summaries = summarize([strong, weak, _rerun(strong, 2)])
    assert [s.level for s in summaries] == [StudentLevel.WEAK, StudentLevel.STRONG]
    assert [r.run for r in summaries[1].runs] == [1, 2]


def test_stats_and_per_run_values_across_runs(runs: dict[StudentLevel, ScenarioResult]) -> None:
    weak = runs[StudentLevel.WEAK]
    assert summarize([weak])[0].topic_stat("no-such-topic") is None

    many = summarize(
        [
            _rerun(weak, 1, grade=2, avg_first_score=2.5),
            _rerun(weak, 2, grade=3, avg_first_score=3.5),
        ]
    )[0]
    assert str(many.stat("grade")) == "2.5 (2–3)"
    assert str(many.stat("avg_first_score")) == "3 (2.5–3.5)"
    assert many.per_run("grade") == "2, 3"


def test_ordering_counts_the_runs_where_scores_grow_with_the_level(
    runs: dict[StudentLevel, ScenarioResult],
) -> None:
    weak, medium, strong = (runs[level] for level in StudentLevel)
    scenarios = [
        _rerun(strong, 1, avg_first_score=8),
        _rerun(weak, 1, avg_first_score=2),
        _rerun(medium, 1, avg_first_score=5),
        _rerun(weak, 2, avg_first_score=3),
        _rerun(medium, 2, avg_first_score=7),
        _rerun(strong, 2, avg_first_score=7),  # a tie is not growth
        _rerun(weak, 3, avg_first_score=1),  # medium and strong never finished run 3
    ]
    assert ordering_holds(summarize(scenarios), "avg_first_score") == (1, 2)


def test_ordering_needs_at_least_two_levels(runs: dict[StudentLevel, ScenarioResult]) -> None:
    assert ordering_holds(summarize([runs[StudentLevel.WEAK]]), "grade") == (0, 0)


def test_repeated_runs_show_ranges_and_a_robustness_section(
    runs: dict[StudentLevel, ScenarioResult], bundled_course: Course
) -> None:
    weak, strong = runs[StudentLevel.WEAK], runs[StudentLevel.STRONG]
    scenarios = [
        _rerun(weak, 1, avg_first_score=1.0),
        _rerun(strong, 1, avg_first_score=8.0),
        _rerun(weak, 2, avg_first_score=2.0),
        _rerun(strong, 2, avg_first_score=9.0),
    ]
    text = comparison_markdown(scenarios, bundled_course, model="mock")
    assert "2 прогона на уровень" in text
    assert "| Средний балл с первой попытки | 1.5 (1–2) | 8.5 (8–9) |" in text
    assert "## Устойчивость выводов" in text
    assert (
        "- Средний балл с первой попытки строго растёт в порядке «слабый → сильный» "
        "в 2 из 2 прогонов." in text
    )
    assert "transcript_<уровень>_<прогон>.md" in text
    assert "Завершено прогонов" not in text


def test_robustness_names_only_the_levels_that_took_part(
    runs: dict[StudentLevel, ScenarioResult], bundled_course: Course
) -> None:
    medium, strong = runs[StudentLevel.MEDIUM], runs[StudentLevel.STRONG]
    scenarios = [medium, strong, _rerun(medium, 2), _rerun(strong, 2)]
    text = comparison_markdown(scenarios, bundled_course, model="mock")
    assert "| Метрика | средний | сильный |" in text
    assert "«средний → сильный»" in text
    assert "слабый →" not in text


def test_robustness_is_skipped_when_no_run_finished_for_every_level(
    runs: dict[StudentLevel, ScenarioResult], bundled_course: Course
) -> None:
    weak, strong = runs[StudentLevel.WEAK], runs[StudentLevel.STRONG]
    text = comparison_markdown([weak, _rerun(strong, 2)], bundled_course, model="mock", runs=2)
    assert "Устойчивость" not in text
    assert "Завершено прогонов: слабый 1, сильный 1." in text


def test_partial_report_follows_the_planned_runs_and_names_failures(
    runs: dict[StudentLevel, ScenarioResult], bundled_course: Course
) -> None:
    text = comparison_markdown(
        [runs[StudentLevel.WEAK]],
        bundled_course,
        model="mock",
        runs=3,
        failed=["средний студент · прогон 1/3"],
    )
    assert "3 прогона на уровень" in text
    assert "Завершено прогонов: слабый 1." in text
    assert "Не завершены (ошибка LLM): средний студент · прогон 1/3." in text
    assert "transcript_<уровень>_<прогон>.md" in text


def test_single_run_report_describes_each_level_in_one_sentence(
    runs: dict[StudentLevel, ScenarioResult], bundled_course: Course
) -> None:
    weak = runs[StudentLevel.WEAK]
    m = weak.metrics
    text = comparison_markdown([weak], bundled_course, model="mock")
    assert f"Explainer вызван {plural(m['explanations'], 'раз', 'раза', 'раз')}," in text
    assert f"Итог: {m['grade']} ({m['grade_label']}), средний балл за билет" in text
    assert f"| Итоговая оценка | {m['grade']} ({m['grade_label']}) |" in text


def test_report_quotes_only_the_first_replan_note(
    runs: dict[StudentLevel, ScenarioResult], bundled_course: Course
) -> None:
    weak = _rerun(runs[StudentLevel.WEAK], 1, replans=2, revision_notes=["Первая.", "Вторая."])
    text = comparison_markdown([weak], bundled_course, model="mock")
    assert "Как Planner объяснил первый пересмотр" in text
    assert "«Первая.»" in text
    assert "Вторая." not in text


def test_save_reports_numbers_transcripts_and_summarizes_repeated_runs(
    tmp_path: Path, runs: dict[StudentLevel, ScenarioResult], bundled_course: Course
) -> None:
    weak = runs[StudentLevel.WEAK]
    out = tmp_path / "reports"
    written = save_reports(
        [weak, _rerun(weak, 2, avg_ticket_score=9.0)],
        bundled_course,
        out,
        model="mock",
        chart=False,
    )

    assert {p.name for p in written} == {
        "simulation.md",
        "simulation.json",
        "transcript_weak_1.md",
        "transcript_weak_2.md",
    }
    payload = json.loads((out / "simulation.json").read_text(encoding="utf-8"))
    assert payload["runs_per_level"] == {"weak": 2}
    assert payload["summary"]["weak"]["avg_ticket_score"]["max"] == 9.0
    assert [s["run"] for s in payload["scenarios"]] == [1, 2]


def test_save_reports_names_transcripts_by_the_planned_runs(
    tmp_path: Path, runs: dict[StudentLevel, ScenarioResult], bundled_course: Course
) -> None:
    out = tmp_path / "reports"
    save_reports([runs[StudentLevel.WEAK]], bundled_course, out, model="mock", chart=False, runs=2)
    assert (out / "transcript_weak_1.md").exists()
    assert not (out / "transcript_weak.md").exists()
    payload = json.loads((out / "simulation.json").read_text(encoding="utf-8"))
    assert payload["runs_planned"] == 2
    assert payload["runs_per_level"] == {"weak": 1}


def test_save_reports_removes_transcripts_and_chart_of_an_earlier_job(
    tmp_path: Path, runs: dict[StudentLevel, ScenarioResult], bundled_course: Course
) -> None:
    out = tmp_path / "reports"
    out.mkdir()
    (out / "transcript_strong_7.md").write_text("old", encoding="utf-8")
    (out / "simulation.png").write_bytes(PNG_MAGIC)
    (out / "notes.txt").write_text("mine", encoding="utf-8")

    save_reports([runs[StudentLevel.WEAK]], bundled_course, out, model="mock", chart=False)
    assert {p.name for p in out.iterdir()} == {
        "simulation.md",
        "simulation.json",
        "transcript_weak.md",
        "notes.txt",
    }


def test_json_has_robustness_failures_and_plan_revisions(
    tmp_path: Path, runs: dict[StudentLevel, ScenarioResult], bundled_course: Course
) -> None:
    weak, strong = runs[StudentLevel.WEAK], runs[StudentLevel.STRONG]
    out = tmp_path / "reports"
    save_reports(
        [weak, strong, _rerun(weak, 2), _rerun(strong, 2)],
        bundled_course,
        out,
        model="mock",
        chart=False,
        failed=["средний студент · прогон 1/2"],
    )
    payload = json.loads((out / "simulation.json").read_text(encoding="utf-8"))
    assert payload["robustness"]["avg_first_score"] == {"held": 2, "compared": 2}
    assert payload["failed"] == ["средний студент · прогон 1/2"]
    assert payload["scenarios"][0]["revision_notes"] == weak.plan.revision_notes


def test_chart_shows_the_spread_of_repeated_runs(
    tmp_path: Path, runs: dict[StudentLevel, ScenarioResult], bundled_course: Course
) -> None:
    pytest.importorskip("matplotlib")
    weak = runs[StudentLevel.WEAK]
    topic = bundled_course.topics[0].id
    by_topic = {**weak.metrics["first_scores_by_topic"], topic: 9}
    spread = _rerun(weak, 2, avg_first_score=6.0, first_scores_by_topic=by_topic)
    path = save_comparison_chart([weak, spread], bundled_course, tmp_path / "spread.png")
    assert path is not None
    assert path.read_bytes().startswith(PNG_MAGIC)


@pytest.mark.parametrize(("repeated", "whiskers"), [(False, 0), (True, 1)])
def test_whiskers_and_range_lines_appear_only_when_runs_differ(
    runs: dict[StudentLevel, ScenarioResult],
    bundled_course: Course,
    repeated: bool,
    whiskers: int,
) -> None:
    pytest.importorskip("matplotlib")
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection
    from matplotlib.container import ErrorbarContainer

    from exam_prep.charts import _draw_averages, _draw_topics

    weak = runs[StudentLevel.WEAK]
    topic = bundled_course.topics[0].id
    scenarios = [weak]
    if repeated:
        by_topic = {**weak.metrics["first_scores_by_topic"], topic: 9}
        scenarios.append(_rerun(weak, 2, avg_first_score=9.5, first_scores_by_topic=by_topic))
    fig, (ax_topics, ax_avg) = plt.subplots(1, 2)
    try:
        _draw_topics(ax_topics, summarize(scenarios), bundled_course, 4.0)
        _draw_averages(ax_avg, summarize(scenarios), 4.0)
        bars = [c for c in ax_avg.containers if isinstance(c, ErrorbarContainer)]
        lines = [c for c in ax_topics.collections if isinstance(c, LineCollection)]
        assert len(bars) == whiskers
        assert len(lines) == whiskers
    finally:
        plt.close(fig)


def test_chart_of_no_scenarios_is_skipped(tmp_path: Path, bundled_course: Course) -> None:
    assert save_comparison_chart([], bundled_course, tmp_path / "none.png") is None
