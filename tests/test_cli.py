from __future__ import annotations

import json
import logging
from typing import TYPE_CHECKING, Any

import httpx
import openai
import pytest
from typer.testing import CliRunner

from exam_prep import cli as cli_module
from exam_prep.agents import TicketGenerator
from exam_prep.agents.tickets import save_tickets
from exam_prep.cli import app
from exam_prep.course import load_course
from exam_prep.llm import LLMError, MockLLM, ScriptedLLM
from exam_prep.models import Difficulty, PastQuestion
from exam_prep.rag import embeddings as embeddings_module
from exam_prep.rag import seed as seed_module
from exam_prep.rag import store as store_module
from exam_prep.rag.embeddings import HashingEmbedder
from exam_prep.rag.store import QuestionBank, make_qdrant_client

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

    from conftest import FakeOpenAIState

HUMAN_LINES = "\n".join(["подробный ответ " * 30] * 60)


@pytest.fixture
def runner() -> CliRunner:
    return CliRunner()


@pytest.fixture(autouse=True)
def _restore_logging() -> Iterator[None]:
    """``exam-prep`` reconfigures the root logger on every call; undo that after each test."""
    root = logging.getLogger()
    handlers, level = list(root.handlers), root.level
    noisy = {name: logging.getLogger(name).level for name in ("httpx", "openai", "httpcore")}
    yield
    root.handlers[:] = handlers
    root.setLevel(level)
    for name, value in noisy.items():
        logging.getLogger(name).setLevel(value)


def _make_tickets(path: Path) -> None:
    course = load_course()
    tickets = TicketGenerator(MockLLM()).generate(course, variants=2, size=5)
    save_tickets(tickets, course, path)


def test_help_lists_every_command(runner: CliRunner) -> None:
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0
    for command in ("study", "simulate", "tickets", "seed", "graph", "doctor"):
        assert command in result.output


def test_graph_prints_the_mermaid_diagram(runner: CliRunner) -> None:
    result = runner.invoke(app, ["graph"])
    assert result.exit_code == 0
    assert "graph TD" in result.output
    assert "planner" in result.output


def test_graph_can_write_the_diagram_to_a_file(runner: CliRunner, tmp_path: Path) -> None:
    target = tmp_path / "graph.mmd"
    result = runner.invoke(app, ["graph", "--out", str(target)])
    assert result.exit_code == 0
    assert "examiner_grade" in target.read_text(encoding="utf-8")


def test_simulate_writes_reports_quietly(runner: CliRunner, tmp_path: Path) -> None:
    out = tmp_path / "reports"
    result = runner.invoke(
        app,
        [
            "simulate",
            "--provider",
            "mock",
            "--levels",
            "weak,strong",
            "--out",
            str(out),
            "--no-chart",
            "-q",
        ],
    )
    assert result.exit_code == 0, result.output
    assert "Сравнение сценариев" in result.output
    assert {p.name for p in out.iterdir()} == {
        "simulation.md",
        "simulation.json",
        "transcript_weak.md",
        "transcript_strong.md",
    }


def test_simulate_repeats_each_level_and_numbers_the_transcripts(
    runner: CliRunner, tmp_path: Path
) -> None:
    out = tmp_path / "reports"
    result = runner.invoke(
        app,
        [
            "simulate",
            "--provider",
            "mock",
            "--levels",
            "weak",
            "--runs",
            "2",
            "--out",
            str(out),
            "--no-chart",
            "-q",
        ],
    )
    assert result.exit_code == 0, result.output
    assert "прогон 2/2" in result.output
    assert {p.name for p in out.iterdir()} == {
        "simulation.md",
        "simulation.json",
        "transcript_weak_1.md",
        "transcript_weak_2.md",
    }


def test_simulate_counts_a_repeated_level_once(runner: CliRunner, tmp_path: Path) -> None:
    out = tmp_path / "reports"
    result = runner.invoke(
        app,
        [
            "simulate",
            "--provider",
            "mock",
            "--levels",
            "weak,weak",
            "--out",
            str(out),
            "-q",
            "--no-chart",
        ],
    )
    assert result.exit_code == 0, result.output
    payload = json.loads((out / "simulation.json").read_text(encoding="utf-8"))
    assert len(payload["scenarios"]) == 1
    assert (out / "transcript_weak.md").exists()


def test_simulate_keeps_the_finished_runs_when_a_later_one_fails(
    runner: CliRunner, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from exam_prep import simulation

    real = simulation.run_scenario
    calls: list[int] = []

    def flaky(*args: Any, **kwargs: Any) -> Any:
        calls.append(kwargs["run"])
        if len(calls) == 2:
            raise LLMError("GPU device lost")
        return real(*args, **kwargs)

    monkeypatch.setattr(simulation, "run_scenario", flaky)
    out = tmp_path / "reports"
    result = runner.invoke(
        app,
        [
            *("simulate", "--provider", "mock", "--levels", "weak", "--runs", "2"),
            *("--out", str(out), "--no-chart", "-q"),
        ],
    )
    assert result.exit_code == 1
    assert (out / "transcript_weak_1.md").exists()
    report = (out / "simulation.md").read_text(encoding="utf-8")
    assert "Не завершены (ошибка LLM): слабый студент · прогон 2/2." in report


def test_simulate_rejects_a_zero_run_count(runner: CliRunner, tmp_path: Path) -> None:
    result = runner.invoke(
        app, ["simulate", "--provider", "mock", "--runs", "0", "--out", str(tmp_path)]
    )
    assert result.exit_code == 2


def test_simulate_shows_the_dialogue_and_writes_the_chart(
    runner: CliRunner, tmp_path: Path
) -> None:
    pytest.importorskip("matplotlib")
    out = tmp_path / "reports"
    result = runner.invoke(
        app, ["simulate", "--provider", "mock", "--levels", "weak", "--out", str(out)]
    )
    assert result.exit_code == 0, result.output
    assert "[Examiner]" in result.output
    assert (out / "simulation.png").exists()


def test_simulate_rejects_an_unknown_student_level(runner: CliRunner, tmp_path: Path) -> None:
    result = runner.invoke(
        app,
        ["simulate", "--provider", "mock", "--levels", "weak,expert", "--out", str(tmp_path)],
    )
    assert result.exit_code == 2
    assert "уровни" in result.output


def test_simulate_reports_llm_failures_with_exit_code_1(
    runner: CliRunner, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from exam_prep import simulation

    def failing(*_args: object, **_kwargs: object) -> None:
        raise LLMError("сервер недоступен")

    monkeypatch.setattr(simulation, "run_scenario", failing)
    result = runner.invoke(
        app, ["simulate", "--provider", "mock", "--levels", "weak", "--out", str(tmp_path), "-q"]
    )
    assert result.exit_code == 1
    assert "Ошибка LLM" in result.output


def test_study_with_a_scripted_student_runs_to_a_grade(runner: CliRunner) -> None:
    result = runner.invoke(app, ["study", "--provider", "mock", "--student", "strong", "--no-rag"])
    assert result.exit_code == 0, result.output
    assert "План подготовки" in result.output
    assert "Итоговая оценка" in result.output
    assert "Вызовы LLM по агентам" in result.output


def test_study_with_a_human_takes_answers_from_the_terminal(runner: CliRunner) -> None:
    result = runner.invoke(app, ["study", "--provider", "mock", "--no-rag"], input=HUMAN_LINES)
    assert result.exit_code == 0, result.output
    assert "(тренировка)" in result.output
    assert "(итоговый билет)" in result.output
    assert "Итоговая оценка" in result.output


def test_study_stops_when_the_terminal_input_is_closed(runner: CliRunner) -> None:
    result = runner.invoke(app, ["study", "--provider", "mock", "--no-rag"])
    assert result.exit_code == 1, result.output
    assert "Ввод закрыт" in result.output
    assert "неудовлетворительно" not in result.output  # no fake grade from empty answers


def test_study_applies_the_days_and_hours_overrides(runner: CliRunner) -> None:
    result = runner.invoke(
        app,
        [
            "study",
            "--provider",
            "mock",
            "--student",
            "strong",
            "--no-rag",
            "--days",
            "2",
            "--hours-per-day",
            "1.5",
        ],
    )
    assert result.exit_code == 0, result.output
    assert "2 дн. × 1.5 ч" in result.output


def test_study_reads_a_custom_course_file(runner: CliRunner, tmp_path: Path) -> None:
    course_file = tmp_path / "course.yaml"
    course_file.write_text(
        'name: "Короткий курс"\n'
        "days_left: 3\n"
        "hours_per_day: 2\n"
        "topics:\n"
        "  - id: one\n"
        '    title: "Первая тема"\n'
        "  - id: two\n"
        '    title: "Вторая тема"\n',
        encoding="utf-8",
    )
    result = runner.invoke(
        app,
        ["study", "--provider", "mock", "--student", "strong", "--no-rag", "-c", str(course_file)],
    )
    assert result.exit_code == 0, result.output
    assert "тем: 2" in result.output
    assert "Короткий курс" in result.output


def test_study_uses_the_seeded_question_bank_when_rag_is_on(
    runner: CliRunner, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tickets = tmp_path / "tickets.json"
    _make_tickets(tickets)
    monkeypatch.setattr(seed_module, "default_tickets_path", lambda: tickets)
    result = runner.invoke(app, ["study", "--provider", "mock", "--student", "strong"])
    assert result.exit_code == 0, result.output
    assert "RAG:" in result.output
    assert "с опорой на вопросы прошлых экзаменов" in result.output


def test_study_without_a_question_bank_says_so(runner: CliRunner) -> None:
    # RAG is on by default, but no tickets file exists, so the session runs without examples
    result = runner.invoke(app, ["study", "--provider", "mock", "--student", "strong"])
    assert result.exit_code == 0, result.output
    assert "база пуста" in result.output


def test_study_stops_cleanly_on_ctrl_c(runner: CliRunner, monkeypatch: pytest.MonkeyPatch) -> None:
    def interrupted(_prompt: str = "") -> str:
        raise KeyboardInterrupt

    monkeypatch.setattr(cli_module.console, "input", interrupted)
    result = runner.invoke(app, ["study", "--provider", "mock", "--no-rag"])
    assert result.exit_code == 130
    assert "прервана" in result.output


def test_study_reports_llm_failures_with_exit_code_1(
    runner: CliRunner, monkeypatch: pytest.MonkeyPatch
) -> None:
    def planner_down(_system: str, _user: str, _schema: object) -> object:
        raise LLMError("planner: сервер не отвечает")

    monkeypatch.setattr(
        cli_module, "create_llm", lambda _settings: ScriptedLLM({"planner": [planner_down]})
    )
    result = runner.invoke(app, ["study", "--provider", "mock", "--student", "strong", "--no-rag"])
    assert result.exit_code == 1
    assert "Ошибка LLM" in result.output


def test_study_accepts_the_verbose_flag(runner: CliRunner) -> None:
    result = runner.invoke(
        app, ["study", "--provider", "mock", "--student", "strong", "--no-rag", "-v"]
    )
    assert result.exit_code == 0, result.output


def test_tickets_writes_json_and_markdown_and_seeds_the_bank(
    runner: CliRunner, tmp_path: Path
) -> None:
    out = tmp_path / "t.json"
    result = runner.invoke(
        app,
        ["tickets", "--provider", "mock", "--variants", "2", "--out", str(out), "--seed"],
    )
    assert result.exit_code == 0, result.output
    assert out.exists()
    assert out.with_suffix(".md").read_text(encoding="utf-8").startswith("# Экзаменационные")
    assert "2 билетов" in result.output
    assert "загружено" in result.output


def test_tickets_without_seed_only_writes_the_files(runner: CliRunner, tmp_path: Path) -> None:
    out = tmp_path / "t.json"
    result = runner.invoke(
        app, ["tickets", "--provider", "mock", "--variants", "1", "--out", str(out)]
    )
    assert result.exit_code == 0, result.output
    assert out.exists()
    assert "загружено" not in result.output


def test_tickets_validates_its_options(runner: CliRunner) -> None:
    result = runner.invoke(app, ["tickets", "--variants", "0"])
    assert result.exit_code == 2


def test_setup_keeps_an_explicitly_configured_provider() -> None:
    settings = cli_module._setup("openai", no_rag=True, verbose=False)
    assert settings.llm_provider == "openai"
    assert settings.rag_enabled is False


def test_setup_moves_the_mock_demo_to_in_process_storage(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("EXAM_PREP_QDRANT_URL", "http://qdrant.example:6333")
    settings = cli_module._setup("mock", no_rag=False, verbose=True)
    assert settings.qdrant_url == ":memory:"
    assert settings.embedding_provider == "hash"


def test_seed_loads_the_tickets_file_written_by_the_tickets_command(
    runner: CliRunner, tmp_path: Path
) -> None:
    tickets = tmp_path / "t.json"
    generated = runner.invoke(
        app, ["tickets", "--provider", "mock", "--variants", "2", "--out", str(tickets)]
    )
    assert generated.exit_code == 0, generated.output
    result = runner.invoke(app, ["seed", "--tickets", str(tickets)])
    assert result.exit_code == 0, result.output
    assert "загружено" in result.output


def test_doctor_passes_when_the_model_is_loaded(
    runner: CliRunner, fake_openai: FakeOpenAIState
) -> None:
    result = runner.invoke(app, ["doctor"])
    assert result.exit_code == 0, result.output
    assert "✔ LLM" in result.output
    assert "✔ Эмбеддинги" in result.output
    assert "коллекции нет" in result.output
    assert fake_openai.base_urls == ["http://localhost:1234/v1"]


def test_doctor_exits_1_when_the_llm_server_is_unreachable(
    runner: CliRunner, fake_openai: FakeOpenAIState, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("EXAM_PREP_LLM_BASE_URL", "http://127.0.0.1:9/v1")
    fake_openai.models_error = openai.APIConnectionError(
        request=httpx.Request("GET", "http://127.0.0.1:9/v1/models")
    )
    result = runner.invoke(app, ["doctor"])
    assert result.exit_code == 1
    assert "✘ LLM" in result.output
    assert fake_openai.base_urls == ["http://127.0.0.1:9/v1"]


def test_doctor_exits_1_when_the_configured_model_is_not_loaded(
    runner: CliRunner, fake_openai: FakeOpenAIState
) -> None:
    fake_openai.model_ids = ["другая-модель"]
    result = runner.invoke(app, ["doctor"])
    assert result.exit_code == 1
    assert "не найдена" in result.output


def test_doctor_reports_the_size_of_an_existing_collection(
    runner: CliRunner, fake_openai: FakeOpenAIState, monkeypatch: pytest.MonkeyPatch
) -> None:
    bank = QuestionBank(make_qdrant_client(":memory:"), HashingEmbedder(), "past_exam_questions")
    bank.upsert(
        [
            PastQuestion(
                id="alpha-1",
                topic_id="alpha",
                topic_title="Альфа",
                text="Что такое альфа?",
                difficulty=Difficulty.BASIC,
            )
        ]
    )
    monkeypatch.setattr(store_module, "make_qdrant_client", lambda _url: bank.client)
    result = runner.invoke(app, ["doctor"])
    assert result.exit_code == 0, result.output
    assert "«past_exam_questions»: 1" in result.output


def test_doctor_reports_a_broken_embedder(
    runner: CliRunner, fake_openai: FakeOpenAIState, monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken(_settings: object) -> object:
        raise RuntimeError("модель не загружена")

    monkeypatch.setattr(embeddings_module, "create_embedder", broken)
    result = runner.invoke(app, ["doctor"])
    assert result.exit_code == 1
    assert "✘ Эмбеддинги" in result.output


def test_doctor_flags_a_collection_built_for_another_vector_size(
    runner: CliRunner, fake_openai: FakeOpenAIState, monkeypatch: pytest.MonkeyPatch
) -> None:
    bank = QuestionBank(
        make_qdrant_client(":memory:"), HashingEmbedder(dim=8), "past_exam_questions"
    )
    bank.upsert(
        [
            PastQuestion(
                id="alpha-1",
                topic_id="alpha",
                topic_title="Альфа",
                text="Что такое альфа?",
                difficulty=Difficulty.BASIC,
            )
        ]
    )
    monkeypatch.setattr(store_module, "make_qdrant_client", lambda _url: bank.client)
    result = runner.invoke(app, ["doctor"])
    assert result.exit_code == 1
    assert "✘ Qdrant" in result.output
    assert "размерности 8" in " ".join(result.output.split())
