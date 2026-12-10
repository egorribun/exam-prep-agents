from __future__ import annotations

import logging
import sys
import uuid
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any

import typer
from langgraph.types import Command
from rich.console import Console
from rich.logging import RichHandler
from rich.markup import escape
from rich.table import Table

from exam_prep import __version__
from exam_prep.config import LLMProvider, Settings
from exam_prep.course import load_course
from exam_prep.graph import (
    ExamSystem,
    build_graph,
    initial_state,
    make_checkpointer,
    recursion_limit,
)
from exam_prep.llm import LLMError, create_llm
from exam_prep.models import Course, StudentLevel
from exam_prep.ui import SessionView

if TYPE_CHECKING:
    from langchain_core.runnables import RunnableConfig

app = typer.Typer(
    name="exam-prep",
    help="Мультиагентный помощник для подготовки к экзамену (LangGraph + локальная LLM + Qdrant).",
    no_args_is_help=True,
    rich_markup_mode="rich",
    pretty_exceptions_show_locals=False,
)
console = Console()

CourseOpt = Annotated[
    Path | None, typer.Option("--course", "-c", help="YAML с темами курса.", exists=True)
]
ProviderOpt = Annotated[
    LLMProvider | None,
    typer.Option("--provider", "-p", help="openai (LM Studio и др.) или mock (офлайн-демо)."),
]
NoRagOpt = Annotated[bool, typer.Option("--no-rag", help="Не использовать Qdrant.")]
VerboseOpt = Annotated[bool, typer.Option("--verbose", "-v", help="Подробные логи.")]


def _setup(provider: LLMProvider | None, *, no_rag: bool, verbose: bool) -> Settings:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.WARNING,
        format="%(message)s",
        handlers=[RichHandler(console=console, show_path=False, rich_tracebacks=True)],
        force=True,
    )
    for noisy in ("httpx", "openai", "httpcore"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    overrides: dict[str, Any] = {}
    if provider is not None:
        overrides["llm_provider"] = provider
    if no_rag:
        overrides["rag_enabled"] = False
    settings = Settings(**overrides)
    if settings.llm_provider == "mock":
        updates: dict[str, Any] = {"embedding_provider": "hash"}
        if settings.qdrant_url.startswith("http"):
            updates["qdrant_url"] = ":memory:"
        settings = settings.model_copy(update=updates)
    return settings


def _course(path: Path | None, days: int | None, hours: float | None) -> Course:
    course = load_course(path)
    updates: dict[str, Any] = {}
    if days:
        updates["days_left"] = days
    if hours:
        updates["hours_per_day"] = hours
    return course.model_copy(update=updates) if updates else course


def _bank(settings: Settings, course: Course) -> Any:
    from exam_prep.rag.seed import prepare_bank  # noqa: PLC0415

    bank, status = prepare_bank(settings, course)
    console.print(f"[dim]{escape(status)}[/]")
    return bank


def _banner(settings: Settings, course: Course) -> None:
    model = "mock (офлайн)" if settings.llm_provider == "mock" else settings.llm_model
    console.print(
        f"[bold]exam-prep {__version__}[/] · курс: [cyan]{escape(course.name)}[/] · "
        f"тем: {len(course.topics)} · модель: [magenta]{escape(model)}[/]"
    )


def _read_answer(payload: dict[str, Any]) -> str:
    final = payload.get("phase") == "final"
    if final:  # training questions were already shown by examiner_ask
        console.print(
            f"[bold yellow]Билет, вопрос {payload.get('attempt')}[/] · "
            f"{escape(str(payload.get('topic')))} · [dim]{payload.get('difficulty')}[/]\n"
            f"{escape(str(payload.get('question')))}"
        )
    phase = "итоговый билет" if final else "тренировка"
    console.print(f"[dim]({phase}) Ваш ответ одной строкой, Enter — отправить:[/]")
    try:
        return console.input("[bold blue]> [/]")
    except EOFError:
        console.print("[yellow]Ввод закрыт — сессия остановлена.[/]")
        raise typer.Exit(1) from None


@app.command()
def study(
    course_path: CourseOpt = None,
    student: Annotated[
        StudentLevel | None,
        typer.Option("--student", "-s", help="Отвечает агент-студент вместо вас."),
    ] = None,
    days: Annotated[int | None, typer.Option(help="Дней до экзамена.", min=1)] = None,
    hours_per_day: Annotated[float | None, typer.Option(help="Часов в день.", min=0.5)] = None,
    provider: ProviderOpt = None,
    no_rag: NoRagOpt = False,
    verbose: VerboseOpt = False,
) -> None:
    """Пройти подготовку: план → вопросы → оценка → объяснения → итоговый билет."""
    settings = _setup(provider, no_rag=no_rag, verbose=verbose)
    course = _course(course_path, days, hours_per_day)
    _banner(settings, course)
    llm = create_llm(settings)
    system = ExamSystem.create(
        llm, settings, course=course, level=student, bank=_bank(settings, course)
    )
    graph = build_graph(system, checkpointer=make_checkpointer())
    view = SessionView(console, course, threshold=settings.pass_threshold)
    config: RunnableConfig = {
        "configurable": {"thread_id": uuid.uuid4().hex},
        "recursion_limit": recursion_limit(course, settings),
    }
    state: dict[str, Any] = dict(initial_state(course, student))
    payload: Any = initial_state(course, student)
    try:
        while True:
            interrupted: dict[str, Any] | None = None
            for chunk in graph.stream(payload, config, stream_mode="updates"):
                for node, update in chunk.items():
                    if node == "__interrupt__":
                        interrupted = update[0].value
                        continue
                    if isinstance(update, dict):
                        state.update(update)
                        view.on_update(node, update, state)
            if interrupted is None:
                break
            payload = Command(resume=_read_answer(interrupted))
    except LLMError as exc:
        console.print(f"[red]Ошибка LLM:[/] {escape(str(exc))}. Проверьте `exam-prep doctor`.")
        raise typer.Exit(1) from exc
    except KeyboardInterrupt:
        console.print("\n[yellow]Сессия прервана.[/]")
        raise typer.Exit(130) from None
    view.usage(llm.usage)


@app.command()
def simulate(
    levels: Annotated[
        str, typer.Option(help="Уровни студента через запятую.")
    ] = "weak,medium,strong",
    runs: Annotated[
        int, typer.Option(min=1, max=10, help="Прогонов на каждый уровень: среднее и разброс.")
    ] = 1,
    course_path: CourseOpt = None,
    out: Annotated[Path, typer.Option(help="Куда сохранить отчёты.")] = Path("reports"),
    chart: Annotated[bool, typer.Option(help="Построить PNG-график (нужен extra viz).")] = True,
    quiet: Annotated[bool, typer.Option("--quiet", "-q", help="Не печатать диалоги.")] = False,
    provider: ProviderOpt = None,
    no_rag: NoRagOpt = False,
    verbose: VerboseOpt = False,
) -> None:
    """Бонус 1: прогнать слабого, среднего и сильного студента и сравнить адаптацию."""
    from exam_prep.simulation import run_scenario, save_reports, summarize  # noqa: PLC0415

    settings = _setup(provider, no_rag=no_rag, verbose=verbose)
    course = _course(course_path, None, None)
    _banner(settings, course)
    try:
        parsed = [StudentLevel(x.strip()) for x in levels.split(",") if x.strip()]
    except ValueError as exc:
        raise typer.BadParameter(f"уровни: {', '.join(lv.value for lv in StudentLevel)}") from exc
    parsed = list(dict.fromkeys(parsed))
    bank = _bank(settings, course)
    model = "mock" if settings.llm_provider == "mock" else settings.llm_model
    scenarios = []
    failed: list[str] = []
    # levels interleave inside each run, so an interrupted run still compares every level
    for run in range(1, runs + 1):
        for level in parsed:
            name = f"{level.label} студент" + (f" · прогон {run}/{runs}" if runs > 1 else "")
            console.rule(f"[bold]Сценарий: {name}[/]")
            view = SessionView(console, course, threshold=settings.pass_threshold)
            hook = None if quiet else view.on_update
            try:
                result = run_scenario(settings, course, level, bank=bank, on_update=hook, run=run)
            except LLMError as exc:
                console.print(f"[red]Ошибка LLM в сценарии «{name}»:[/] {escape(str(exc))}")
                failed.append(name)
                continue
            scenarios.append(result)
            m = result.metrics
            console.print(
                f"[bold]{name}:[/] оценка {m['grade']} ({m['grade_label']}), "
                f"объяснений {m['explanations']}, пересмотров плана {m['replans']}, "
                f"{m['llm_calls']} вызовов LLM за {m['seconds']} с"
            )
            try:
                save_reports(scenarios, course, out, model=model, chart=False, runs=runs)
            except OSError as exc:
                console.print(f"[yellow]Промежуточный отчёт не сохранён:[/] {escape(str(exc))}")
    if not scenarios:
        raise typer.Exit(1)
    written = save_reports(
        scenarios, course, out, model=model, chart=chart, runs=runs, failed=failed
    )
    summaries = summarize(scenarios)
    title = "Сравнение сценариев" + (" (среднее, в скобках мин–макс)" if runs > 1 else "")
    table = Table(title=title, show_lines=False)
    table.add_column("Метрика")
    for s in summaries:
        table.add_column(s.level.label, justify="right")
    for key, label in [
        ("passed_first_try", "Сдано с 1-й попытки"),
        ("passed_after_explanation", "Сдано после объяснения"),
        ("needs_review_first_pass", "Требует повторения (1-й проход)"),
        ("replans", "Пересмотров плана"),
        ("avg_first_score", "Средний балл, 1-я попытка"),
        ("avg_ticket_score", "Средний балл, билет"),
        ("grade", "Итоговая оценка"),
    ]:
        table.add_row(label, *[str(s.stat(key)) for s in summaries])
    console.print(table)
    for path in written:
        console.print(f"[green]✔[/] {path}")
    if failed:
        console.print(f"[red]Не завершены сценарии: {', '.join(failed)}[/]")
        raise typer.Exit(1)


@app.command()
def tickets(
    variants: Annotated[int, typer.Option(min=1, max=50, help="Сколько вариантов.")] = 8,
    size: Annotated[int, typer.Option(min=1, max=10, help="Вопросов в билете.")] = 5,
    course_path: CourseOpt = None,
    out: Annotated[Path, typer.Option(help="JSON с билетами.")] = Path(
        "data/past_exams/tickets.json"
    ),
    seed: Annotated[bool, typer.Option(help="Сразу загрузить в Qdrant.")] = False,
    provider: ProviderOpt = None,
    verbose: VerboseOpt = False,
) -> None:
    """Бонус 3: сгенерировать варианты билетов по темам лекций (база для RAG)."""
    from exam_prep.agents.tickets import (  # noqa: PLC0415
        TicketGenerator,
        save_tickets,
        tickets_markdown,
    )

    settings = _setup(provider, no_rag=False, verbose=verbose)
    course = _course(course_path, None, None)
    _banner(settings, course)
    try:
        with console.status(f"Генерирую {variants} билетов…"):
            generated = TicketGenerator(create_llm(settings)).generate(
                course, variants=variants, size=size
            )
    except LLMError as exc:
        console.print(f"[red]Ошибка LLM:[/] {escape(str(exc))}. Проверьте `exam-prep doctor`.")
        raise typer.Exit(1) from exc
    save_tickets(generated, course, out)
    md = out.with_suffix(".md")
    md.write_text(tickets_markdown(generated, course), encoding="utf-8")
    console.print(f"[green]✔[/] {len(generated)} билетов → {out} и {md}")
    if seed:
        _seed(settings, course, out, recreate=True)


def _seed(settings: Settings, course: Course, path: Path, *, recreate: bool) -> None:
    from exam_prep.rag.embeddings import create_embedder  # noqa: PLC0415
    from exam_prep.rag.seed import seed_bank  # noqa: PLC0415
    from exam_prep.rag.store import QuestionBank  # noqa: PLC0415

    bank = QuestionBank.from_settings(settings, create_embedder(settings))
    count = seed_bank(bank, course, path, recreate=recreate)
    console.print(f"[green]✔[/] Qdrant «{bank.collection}»: загружено {count} вопросов")


@app.command()
def seed(
    tickets_path: Annotated[
        Path | None, typer.Option("--tickets", help="JSON с билетами.", exists=True)
    ] = None,
    course_path: CourseOpt = None,
    recreate: Annotated[bool, typer.Option(help="Пересоздать коллекцию.")] = True,
    verbose: VerboseOpt = False,
) -> None:
    """Бонус 2: загрузить вопросы прошлых экзаменов в Qdrant."""
    from exam_prep.rag.seed import default_tickets_path  # noqa: PLC0415

    settings = _setup(None, no_rag=False, verbose=verbose)
    course = _course(course_path, None, None)
    _seed(settings, course, tickets_path or default_tickets_path(), recreate=recreate)


@app.command()
def graph(
    out: Annotated[Path | None, typer.Option(help="Сохранить Mermaid в файл.")] = None,
) -> None:
    """Показать граф агентов LangGraph в формате Mermaid."""
    settings = Settings(llm_provider="mock", embedding_provider="hash", rag_enabled=False)
    course = load_course()
    from exam_prep.llm import MockLLM  # noqa: PLC0415

    compiled = build_graph(ExamSystem.create(MockLLM(), settings, course=course))
    mermaid = compiled.get_graph().draw_mermaid()
    if out:
        out.write_text(mermaid, encoding="utf-8")
        console.print(f"[green]✔[/] {out}")
    else:
        sys.stdout.write(mermaid)


@app.command()
def doctor(verbose: VerboseOpt = False) -> None:
    """Проверить LM Studio (LLM и эмбеддинги), Qdrant и базу вопросов."""
    settings = _setup(None, no_rag=False, verbose=verbose)
    ok = True
    dims: list[int] = []

    def check(name: str, fn: Any) -> None:
        nonlocal ok
        try:
            detail = fn()
            console.print(f"[green]✔[/] {name}: {escape(detail)}")
        except Exception as exc:
            ok = False
            console.print(f"[red]✘[/] {name}: {type(exc).__name__}: {escape(str(exc))}")

    def llm_check() -> str:
        import openai  # noqa: PLC0415

        client = openai.OpenAI(
            base_url=settings.llm_base_url,
            api_key=settings.llm_api_key.get_secret_value(),
            timeout=10,
        )
        ids = [m.id for m in client.models.list().data]
        if settings.llm_model not in ids:
            raise RuntimeError(f"модель {settings.llm_model} не найдена; доступны: {ids}")
        return f"{settings.llm_base_url} · {settings.llm_model}"

    def embed_check() -> str:
        from exam_prep.rag.embeddings import create_embedder  # noqa: PLC0415

        emb = create_embedder(settings)
        dims.append(emb.dim)
        return f"{settings.embedding_provider} · dim={emb.dim}"

    def qdrant_check() -> str:
        from exam_prep.rag.store import make_qdrant_client  # noqa: PLC0415

        client = make_qdrant_client(settings.qdrant_url)
        name = settings.qdrant_collection
        if not client.collection_exists(name):
            return f"{settings.qdrant_url} · коллекции нет (выполните `exam-prep seed`)"
        size = getattr(client.get_collection(name).config.params.vectors, "size", None)
        if dims and size is not None and size != dims[0]:
            raise RuntimeError(
                f"«{name}» собрана для векторов размерности {size}, а эмбеддинги дают {dims[0]}; "
                "выполните `exam-prep seed`"
            )
        n = client.count(name, exact=True).count
        return f"{settings.qdrant_url} · «{name}»: {n} вопросов"

    check("LLM", llm_check)
    check("Эмбеддинги", embed_check)
    check("Qdrant", qdrant_check)
    if not ok:
        raise typer.Exit(1)


def main() -> None:  # pragma: no cover
    app()


if __name__ == "__main__":  # pragma: no cover
    main()
