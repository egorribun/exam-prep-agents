from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from exam_prep.simulation import fmt_num, summarize

if TYPE_CHECKING:
    from pathlib import Path

    from matplotlib.axes import Axes

    from exam_prep.models import Course
    from exam_prep.simulation import LevelSummary, ScenarioResult

log = logging.getLogger(__name__)

LEVEL_COLORS = {"weak": "#257de0", "medium": "#f47230", "strong": "#00b894"}
TEXT, TEXT_2, GRID, SURFACE = "#191919", "#666666", "#e6e6e6", "#ffffff"


def save_comparison_chart(
    scenarios: list[ScenarioResult], course: Course, path: Path, *, threshold: float = 4.0
) -> Path | None:
    summaries = summarize(scenarios)
    if not summaries:
        return None
    try:
        import matplotlib as mpl  # noqa: PLC0415

        mpl.use("Agg")
        import matplotlib.pyplot as plt  # noqa: PLC0415
    except ImportError:
        log.warning("matplotlib не установлен (uv sync --extra viz) — график пропущен")
        return None

    plt.rcParams.update(
        {
            "font.size": 9,
            "axes.edgecolor": GRID,
            "axes.labelcolor": TEXT_2,
            "xtick.color": TEXT_2,
            "ytick.color": TEXT_2,
            "text.color": TEXT,
        }
    )
    fig, (ax_topics, ax_summary) = plt.subplots(
        1, 2, figsize=(10, 4.2), gridspec_kw={"width_ratios": [1.6, 1]}, facecolor=SURFACE
    )
    _draw_topics(ax_topics, summaries, course, threshold)
    _draw_averages(ax_summary, summaries, threshold)

    handles, labels = ax_topics.get_legend_handles_labels()
    fig.legend(
        handles,
        [f"{lbl} студент" for lbl in labels],
        loc="upper center",
        ncol=len(summaries),
        frameon=False,
        bbox_to_anchor=(0.5, 1.0),
    )
    bottom = 0.0
    if any(len(s.runs) > 1 for s in summaries):
        fig.text(
            0.5,
            0.01,
            "Точки и столбцы: среднее по прогонам. Линии и усы: разброс (мин–макс)",
            ha="center",
            fontsize=8,
            color=TEXT_2,
        )
        bottom = 0.04
    fig.tight_layout(rect=(0, bottom, 1, 0.93))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160, facecolor=SURFACE)
    plt.close(fig)
    return path


def _draw_topics(ax: Axes, summaries: list[LevelSummary], course: Course, threshold: float) -> None:
    topics = course.topics
    n = len(summaries)
    offsets = [(i - (n - 1) / 2) * 0.22 for i in range(n)]
    for offset, s in zip(offsets, summaries, strict=True):
        color = LEVEL_COLORS[s.level.value]
        points = [
            (len(topics) - 1 - i + offset, st)
            for i, t in enumerate(topics)
            if (st := s.topic_stat(t.id)) is not None
        ]
        for y, st in points:
            if st.low < st.high:
                ax.hlines(y, st.low, st.high, color=color, linewidth=1.5, alpha=0.45)
        ax.scatter(
            [st.mean for _, st in points],
            [y for y, _ in points],
            s=46,
            color=color,
            edgecolors=SURFACE,
            linewidths=1.5,
            zorder=3,
            label=s.level.label,
        )
    ax.axvline(threshold, color=TEXT_2, linestyle=(0, (3, 3)), linewidth=1, zorder=2)
    ax.text(threshold + 0.1, len(topics) - 0.45, f"порог {threshold:g}", color=TEXT_2, fontsize=8)
    ax.set_yticks(range(len(topics)))
    ax.set_yticklabels([t.title for t in reversed(topics)])
    ax.set_xlim(-0.3, 10.3)
    ax.set_xticks(range(0, 11, 2))
    ax.set_xlabel("Балл с первой попытки (0–10)")
    ax.set_title("Первая попытка по темам", loc="left", fontsize=10, color=TEXT)
    ax.grid(axis="x", color=GRID, linewidth=0.8, zorder=0)
    _quiet_frame(ax)


def _draw_averages(ax: Axes, summaries: list[LevelSummary], threshold: float) -> None:
    groups = ["Первая попытка\n(среднее)", "Итоговый билет\n(среднее)"]
    n = len(summaries)
    width = 0.24
    for i, s in enumerate(summaries):
        stats = [s.stat("avg_first_score"), s.stat("avg_ticket_score")]
        xs = [g + (i - (n - 1) / 2) * (width + 0.02) for g in range(len(groups))]
        ax.bar(
            xs,
            [st.mean for st in stats],
            width=width,
            color=LEVEL_COLORS[s.level.value],
            zorder=3,
            edgecolor=SURFACE,
            linewidth=1,
        )
        for x, st in zip(xs, stats, strict=True):
            if st.low < st.high:
                ax.errorbar(
                    x,
                    st.mean,
                    yerr=[[max(0.0, st.mean - st.low)], [max(0.0, st.high - st.mean)]],
                    fmt="none",
                    ecolor=TEXT_2,
                    elinewidth=1,
                    capsize=3,
                    zorder=4,
                )
            ax.text(
                x,
                st.high + 0.15,
                fmt_num(st.mean),
                ha="center",
                va="bottom",
                fontsize=8,
                color=TEXT,
                zorder=4,
                bbox={"facecolor": SURFACE, "edgecolor": "none", "pad": 0.6},
            )
    ax.axhline(threshold, color=TEXT_2, linestyle=(0, (3, 3)), linewidth=1, zorder=2)
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels(groups)
    ax.set_ylim(0, 10.5)
    ax.set_ylabel("Балл (0–10)")
    ax.set_title("Средний балл по уровням студента", loc="left", fontsize=10, color=TEXT)
    ax.grid(axis="y", color=GRID, linewidth=0.8, zorder=0)
    _quiet_frame(ax)


def _quiet_frame(ax: Axes) -> None:
    ax.tick_params(length=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
